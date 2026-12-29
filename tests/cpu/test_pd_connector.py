"""CPU tests for the diagnostic 910A PD connector (tools/pd_connector_910a.py).

vLLM is not installed in the CPU test environment, so a scoped fixture installs
a minimal stub of the pinned vLLM 0.35 connector base API before importing the
module.  Tokenizers, charge, and generation are out of scope; the tests cover
the directory/descriptor contract, producer save, consumer readiness and block
selection, and bit-exact page restore through the real HybridPages overlay.
"""

import abc
import enum
import importlib.util
import json
import logging
import os
import stat
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from helpers import load_overlay

_TOOLS = Path(__file__).resolve().parents[2] / "tools"


# ---------------------------------------------------------------------------
# minimal pinned-API stubs (scoped to the fixture)
# ---------------------------------------------------------------------------
class _Metadata:
    pass


class _Role(enum.Enum):
    SCHEDULER = 0
    WORKER = 1


class _SupportsHMA(abc.ABC):
    @abc.abstractmethod
    def request_finished_all_groups(self, request, block_ids):
        raise NotImplementedError


class _Base(abc.ABC):
    def __init__(self, vllm_config, role, kv_cache_config):
        self._connector_metadata = None
        self._vllm_config = vllm_config
        self._kv_transfer_config = vllm_config.kv_transfer_config
        self._kv_cache_config = kv_cache_config
        self._role = role

    def bind_connector_metadata(self, connector_metadata):
        self._connector_metadata = connector_metadata

    def clear_connector_metadata(self):
        self._connector_metadata = None

    def has_connector_metadata(self):
        return self._connector_metadata is not None

    def request_finished(self, request, block_ids):
        return False, None

    def may_load_async(self, request):
        return bool(getattr(request, "kv_transfer_params", None))

    @abc.abstractmethod
    def start_load_kv(self, forward_context, **kwargs):
        raise NotImplementedError

    @abc.abstractmethod
    def wait_for_layer_load(self, layer_name):
        raise NotImplementedError

    @abc.abstractmethod
    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        raise NotImplementedError

    @abc.abstractmethod
    def wait_for_save(self):
        raise NotImplementedError

    @abc.abstractmethod
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        raise NotImplementedError

    @abc.abstractmethod
    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        raise NotImplementedError

    @abc.abstractmethod
    def build_connector_meta(self, scheduler_output):
        raise NotImplementedError


@pytest.fixture()
def mod(monkeypatch):
    """Import tools/pd_connector_910a.py against minimal vLLM stubs."""
    names = [
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
    ]
    for name in names:
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    base = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.base")
    base.KVConnectorBase_V1 = _Base
    base.KVConnectorMetadata = _Metadata
    base.KVConnectorRole = _Role
    base.SupportsHMA = _SupportsHMA
    monkeypatch.setitem(sys.modules, base.__name__, base)
    logger = types.ModuleType("vllm.logger")
    logger.init_logger = logging.getLogger
    monkeypatch.setitem(sys.modules, "vllm.logger", logger)

    spec = importlib.util.spec_from_file_location("pd_connector_910a_under_test", _TOOLS / "pd_connector_910a.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    pages = load_overlay("distributed/kv_transfer/pages_910a.py")
    monkeypatch.setattr(module, "_import_hybrid_pages", lambda: pages.HybridPages)
    return module


# ---------------------------------------------------------------------------
# fake kv-cache layout, configs and requests
# ---------------------------------------------------------------------------
class FullAttentionManager:
    pass


class CircularBufferManager:
    pass


class MambaManager:
    pass


class _Spec:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"_Spec({self.name})"


def _layout():
    def group(layers, manager, block_size):
        return SimpleNamespace(
            layer_names=list(layers),
            kv_cache_specs={name: _Spec(f"spec-{name}") for name in layers},
            block_size=block_size,
            manager_cls=manager,
        )

    groups = [
        group(["l0.attn", "l3.attn"], FullAttentionManager, 4),
        group(["l0.raw"], CircularBufferManager, 4),
        group(["l1.gdn", "l4.gdn"], MambaManager, 1),
        group(["l2.ple"], MambaManager, 1),
    ]
    groups[0].dcp_sharded = True  # vLLM AttentionSpec default, even with DCP=1
    return groups, 16


class _Blocks:
    def __init__(self, ids_by_group):
        self._ids = tuple(tuple(int(block_id) for block_id in group) for group in ids_by_group)

    def get_block_ids(self):
        return self._ids


def _alloc(counts, start):
    ids, nxt = [], start
    for count in counts:
        ids.append(tuple(range(nxt, nxt + count)))
        nxt += count
    return tuple(ids), nxt


def _caches(groups, num_blocks, *, fill=None, offset=0):
    result = {}
    for gi, group in enumerate(groups):
        for li, name in enumerate(group.layer_names):
            scale = 2 if gi == 0 else 1
            shape = (num_blocks * scale, 2, 4) if gi == 0 else (num_blocks, 2, 3)
            if fill is not None:
                tensor = torch.full(shape, fill, dtype=torch.float16)
            else:
                values = torch.arange(num_blocks * scale * 2 * shape[-1], dtype=torch.float32).reshape(shape)
                tensor = (values + offset + 1000 * gi + 100 * li).to(torch.float16)
            result[name] = tensor
    return result


def _vllm_config(
    state_dir,
    *,
    producer,
    rank=0,
    tp_size=4,
    max_num_seqs=1,
    prefix_caching=False,
    speculative=None,
    pp=1,
    dp=1,
    dcp=1,
    world_size=None,
    max_bt=16,
    max_model_len=64,
    model="/models/qwen4",
    dtype="torch.float16",
    extra=None,
    kv_role=None,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(model=model, dtype=dtype, max_model_len=max_model_len),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            decode_context_parallel_size=dcp,
            world_size=tp_size if world_size is None else world_size,
            rank=rank,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs, max_num_batched_tokens=max_bt),
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching),
        speculative_config=speculative,
        kv_transfer_config=SimpleNamespace(
            kv_connector="PdHandoffConnector910A",
            kv_connector_module_path="pd_connector_910a",
            kv_role=kv_role or ("kv_producer" if producer else "kv_consumer"),
            kv_connector_extra_config={"state_dir": str(state_dir)} if extra is None else extra,
        ),
    )


def _connector(mod, vllm_config, groups, *, role, num_blocks=16):
    return mod.PdHandoffConnector910A(vllm_config, role, SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=groups))


def _scheduler(mod, state_dir, groups, *, producer, **kwargs):
    num_blocks = kwargs.pop("num_blocks", 16)
    config = _vllm_config(state_dir, producer=producer, **kwargs)
    return _connector(mod, config, groups, role=_Role.SCHEDULER, num_blocks=num_blocks)


def _workers(mod, state_dir, groups, caches_by_rank, *, producer, **kwargs):
    workers = []
    for rank, caches in enumerate(caches_by_rank):
        config = _vllm_config(state_dir, producer=producer, rank=rank, **kwargs)
        worker = _connector(mod, config, groups, role=_Role.WORKER)
        worker.register_kv_caches(caches)
        workers.append(worker)
    return workers


def _new_request(req_id, prompt, block_ids, **overrides):
    fields = dict(
        req_id=req_id,
        prompt_token_ids=list(prompt),
        prompt_embeds=None,
        mm_features=[],
        lora_request=None,
        prompt_is_token_ids=[True] * len(prompt),
        sampling_params=SimpleNamespace(max_tokens=1),
        block_ids=tuple(tuple(group) for group in block_ids),
        num_computed_tokens=0,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _scheduler_output(*requests, scheduled=None, **overrides):
    scheduled = {req.req_id: len(req.prompt_token_ids or []) for req in requests} if scheduled is None else scheduled
    fields = dict(
        scheduled_new_reqs=list(requests),
        num_scheduled_tokens=scheduled,
        total_num_scheduled_tokens=sum(scheduled.values()),
        scheduled_spec_decode_tokens={},
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _consumer_request(request_id, prompt):
    return SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=list(prompt),
        num_prompt_tokens=len(prompt),
        prompt_embeds=None,
        mm_features=[],
        lora_request=None,
    )


def _produce(mod, state_dir, groups, p_workers, p_ids, prompt, *, max_model_len=64, rank_caches=None):
    meta = _scheduler(mod, state_dir, groups, producer=True, max_model_len=max_model_len).build_connector_meta(
        _scheduler_output(_new_request("p-0", prompt, p_ids))
    )
    assert len(meta.saves) == 1
    for worker in p_workers:
        worker.bind_connector_metadata(meta)
        worker.start_load_kv(None)
        for name in ("l0.attn", "l0.raw", "l1.gdn", "l2.ple"):
            worker.wait_for_layer_load(name)
            worker.save_kv_layer(name, None, None)
        worker.wait_for_save()
        worker.clear_connector_metadata()
    return meta


def _restore(mod, state_dir, groups, d_workers, d_ids, prompt, *, max_model_len=64):
    request = _consumer_request("d-0", list(prompt) + [999])
    sched = _scheduler(mod, state_dir, groups, producer=False, max_model_len=max_model_len)
    assert sched.get_num_new_matched_tokens(request, 0) == (len(prompt), False)
    sched.update_state_after_alloc(request, _Blocks(d_ids), len(prompt))
    meta = sched.build_connector_meta(SimpleNamespace())
    assert len(meta.loads) == 1
    for worker in d_workers:
        worker.bind_connector_metadata(meta)
        worker.start_load_kv(None, request_ids=["d-0"])
        for name in ("l0.attn", "l0.raw", "l1.gdn", "l2.ple"):
            worker.wait_for_layer_load(name)
            worker.save_kv_layer(name, None, None)
        worker.wait_for_save()
        worker.clear_connector_metadata()
    return meta


def _rewrite_metadata(mod, path, **changes):
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
        descriptor = json.loads(handle.metadata()[mod._METADATA_KEY])
    descriptor.update(changes)
    save_file(tensors, str(path), metadata={mod._METADATA_KEY: json.dumps(descriptor)})


def _expect_value_error(function, match):
    with pytest.raises(ValueError, match=match):
        function()


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_roundtrip_restores_exact_pages_and_helpers(mod, tmp_path):
    groups, num_blocks = _layout()
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o700)
    prompt = [10, 20, 30, 40, 50, 60, 70, 80]
    p_ids, _ = _alloc([2, 1, 1, 1], 1)  # cdiv(8, 4) = 2 attention blocks + 3 state blocks
    d_ids, _ = _alloc([3, 1, 1, 1], 6)  # D allocates cdiv(9, 4) = 3 attention blocks; last is untouched

    p_caches = [_caches(groups, num_blocks, offset=10_000 * rank) for rank in range(4)]
    p_workers = _workers(mod, state_dir, groups, p_caches, producer=True, max_model_len=64)
    meta = _produce(mod, state_dir, groups, p_workers, p_ids, prompt, max_model_len=64)

    expected_files = sorted(f"handoff.r{rank}.safetensors" for rank in range(4))
    assert sorted(os.listdir(state_dir)) == expected_files
    for name in expected_files:
        assert stat.S_IMODE(os.stat(state_dir / name).st_mode) == 0o600
    descriptor = mod.read_descriptor(str(state_dir), 4)
    assert descriptor is not None and descriptor["prefix_tokens"] == prompt
    assert descriptor["group_block_counts"] == [2, 1, 1, 1]
    assert mod.wait_for_handoff(str(state_dir), prompt, 4, timeout_s=1.0) == descriptor
    assert mod.handoff_paths(str(state_dir), 4) == [str(state_dir / name) for name in expected_files]
    with pytest.raises(ValueError, match="different prefix"):
        mod.wait_for_handoff(str(state_dir), prompt[:-1], 4, timeout_s=0.1)

    # A second save is refused; the first handoff's files are bit-identical afterwards.
    written = {name: (state_dir / name).read_bytes() for name in expected_files}
    for worker in p_workers:
        worker.bind_connector_metadata(meta)
        with pytest.raises(FileExistsError):
            worker.wait_for_save()
        worker.clear_connector_metadata()
    assert {name: (state_dir / name).read_bytes() for name in expected_files} == written
    assert mod.read_descriptor(str(state_dir), 4) == descriptor

    d_caches = [_caches(groups, num_blocks, fill=-7.0) for _ in range(4)]
    before = [{name: tensor.clone() for name, tensor in caches.items()} for caches in d_caches]
    d_workers = _workers(mod, state_dir, groups, d_caches, producer=False, max_model_len=128)
    _restore(mod, str(state_dir), groups, d_workers, d_ids, prompt, max_model_len=128)

    for rank in range(4):
        for gi, group in enumerate(groups):
            scale = 2 if gi == 0 else 1
            for name in group.layer_names:
                source, target, original = p_caches[rank][name], d_caches[rank][name], before[rank][name]
                for p_block, d_block in zip(p_ids[gi], d_ids[gi], strict=False):
                    src = source[p_block * scale : (p_block + 1) * scale]
                    dst = target[d_block * scale : (d_block + 1) * scale]
                    assert torch.equal(dst, src), f"rank={rank} layer={name} p={p_block} d={d_block}"
                if gi == 0:
                    untouched = d_ids[gi][-1]  # D's extra attention block
                    assert torch.equal(target[untouched * scale : (untouched + 1) * scale], original[untouched * scale : (untouched + 1) * scale])


def test_private_state_dir_and_config_validation(mod, tmp_path):
    groups, num_blocks = _layout()
    fresh = tmp_path / "fresh"
    fresh.mkdir(mode=0o700)
    _scheduler(mod, fresh, groups, producer=True)  # empty 0700 dir accepted
    created = _scheduler(mod, tmp_path / "created", groups, producer=True)
    assert created._state_dir == str(tmp_path / "created")
    assert stat.S_IMODE(os.stat(tmp_path / "created").st_mode) == 0o700

    non_empty = tmp_path / "non_empty"
    non_empty.mkdir(mode=0o700)
    (non_empty / "stale").write_text("x")
    _expect_value_error(lambda: _scheduler(mod, non_empty, groups, producer=True), "must be empty")
    _scheduler(mod, non_empty, groups, producer=False)  # consumer may observe a non-empty dir

    loose = tmp_path / "loose"
    # A private deployment may use umask 0077, which would turn mkdir(0755)
    # into an owner-only directory and never exercise the rejection path.
    loose.mkdir(mode=0o700)
    loose.chmod(0o755)
    assert stat.S_IMODE(loose.stat().st_mode) == 0o755
    _expect_value_error(lambda: _scheduler(mod, loose, groups, producer=False), "0700")
    link = tmp_path / "link"
    link.symlink_to(fresh)
    _expect_value_error(lambda: _scheduler(mod, link, groups, producer=False), "real directory")
    _expect_value_error(lambda: _scheduler(mod, "relative/dir", groups, producer=False), "absolute")

    empty = tmp_path / "empty_extra"
    empty.mkdir(mode=0o700)
    _expect_value_error(lambda: _scheduler(mod, empty, groups, producer=True, max_num_seqs=2), "max_num_seqs")
    _expect_value_error(lambda: _scheduler(mod, empty, groups, producer=True, prefix_caching=True), "enable_prefix_caching")
    _expect_value_error(lambda: _scheduler(mod, empty, groups, producer=True, speculative=object()), "speculative")
    _expect_value_error(lambda: _scheduler(mod, empty, groups, producer=True, pp=2), "TP only")
    _expect_value_error(lambda: _scheduler(mod, empty, groups, producer=True, world_size=8), "TP only")
    _expect_value_error(lambda: _scheduler(mod, empty, groups, producer=True, dcp=2), "TP only")
    _expect_value_error(
        lambda: _scheduler(mod, empty, groups, producer=True, extra={"state_dir": str(empty), "other": 1}),
        "unsupported kv_connector_extra_config",
    )
    _expect_value_error(lambda: _scheduler(mod, empty, groups, producer=True, kv_role="kv_both"), "kv_role")

    assert mod.make_kv_transfer_config(str(fresh), producer=True) == {
        "kv_connector": "PdHandoffConnector910A",
        "kv_connector_module_path": "pd_connector_910a",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"state_dir": str(fresh)},
    }
    assert mod.make_kv_transfer_config(str(fresh), producer=False)["kv_role"] == "kv_consumer"
    with pytest.raises(ValueError, match="absolute"):
        mod.make_kv_transfer_config("relative", producer=True)


def test_producer_rejects_invalid_first_requests(mod, tmp_path):
    groups, num_blocks = _layout()
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    p_ids, _ = _alloc([2, 1, 1, 1], 1)

    def run_case(name, output):
        state_dir = tmp_path / name
        state_dir.mkdir(mode=0o700)
        sched = _scheduler(mod, state_dir, groups, producer=True)
        meta = sched.build_connector_meta(output)
        assert meta.saves == (), name
        # A producer considers its first scheduled request once and never retries.
        retry = sched.build_connector_meta(_scheduler_output(_new_request("p-0", prompt, p_ids)))
        assert retry.saves == (), name
        assert list(state_dir.iterdir()) == []

    run_case("max_tokens_2", _scheduler_output(_new_request("p-0", prompt, p_ids, sampling_params=SimpleNamespace(max_tokens=2))))
    run_case("chunked", _scheduler_output(_new_request("p-0", prompt, p_ids), scheduled={"p-0": 4}, total_num_scheduled_tokens=4))
    run_case("already_computed", _scheduler_output(_new_request("p-0", prompt, p_ids, num_computed_tokens=1)))
    run_case("mm_features", _scheduler_output(_new_request("p-0", prompt, p_ids, mm_features=[object()])))
    run_case("prompt_embeds", _scheduler_output(_new_request("p-0", prompt, p_ids, prompt_embeds=torch.zeros(8, 4))))
    run_case("lora", _scheduler_output(_new_request("p-0", prompt, p_ids, lora_request=object())))
    run_case("spec_tokens", _scheduler_output(_new_request("p-0", prompt, p_ids), scheduled_spec_decode_tokens={"p-0": [1]}))
    run_case("multi_req", _scheduler_output(_new_request("p-0", prompt, p_ids), _new_request("p-1", prompt, p_ids)))
    run_case("bad_blocks", _scheduler_output(_new_request("p-0", prompt, p_ids[:3] + ((99, 98),))))

    state_dir = tmp_path / "long_prompt"
    state_dir.mkdir(mode=0o700)
    long_prompt = list(range(16))
    long_ids, _ = _alloc([4, 1, 1, 1], 1)
    sched = _scheduler(mod, state_dir, groups, producer=True, max_bt=16)
    meta = sched.build_connector_meta(_scheduler_output(_new_request("p-0", long_prompt, long_ids)))
    assert meta.saves == ()

    # A rejected request still consumes the single attempt; an empty step is a silent no-op.
    state_dir = tmp_path / "empty_then_valid"
    state_dir.mkdir(mode=0o700)
    sched = _scheduler(mod, state_dir, groups, producer=True)
    assert sched.build_connector_meta(SimpleNamespace()).saves == ()
    meta = sched.build_connector_meta(_scheduler_output(_new_request("p-0", prompt, p_ids)))
    assert len(meta.saves) == 1 and meta.loads == ()
    assert sched.build_connector_meta(_scheduler_output(_new_request("p-1", prompt, p_ids))).saves == ()


def test_readiness_partial_ranks_then_hit_and_mismatches(mod, tmp_path, caplog):
    groups, num_blocks = _layout()
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o700)
    prompt = [10, 20, 30, 40, 50, 60, 70, 80]
    p_ids, _ = _alloc([2, 1, 1, 1], 1)
    d_ids, _ = _alloc([3, 1, 1, 1], 6)
    p_caches = [_caches(groups, num_blocks, offset=10_000 * rank) for rank in range(4)]
    p_workers = _workers(mod, state_dir, groups, p_caches, producer=True)
    meta = _scheduler(mod, state_dir, groups, producer=True).build_connector_meta(
        _scheduler_output(_new_request("p-0", prompt, p_ids, sampling_params=SimpleNamespace(max_tokens=1)))
    )
    assert len(meta.saves) == 1
    for worker in p_workers[:3]:  # rank 3 has not published yet
        worker.bind_connector_metadata(meta)
        worker.wait_for_save()
        worker.clear_connector_metadata()
    request = _consumer_request("d-0", prompt + [999])
    d_sched = _scheduler(mod, str(state_dir), groups, producer=False)
    assert d_sched.get_num_new_matched_tokens(request, 0) == (None, False)
    with pytest.raises(TimeoutError):
        mod.wait_for_handoff(str(state_dir), prompt, 4, timeout_s=0.02)
    assert mod.read_descriptor(str(state_dir), 4) is None
    p_workers[3].bind_connector_metadata(meta)
    p_workers[3].wait_for_save()
    p_workers[3].clear_connector_metadata()
    with caplog.at_level(logging.INFO):
        assert d_sched.get_num_new_matched_tokens(request, 0) == (len(prompt), False)
    assert any("prefix hit" in record.message for record in caplog.records)
    assert d_sched.get_num_new_matched_tokens(request, 1) == (0, False)
    assert d_sched.get_num_new_matched_tokens(_consumer_request("d-1", prompt + [999]), 0) == (len(prompt), False)

    # Request-side mismatches: wrong prefix, too short, too long.
    assert d_sched.get_num_new_matched_tokens(_consumer_request("d-2", [99] + prompt[1:] + [999]), 0) == (0, False)
    assert d_sched.get_num_new_matched_tokens(_consumer_request("d-3", [prompt[0], 999]), 0) == (0, False)
    too_long = _scheduler(mod, str(state_dir), groups, producer=False, max_bt=8)
    assert too_long.get_num_new_matched_tokens(request, 0) == (0, False)

    # Engine-config mismatches: num_blocks, model/dtype, and TP size.
    assert _scheduler(mod, str(state_dir), groups, producer=False, num_blocks=32).get_num_new_matched_tokens(request, 0) == (0, False)
    assert _scheduler(mod, str(state_dir), groups, producer=False, model="/models/other").get_num_new_matched_tokens(request, 0) == (0, False)
    assert _scheduler(mod, str(state_dir), groups, producer=False, dtype="torch.bfloat16").get_num_new_matched_tokens(request, 0) == (0, False)
    assert _scheduler(mod, str(state_dir), groups, producer=False, tp_size=2).get_num_new_matched_tokens(request, 0) == (0, False)

    # Rank-file corruption and cross-rank inconsistency are misses, never a hit.
    rank3 = state_dir / "handoff.r3.safetensors"
    original = rank3.read_bytes()
    rank3.write_bytes(b"garbage")
    assert d_sched.get_num_new_matched_tokens(request, 0) == (0, False)
    rank3.write_bytes(original)
    _rewrite_metadata(mod, rank3, prefix_tokens=prompt[:-1] + [81])
    assert d_sched.get_num_new_matched_tokens(request, 0) == (0, False)
    rank3.write_bytes(original)
    _rewrite_metadata(mod, rank3, config_sig="0" * 64)
    assert d_sched.get_num_new_matched_tokens(request, 0) == (0, False)
    rank3.write_bytes(original)
    _rewrite_metadata(mod, rank3, tp_size=8)
    assert d_sched.get_num_new_matched_tokens(request, 0) == (0, False)
    rank3.write_bytes(original)
    _rewrite_metadata(mod, rank3, tp_rank=0)
    assert d_sched.get_num_new_matched_tokens(request, 0) == (0, False)
    rank3.write_bytes(original)
    assert d_sched.get_num_new_matched_tokens(request, 0) == (len(prompt), False)
    assert mod.read_descriptor(str(state_dir), 4) is not None


def test_consumer_layout_mismatch_and_producer_no_clobber(mod, tmp_path, monkeypatch):
    groups, num_blocks = _layout()
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o700)
    prompt = [10, 20, 30, 40, 50, 60, 70, 80]
    p_ids, _ = _alloc([2, 1, 1, 1], 1)
    d_ids, _ = _alloc([3, 1, 1, 1], 6)
    p_caches = [_caches(groups, num_blocks, offset=10_000 * rank) for rank in range(4)]
    p_workers = _workers(mod, state_dir, groups, p_caches, producer=True)
    meta = _produce(mod, str(state_dir), groups, p_workers, p_ids, prompt)
    assert meta.loads == ()

    # Same config_sig (schedule hits) but the live page layout differs: HybridPages.restore rejects it.
    d_caches = [_caches(groups, num_blocks, fill=-7.0) for _ in range(4)]
    for caches in d_caches:
        for name in ("l0.attn", "l3.attn"):
            caches[name] = caches[name][:num_blocks]  # scale 1 instead of 2
    d_sched = _scheduler(mod, str(state_dir), groups, producer=False)
    d_workers = _workers(mod, str(state_dir), groups, d_caches, producer=False)
    request = _consumer_request("d-0", prompt + [999])
    assert d_sched.get_num_new_matched_tokens(request, 0) == (len(prompt), False)
    d_sched.update_state_after_alloc(request, _Blocks(d_ids), len(prompt))
    load_meta = d_sched.build_connector_meta(SimpleNamespace())
    worker = d_workers[0]
    worker.bind_connector_metadata(load_meta)
    with pytest.raises(ValueError):
        worker.start_load_kv(None, request_ids=["d-0"])
    worker.clear_connector_metadata()

    # Worker identity checks: a rank file whose tp_rank does not match the worker is rejected.
    rank0 = state_dir / "handoff.r0.safetensors"
    original = rank0.read_bytes()
    _rewrite_metadata(mod, rank0, tp_rank=1)
    good_workers = _workers(mod, str(state_dir), groups, [_caches(groups, num_blocks, fill=-7.0) for _ in range(4)], producer=False)
    worker = good_workers[0]
    worker.bind_connector_metadata(load_meta)
    with pytest.raises(RuntimeError, match="descriptor"):
        worker.start_load_kv(None, request_ids=["d-0"])
    worker.clear_connector_metadata()
    rank0.write_bytes(original)

    # A device copy that returns without writing must fail before forward.
    worker.bind_connector_metadata(load_meta)
    with monkeypatch.context() as m:
        m.setattr(worker._pages, "restore", lambda blocks, payload: None)
        with pytest.raises(RuntimeError, match="readback mismatch"):
            worker.start_load_kv(None, request_ids=["d-0"])
    worker.clear_connector_metadata()

    # Atomic no-clobber publication: existing rank files are never overwritten.
    before = {name: (state_dir / name).read_bytes() for name in os.listdir(state_dir)}
    p_workers[0].bind_connector_metadata(meta)
    with pytest.raises(FileExistsError):
        p_workers[0].wait_for_save()
    p_workers[0].clear_connector_metadata()
    with pytest.raises(FileExistsError):
        mod._write_rank_file(state_dir / "handoff.r0.safetensors", {"x": torch.zeros(1)}, {"format": "x"})
    assert {name: (state_dir / name).read_bytes() for name in os.listdir(state_dir)} == before
    assert sorted(os.listdir(state_dir)) == sorted(f"handoff.r{rank}.safetensors" for rank in range(4))


def test_warmup_noop_hooks_and_role_misuse(mod, tmp_path):
    groups, num_blocks = _layout()
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o700)
    caches = [_caches(groups, num_blocks, fill=1.0) for _ in range(4)]
    p_workers = _workers(mod, state_dir, groups, caches, producer=True)
    d_workers = _workers(mod, state_dir, groups, caches, producer=False)
    p_sched = _scheduler(mod, state_dir, groups, producer=True)
    d_sched = _scheduler(mod, state_dir, groups, producer=False)

    # Empty/unrelated steps: empty metadata and no-op worker hooks.
    empty_sched_meta = p_sched.build_connector_meta(SimpleNamespace())
    assert empty_sched_meta.saves == () and empty_sched_meta.loads == ()
    assert d_sched.build_connector_meta(SimpleNamespace()).loads == ()
    for worker in p_workers + d_workers:
        for metadata in (empty_sched_meta, object(), None):
            worker.bind_connector_metadata(metadata)
            worker.start_load_kv(None)
            worker.wait_for_layer_load("l0.attn")
            worker.save_kv_layer("l0.attn", torch.zeros(1), None)
            worker.wait_for_save()
            worker.clear_connector_metadata()
        assert not worker.has_connector_metadata()
    assert list(state_dir.iterdir()) == []
    for worker in p_workers + d_workers:
        assert worker.request_finished_all_groups(None, ()) == (False, None)
        assert worker.may_load_async(SimpleNamespace(kv_transfer_params={"do_remote_prefill": True})) is False

    # Role misuse fails loudly instead of silently dropping work.
    save_meta = mod.PdHandoffMetadata(
        saves=(mod.TransferSpec("r", ((1,), (2,), (3,), (4,)), {"format": mod._FORMAT, "prefix_len": 1, "prefix_tokens": [1], "config_sig": "x", "tp_size": 4, "num_blocks": 16, "group_block_counts": [1, 1, 1, 1]}),)
    )
    load_meta = mod.PdHandoffMetadata(
        loads=(mod.TransferSpec("r", ((1,), (2,), (3,), (4,)), {"format": mod._FORMAT, "prefix_len": 1, "prefix_tokens": [1], "config_sig": "x", "tp_size": 4, "num_blocks": 16, "group_block_counts": [1, 1, 1, 1]}),)
    )
    p_workers[0].bind_connector_metadata(load_meta)
    with pytest.raises(RuntimeError, match="producer received load"):
        p_workers[0].start_load_kv(None)
    p_workers[0].clear_connector_metadata()
    d_workers[0].bind_connector_metadata(save_meta)
    with pytest.raises(RuntimeError, match="consumer received save"):
        d_workers[0].wait_for_save()
    d_workers[0].clear_connector_metadata()

    # Consumer helpers with a malformed request/block allocation fail before any file is read.
    assert d_sched.get_num_new_matched_tokens(_consumer_request("d-0", [5]), 0) == (0, False)
    with pytest.raises(RuntimeError, match="external token count"):
        d_sched.update_state_after_alloc(_consumer_request("d-0", [1, 2, 3]), _Blocks([[1], [2], [3], [4]]), 5)
    assert mod.read_descriptor(str(state_dir), 4) is None
    assert mod.read_descriptor(str(tmp_path / "missing"), 4) is None
    with pytest.raises(ValueError, match="empty"):
        mod.wait_for_handoff(str(state_dir), [], 4)
