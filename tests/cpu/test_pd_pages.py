"""CPU contract tests for the 910A hybrid cache page packer."""

import types

import pytest
import torch
from helpers import load_overlay

M = load_overlay("distributed/kv_transfer/pages_910a.py")
HybridPages = M.HybridPages


def _config(num_blocks, *groups):
    return types.SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[types.SimpleNamespace(layer_names=list(group)) for group in groups],
    )


def _simple():
    num_blocks = 4
    caches = {
        "a": torch.arange(num_blocks * 2 * 3, dtype=torch.float16).reshape(num_blocks, 2, 3),
        "b": torch.arange(num_blocks * 4, dtype=torch.float32).reshape(num_blocks, 4),
        "c": (torch.arange(num_blocks * 2, dtype=torch.int64).reshape(num_blocks, 2),),
    }
    return _config(num_blocks, ["a"], ["b", "c"]), caches


def _clone_value(value):
    if isinstance(value, (tuple, list)):
        return type(value)(_clone_value(item) for item in value)
    return value.clone()


def _full_like_value(value, fill):
    if isinstance(value, (tuple, list)):
        return type(value)(_full_like_value(item, fill) for item in value)
    return torch.full_like(value, fill)


def _bits_equal(left, right):
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and torch.equal(left.detach().contiguous().view(torch.uint8), right.detach().contiguous().view(torch.uint8))
    )


def _block(tensor, block_id, num_blocks):
    scale = tensor.shape[0] // num_blocks
    return tensor[block_id * scale : (block_id + 1) * scale]


def test_pack_restore_hybrid_roles_bits_strides_and_pool_sharing(tmp_path):
    num_blocks = 8
    page_scale = 3
    qsa_shape = (num_blocks * page_scale, 2, 4, 4)
    # QSA main and GDN conv share one float16 slab, with gaps between QSA pages.
    slab = torch.arange(5000, dtype=torch.float16)
    qsa_k = torch.as_strided(slab, qsa_shape, (64, 16, 4, 1), 0)
    qsa_v = torch.as_strided(slab, qsa_shape, (64, 16, 4, 1), 2048)
    gdn_conv = torch.as_strided(slab, (num_blocks, 3, 8), (24, 8, 1), 4096)
    assert qsa_k.untyped_storage().data_ptr() == gdn_conv.untyped_storage().data_ptr()
    gdn_ssm = torch.randn(num_blocks, 4, 2, dtype=torch.float32)
    compressed = torch.arange(num_blocks * page_scale * 8, dtype=torch.float16).reshape(
        num_blocks * page_scale, 1, 2, 4
    )
    raw_bits = torch.tensor(
        [
            [0x7FF0000000000001, -1],
            [0x7FFFFFFFFFFFFFFF, 0x0000000000000001],
            [0x7FF8000000000000, -2],
            [0x3FF0000000000000, 0x4000000000000000],
            [0x7FF0000000000002, 0x7FF0000000000003],
            [0x0000000000000000, -3],
            [0x7FF0000000000004, 0x7FF8000000000001],
            [0x123456789ABCDEF0, -4],
        ],
        dtype=torch.int64,
    )
    raw = torch.empty(num_blocks, 2, 4, dtype=torch.float16)
    raw.view(torch.int64).copy_(raw_bits.unsqueeze(-1))
    ple = torch.randn(num_blocks, 2, 8, dtype=torch.float16)
    hidden = torch.randn(num_blocks, 1, 2, 4, dtype=torch.float32)
    caches = {
        "qsa_main": (qsa_k, qsa_v),
        "qsa_compressed": [compressed],
        "gdn": (gdn_conv, gdn_ssm),
        "qsa_raw": raw,
        "ple": ple,
        "hidden": hidden,
        "unused": torch.full((num_blocks, 2), 17.0),
    }
    config = _config(
        num_blocks,
        ["qsa_main", "qsa_compressed"],
        ["gdn"],
        ["qsa_raw"],
        ["ple"],
        ["hidden"],
    )
    pages = HybridPages(config, caches)
    block_ids = ([1, 3], [4], [2, 5], [6], [7])
    selected = {
        layer_name: set(ids)
        for group, ids in zip(config.kv_cache_groups, block_ids, strict=True)
        for layer_name in group.layer_names
    }
    before = {
        name: tuple(t.clone() for t in (value if isinstance(value, (tuple, list)) else (value,)))
        for name, value in caches.items()
    }

    packed = pages.pack(block_ids)
    assert set(packed) == {
        "g0.qsa_main.c0.i0",
        "g0.qsa_main.c0.i1",
        "g0.qsa_main.c1.i0",
        "g0.qsa_main.c1.i1",
        "g0.qsa_compressed.c0.i0",
        "g0.qsa_compressed.c0.i1",
        "g1.gdn.c0.i0",
        "g1.gdn.c1.i0",
        "g2.qsa_raw.c0.i0",
        "g2.qsa_raw.c0.i1",
        "g3.ple.c0.i0",
        "g4.hidden.c0.i0",
    }
    assert not any(".b" in key for key in packed)
    for tensor in packed.values():
        assert tensor.device.type == "cpu" and tensor.is_contiguous()
    assert len({tensor.untyped_storage().data_ptr() for tensor in packed.values()}) == len(packed)
    assert torch.equal(packed["g2.qsa_raw.c0.i0"].view(torch.int64), raw_bits[2:3].unsqueeze(-1))
    assert torch.equal(packed["g2.qsa_raw.c0.i1"].view(torch.int64), raw_bits[5:6].unsqueeze(-1))

    # Mutating live caches must not alter the already-packed host snapshot.
    packed_before = {key: tensor.clone() for key, tensor in packed.items()}
    for name, value in caches.items():
        if name == "unused":
            continue
        for tensor in value if isinstance(value, (tuple, list)) else (value,):
            tensor.fill_(-7)
    for key, tensor in packed.items():
        assert _bits_equal(tensor, packed_before[key])

    assert pages.restore(block_ids, packed) is None
    for name, components in before.items():
        if name == "unused":
            assert torch.equal(caches[name], torch.full_like(caches[name], 17.0))
            continue
        live = caches[name] if isinstance(caches[name], (tuple, list)) else (caches[name],)
        for old, new in zip(components, live):
            for block_id in range(num_blocks):
                if block_id in selected[name]:
                    assert _bits_equal(_block(new, block_id, num_blocks), _block(old, block_id, num_blocks))
                else:
                    assert _bits_equal(
                        _block(new, block_id, num_blocks),
                        torch.full_like(_block(old, block_id, num_blocks), -7),
                    )

    safetensors = pytest.importorskip("safetensors.torch")
    path = tmp_path / "pages.safetensors"
    safetensors.save_file(packed, path)
    loaded = safetensors.load_file(path)
    for name, value in caches.items():
        if name == "unused":
            continue
        for tensor in value if isinstance(value, (tuple, list)) else (value,):
            tensor.fill_(-9)
    pages.restore(block_ids, loaded)
    for name, components in before.items():
        if name == "unused":
            continue
        live = caches[name] if isinstance(caches[name], (tuple, list)) else (caches[name],)
        for old, new in zip(components, live):
            for block_id in selected[name]:
                assert _bits_equal(_block(new, block_id, num_blocks), _block(old, block_id, num_blocks))


def test_logical_index_maps_different_pd_ids_with_nonuniform_scales():
    num_blocks = 8
    main_shape = (num_blocks * 3, 2, 2)
    caches = {
        "qsa_main": (
            torch.arange(num_blocks * 3 * 4, dtype=torch.float16).reshape(main_shape),
            torch.arange(num_blocks * 3 * 4, dtype=torch.float16).reshape(main_shape).flip(0),
        ),
        "qsa_compressed": torch.arange(num_blocks * 2 * 2, dtype=torch.float16).reshape(num_blocks * 2, 1, 2),
        "gdn": (
            torch.arange(num_blocks * 2 * 4, dtype=torch.float16).reshape(num_blocks * 2, 2, 2),
            torch.arange(num_blocks * 4 * 2, dtype=torch.float32).reshape(num_blocks * 4, 2),
        ),
        "ple": torch.arange(num_blocks * 3, dtype=torch.float16).reshape(num_blocks, 3),
    }
    config = _config(num_blocks, ["qsa_main", "qsa_compressed"], ["gdn"], ["ple"])
    pages = HybridPages(config, caches)
    source_ids = ([3, 1], [2], [4])
    destination_ids = ([5, 4], [6], [7])
    packed = pages.pack(source_ids)
    assert set(packed) == {
        "g0.qsa_main.c0.i0",
        "g0.qsa_main.c0.i1",
        "g0.qsa_main.c1.i0",
        "g0.qsa_main.c1.i1",
        "g0.qsa_compressed.c0.i0",
        "g0.qsa_compressed.c0.i1",
        "g1.gdn.c0.i0",
        "g1.gdn.c1.i0",
        "g2.ple.c0.i0",
    }
    assert packed["g0.qsa_main.c0.i0"].shape == (3, 2, 2)
    assert packed["g0.qsa_compressed.c0.i0"].shape == (2, 1, 2)
    assert packed["g1.gdn.c1.i0"].shape == (4, 2)

    destination = {
        "qsa_main": (
            torch.full_like(caches["qsa_main"][0], -77),
            torch.full_like(caches["qsa_main"][1], -77),
        ),
        "qsa_compressed": torch.full_like(caches["qsa_compressed"], -77),
        "gdn": (
            torch.full_like(caches["gdn"][0], -77),
            torch.full_like(caches["gdn"][1], -77),
        ),
        "ple": torch.full_like(caches["ple"], -77),
    }
    pages = HybridPages(config, destination)
    pages.restore(destination_ids, packed)

    for src_component, dst_component in zip(caches["qsa_main"], destination["qsa_main"]):
        assert _bits_equal(_block(dst_component, 5, num_blocks), _block(src_component, 3, num_blocks))
        assert _bits_equal(_block(dst_component, 4, num_blocks), _block(src_component, 1, num_blocks))
    assert _bits_equal(
        _block(destination["qsa_compressed"], 5, num_blocks),
        _block(caches["qsa_compressed"], 3, num_blocks),
    )
    assert _bits_equal(
        _block(destination["qsa_compressed"], 4, num_blocks),
        _block(caches["qsa_compressed"], 1, num_blocks),
    )
    assert _bits_equal(_block(destination["gdn"][0], 6, num_blocks), _block(caches["gdn"][0], 2, num_blocks))
    assert _bits_equal(_block(destination["gdn"][1], 6, num_blocks), _block(caches["gdn"][1], 2, num_blocks))
    assert _bits_equal(_block(destination["ple"], 7, num_blocks), _block(caches["ple"], 4, num_blocks))

    untouched = {
        "qsa_main": (5, 4),
        "qsa_compressed": (5, 4),
        "gdn": (6,),
        "ple": (7,),
    }
    for name, blocks in untouched.items():
        dst_value = destination[name]
        for tensor in dst_value if isinstance(dst_value, (tuple, list)) else (dst_value,):
            for block_id in range(num_blocks):
                if block_id not in blocks:
                    assert torch.equal(
                        _block(tensor, block_id, num_blocks),
                        torch.full_like(_block(tensor, block_id, num_blocks), -77),
                    )


def test_bad_block_ids_and_bad_configs():
    config, caches = _simple()
    pages = HybridPages(config, caches)
    bad_ids = [
        ([1],),
        ([1, 1], [2]),
        ([1], [1]),
        ([0], [2]),
        ([0, 1], [2]),
        ([0], [0]),
        ([4], [2]),
        ([-1], [2]),
        ([True], [2]),
        ([1.0], [2]),
        ("1", [2]),
        (1, 2),
        ([1], [2, 3, 4]),
        ([], [2]),
    ]
    for block_ids in bad_ids:
        with pytest.raises(ValueError):
            pages.pack(block_ids)

    for bad_caches in ({}, {"a": caches["a"]}, {"a": torch.zeros(5, 2), "b": caches["b"]}):
        with pytest.raises(ValueError):
            HybridPages(config, bad_caches)
    with pytest.raises(ValueError):
        HybridPages(config, [caches["a"], caches["b"]])
    with pytest.raises(ValueError):
        HybridPages(_config(4, ["a"], ["a"]), {"a": caches["a"]})
    with pytest.raises(ValueError):
        HybridPages(_config(4, []), {})
    with pytest.raises(ValueError):
        HybridPages(_config(4, ["a"]), {"a": ()})
    with pytest.raises(ValueError):
        HybridPages(_config(4, ["a"]), {"a": [torch.zeros(4, 2), 3]})
    with pytest.raises(ValueError):
        HybridPages(_config(4, ["a"]), {"a": torch.tensor(1.0)})
    with pytest.raises(ValueError):
        HybridPages(_config(0, ["a"]), {"a": torch.zeros(4, 2)})


def test_restore_validates_entire_payload_before_writing():
    config, caches = _simple()
    pages = HybridPages(config, caches)
    block_ids = ([1], [2])
    good = pages.pack(block_ids)
    assert set(good) == {"g0.a.c0.i0", "g1.b.c0.i0", "g1.c.c0.i0"}
    destination = {name: _clone_value(value) for name, value in caches.items()}
    pages = HybridPages(config, destination)

    bad_payloads = []
    missing = dict(good)
    missing.pop("g1.b.c0.i0")
    bad_payloads.append(missing)
    extra = dict(good)
    extra["g1.b.c0.i1"] = good["g1.b.c0.i0"]
    bad_payloads.append(extra)
    wrong_dtype = dict(good)
    wrong_dtype["g1.b.c0.i0"] = good["g1.b.c0.i0"].to(torch.float16)
    bad_payloads.append(wrong_dtype)
    wrong_shape = dict(good)
    wrong_shape["g1.b.c0.i0"] = good["g1.b.c0.i0"].unsqueeze(0)
    bad_payloads.append(wrong_shape)
    not_tensor = dict(good)
    not_tensor["g1.b.c0.i0"] = [1, 2]
    bad_payloads.append(not_tensor)
    # An invalid late component must not fail in copy_ after earlier writes.
    for invalid in (torch.empty((1, 4), device="meta"), torch.zeros(1, 8)[:, ::2]):
        bad_payloads.append({**good, "g1.b.c0.i0": invalid})
    non_string_key = dict(good)
    non_string_key[1] = good["g1.b.c0.i0"]
    bad_payloads.append(non_string_key)
    bad_payloads.append([good])

    sentinel = {name: _full_like_value(value, 123) for name, value in destination.items()}
    for payload in bad_payloads:
        for name, value in destination.items():
            for tensor, sentinel_tensor in zip(
                value if isinstance(value, (tuple, list)) else (value,),
                sentinel[name] if isinstance(sentinel[name], (tuple, list)) else (sentinel[name],),
            ):
                tensor.copy_(sentinel_tensor)
        with pytest.raises(ValueError):
            pages.restore(block_ids, payload)
        for name, value in destination.items():
            for tensor, sentinel_tensor in zip(
                value if isinstance(value, (tuple, list)) else (value,),
                sentinel[name] if isinstance(sentinel[name], (tuple, list)) else (sentinel[name],),
            ):
                assert _bits_equal(tensor, sentinel_tensor), (
                    f"partial write after rejecting {type(payload).__name__}"
                )

    for name, value in destination.items():
        for tensor, sentinel_tensor in zip(
            value if isinstance(value, (tuple, list)) else (value,),
            sentinel[name] if isinstance(sentinel[name], (tuple, list)) else (sentinel[name],),
        ):
            tensor.copy_(sentinel_tensor)
    with pytest.raises(ValueError):
        pages.restore(([1], [1]), good)
    for name, value in destination.items():
        for tensor, sentinel_tensor in zip(
            value if isinstance(value, (tuple, list)) else (value,),
            sentinel[name] if isinstance(sentinel[name], (tuple, list)) else (sentinel[name],),
        ):
            assert _bits_equal(tensor, sentinel_tensor)
