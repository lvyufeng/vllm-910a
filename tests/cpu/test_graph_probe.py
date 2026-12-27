"""Exercise cleanup and changed-input checks without pretending to capture on CPU."""

from types import SimpleNamespace

import pytest
import torch

from tools.probe_graph_910a import _cases, model_ri, verify_replay


@pytest.mark.parametrize("n", [1, 2])
def test_expert_graph_inputs_vary_one_field_at_a_time(n):
    inputs = _cases(n)
    for x, ids, weights in inputs:
        assert x.shape == (n, 2048) and x.dtype == weights.dtype == torch.float16
        assert ids.shape == weights.shape == (n, 8) and ids.dtype == torch.int32
        assert ids.min() >= 0 and ids.max() < 256
    for i, changed in enumerate((1, 2, 0)):
        assert [j for j in range(3) if not torch.equal(inputs[i][j], inputs[i + 1][j])] == [changed]
    assert all(torch.equal(a, b) for a, b in zip(inputs[0], inputs[-1], strict=True))


def test_replay_inputs_change_and_come_back():
    x, y, out = [torch.zeros((1, 2048), dtype=torch.float16) for _ in range(3)]
    seen = []

    def add():
        assert (out == -1024).all()
        torch.add(x, y, out=out)
        seen.append(out.clone())

    verify_replay(x, y, out, add, lambda: None)
    assert len(seen) == 4 and torch.equal(seen[0], seen[-1])
    assert len(torch.unique(torch.stack(seen), dim=0)) == 3
    with pytest.raises(AssertionError):
        verify_replay(x, y, out, lambda: out.copy_(seen[0]), lambda: None)


@pytest.mark.parametrize("failure", [None, "aclmdlRIBuildBegin", "record", "aclmdlRIExecuteAsync"])
def test_ri_releases_owned_resources_in_reverse_order(failure):
    calls = []

    def fake(name, *args):
        calls.append(name)
        if name == failure:
            raise RuntimeError(name)

    execution = SimpleNamespace(npu_stream=42, synchronize=lambda: fake("sync"))

    def run():
        with model_ri(fake, lambda handle: fake("record", handle), execution) as replay:
            replay()

    if failure is None:
        run()
        assert calls[:8] == [
            "aclrtCreateStreamWithConfig",
            "aclmdlRIBuildBegin",
            "aclmdlRIBindStream",
            "record",
            "aclmdlRIEndTask",
            "aclmdlRIBuildEnd",
            "aclmdlRIExecuteAsync",
            "sync",
        ]
    else:
        with pytest.raises(RuntimeError, match=failure):
            run()
    assert calls[-1] == "aclrtDestroyStream"
    if failure == "aclmdlRIBuildBegin":
        assert "aclmdlRIDestroy" not in calls
    else:
        assert calls[-2] == "aclmdlRIDestroy"


@pytest.mark.parametrize("fail", [False, True])
def test_async_ri_keeps_model_alive_until_final_fence(fail):
    calls = []

    def fake(name, *args):
        calls.append(name)

    def run():
        stream = SimpleNamespace(npu_stream=42, synchronize=lambda: fake("sync"))
        with model_ri(fake, lambda handle: fake("record"), stream, sync_each=False) as replay:
            replay()
            replay()
            assert calls[-2:] == ["aclmdlRIExecuteAsync"] * 2
            if fail:
                raise ValueError("consumer")

    if fail:
        with pytest.raises(ValueError, match="consumer"):
            run()
    else:
        run()
    assert calls.count("sync") == 1
    assert calls[-3:] == ["sync", "aclmdlRIDestroy", "aclrtDestroyStream"]
