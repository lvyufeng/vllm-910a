# SPDX-License-Identifier: Apache-2.0
"""Compare dynamic GDN page commits in an isolated NPU process, without vLLM workers."""

import argparse
import json
import os
from functools import partial
from types import SimpleNamespace as NS

import torch

if __package__:
    from .ri_decode_910a import LiveGdn, _bitwise_equal
else:
    from ri_decode_910a import LiveGdn, _bitwise_equal


@torch.inference_mode()
def verify(gdn, tp, device, *, factory=LiveGdn):
    heads, width = 32 // tp, 8192 // tp
    rng = torch.Generator(device="cpu").manual_seed(910)

    def rand(*shape):
        return torch.randn(*shape, device="cpu", generator=rng).mul_(0.1).half().to(device)

    graph = factory(gdn, verify=True)
    try:
        layers = [
            NS(
                conv1d=NS(weight=rand(width, 1, 4), bias=None),
                conv_kernel_size=4,
                tp_size=tp,
                num_k_heads=16,
                A_log=rand(heads).float(),
                dt_bias=rand(heads),
            )
            for _ in range(2)
        ]
        # Alternate disjoint slots, switch layers, resume after rejection/acceptance,
        # then handle a one-row tail without touching the other column.
        for spec in (False, True):
            pages = rand(7, width, 3 + int(spec))
            state = rand(7, heads, 128, 128).float()
            reference, states = pages.clone(), state.clone()
            for i, (s0, s1, offset, n) in enumerate(
                [(5, 2, 0, 2), (3, 6, 0, 2), (5, 2, 1, 2), (3, 6, 0, 1), (5, 2, 0, 2)]
            ):
                layer = layers[i % 2]
                if not spec:
                    n, offset = 1, 0
                selected = (s0, s1)[offset]
                x = rand(n, width + 128)[:, :width]
                b, a = rand(n, heads * 2).chunk(2, -1)

                def run(transition, windows, ssm):
                    def save(j, value):
                        ssm[(s0, s1)[j]].copy_(value)

                    return transition(
                        layer,
                        windows[s0].T,
                        ssm[selected],
                        x,
                        b,
                        a,
                        conv_offset=offset,
                        spec_conv=spec,
                        store=save if spec else None,
                    )

                expected = run(partial(gdn._recurrent, initial=True), reference, states)
                got = run(graph, pages, state)
                for name, actual, ref in (
                    ("output", got, expected),
                    ("window", pages, reference),
                    ("SSM", state, states),
                ):
                    if not _bitwise_equal(actual, ref):
                        raise AssertionError(f"TP{tp} spec={spec} step={i} {name} differs after commit")
        result = graph.stats()
        if result != dict(calls=10, checked=10, sites=2, shapes=[1, 2], rows=14, second_column=1):
            raise RuntimeError(f"Incomplete GDN replay coverage: {result}")
        return result
    finally:
        graph.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("set TASK_QUEUE_ENABLE=0 for explicit RI")
    from check_environment import check

    check(device=True)
    import torch_npu
    from vllm_ascend.attention import gdn_910a

    if torch.npu.device_count() != 1 or torch_npu.npu.get_soc_version() != 102:
        parser.error("select one allocated 910A")
    torch.npu.set_device(0)
    for tp in (4, 8):
        report = verify(gdn_910a, tp, "npu:0")
        print("LIVE_GDN_OK", json.dumps(dict(tp=tp, **report)), flush=True)


if __name__ == "__main__":
    main()
