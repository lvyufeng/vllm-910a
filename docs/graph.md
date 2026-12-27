# 910A 图接口诊断

**这不是整模图模式。** 在 ts-87、驱动 26.1.0、CANN 9.3.0.P252、torch-npu 2.14.0 上，用[单卡探针](../tools/probe_graph_910a.py)分别启动三个独立进程。引擎的默认 `enforce_eager=True` 未改变。

按 [README](../README.md) 设置环境，在已分配的 910A 上执行。原生探针在本机返回非零，需单独运行，不要把它的失败当成显式建图的结果。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 ./run.sh tools/probe_graph_910a.py native
```

```bash
ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=0 ./run.sh tools/probe_graph_910a.py ri
make -B -C native/int8_moe -j2
ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=4 \
  ./run.sh tools/probe_graph_910a.py ri-moe --model "${model:?}" \
  --library "$PWD/build/int8_moe/lib910a_moe.so"
```

| 模式 | 实测结果 |
|---|---|
| `native` | `torch.npu.graph` 在 `capture_begin` 报功能不支持，未进入 ACTIVE，随后触发 `NPUGraph.cpp:323` 断言。没有发生回放。不能据提示断定根因是固件版本。 |
| `ri` | 通过 `aclmdlRIBuildBegin`、`aclmdlRIBindStream`、`aclmdlRIEndTask` 和 `aclmdlRIBuildEnd` 显式建图。`aclmdlRIExecuteAsync` 对 `[1,2048]` FP16 加法回放 4 次，逐位符合 CPU 参考。 |
| `ri-moe` | 使用真实第 0 层 TP8 rank 0 分片，固定 1 行和 2 行各建一张图。两张图各回放 5 次，全部与同一新版库的 eager 路由贡献逐位相同。 |

专家实验先用固定种子生成输入，依次改变专家 ID、路由权重、激活，再恢复初始输入。每次先清空临时区并把输出填成哨兵值，以防意外沿用前一轮结果。路由 ID 在主机验证后才写入固定设备缓冲区。[宿主发射器](../native/int8_moe/launch.c)在图销毁前保留四次发射的参数及描述符，不能让它们指向已退出的栈帧。一般 eager 入口仍拒绝图捕获。另在同一进程交替调用新版专家库和输出头，TP8/TP4 两种专家宽度均测了 1、2、16、17 行；通过局部数值对照及输出头单位比例整数检查。[八卡联合量化计时](validation.md#tp8-eager-32-token-离线测速)使用原 eager 库，未使用图。

## 与上游引擎的边界

锁定的 Ascend V2 runner 通过 `worker/v2/utils.py` 调用 `torch.npu.graph`。显式 model-RI 不是该接口的直接替代。当前还不能把整个前向原样记录：

- [GDN](../runtime/ascend910a/overlay/vllm_ascend/attention/gdn_910a.py) 在主机读取随请求变化的状态槽、边界和恢复计数；[QSA](../runtime/ascend910a/overlay/vllm_ascend/models/qwen4_exp/qsa_910a.py) 按当前页表、位置和有效长度切片。把这些索引固化可能读写旧请求的页。
- [PLE](../runtime/ascend910a/overlay/vllm_ascend/models/qwen4_exp/ple_ops_910a.py) 仍有 CPU 上的 n-gram 计算，当前 eager INT8 入口还有主机回读和流同步。上述单卡图不包含这些步骤、共享专家、跨卡归约或调度器。
- 接入时要保留上游缓存所有权。需要验证请求切换、不同物理页及空槽、拒绝恢复和跨流依赖，不能以本次局部回放代替验收。
