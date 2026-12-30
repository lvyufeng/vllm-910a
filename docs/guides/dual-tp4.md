# 一台八卡 910A，两组 TP4

先确认目标：[两个独立请求](#两个独立副本)用两份模型，各自生成；[同一请求分段执行](#预填充与解码分离)才需要传输缓存。两种模式都不是单个 TP8，也不是把同一份权重拆成两个流水线阶段。

在测试机上，`npu-smi info -t topo` 显示 0–3、4–7 各自组内为 HCCS，跨组为 PHB 或 SYS。按组运行能把张量并行通信留在组内，但每张卡承载的权重比 TP8 更多。其他机器按实际拓扑选卡；先确认两组均已分配、空闲，并完成[真机准备](quickstart.md#真机环境)。

## 两个独立副本

```mermaid
flowchart LR
    A[请求 A] --> P["TP4 · 0–3<br/>预填充 + 解码"] --> X[输出 A]
    B[请求 B] --> D["TP4 · 4–7<br/>预填充 + 解码"] --> Y[输出 B]
```

使用同一[四卡 AR 配置](../../profiles/experimental/4x910a/qwen4-35b-a3b/fp16/ar.env)，每组单独启动、各自处理一个请求。建议先分别跑通，再并行验证。启动器要求每个进程显式给出四个不同的可见设备编号；卡号不写进配置。两个独立命令之间没有调度器，必须由调用者保证两组不重叠。

```bash
# 每个终端进入各自的安装前缀，先配置相同的 CANN 和 Python 环境。
# 两个前缀按同一候选版本安装，分别保留引擎写入的配置和日志。
model=/models/Qwen4-35B-A3B-vllm36
profile=experimental/4x910a/qwen4-35b-a3b/fp16/ar.env
./launcher.sh --profile "$profile" --model "$model" --real --print-config
```

```bash
# 终端 A
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 ./launcher.sh --profile "${profile:?}" --model "${model:?}" \
  --real --prompt-ids 760 6511 314 9338 369 --max-tokens 8
```

```bash
# 终端 B
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 ./launcher.sh --profile "${profile:?}" --model "${model:?}" \
  --real --prompt-ids 96328 102357 96878 --max-tokens 8
```

这两个进程不共享请求状态，不需要 Mooncake 或 RDMA。检查各自的 `DECODE_OK`、输出长度和退出码。两组并行处理**不同请求**，不会将单请求解码速度自动翻倍。参见[首轮结果和主机内存需求](../validation/README.md#双副本)。

如需核对真八位专家和词表，另见[四卡真八位副本](../experiments/fast036.md#四卡真八位副本)。该离线实验保留 FP16 参数，每卡还需约 7.66 GiB 的量化权重及缩放空间。默认启动器不启用它；两组回环验证使用的是 CPU，不是八卡实测。

## 预填充与解码分离

```mermaid
flowchart LR
    A[完整提示] --> P["预填充 · TP4<br/>卡 0–3"]
    P -->|前 N−1 个词元| K["本机私有目录<br/>4 份混合缓存分片"]
    K -->|核对并恢复| D["解码 · TP4<br/>卡 4–7"]
    A -->|第 N 个原始词元| D
    D --> R[生成结果]
```

这是一次性的文件交接诊断。先结束独立副本，保留默认 INFO 日志，再运行[双端协调器](../../tools/probe_pd_pair_910a.py)。协调器拒绝重叠的卡组、已存在的工作目录和不可见的卡。两个引擎就绪后才放行，直到 D 完成回读和续写，P 才退出。

```bash
model=/models/Qwen4-35B-A3B-vllm36
umask 077
base=$(mktemp -d /dev/shm/qwen4-pair.XXXXXXXX)
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 \
  ./run.sh -m probe_pd_pair_910a --model "${model:?}" --real \
  --p-devices 0,1,2,3 --d-devices 4,5,6,7 --kv-cache-mib 256 \
  --max-num-batched-tokens 8 --prompt-ids 760 6511 314 9338 369 \
  --max-tokens 8 --logprobs 5 --work-dir "${base:?}/request" \
  --ready-timeout 535 --handoff-timeout 320 --run-timeout 550 --stop-timeout 40
```

对这条 5 词元输入，成功判据是 `PD_PAIR_OK cached=4 restored_ranks=0,1,2,3 tp=4`，不是单看两个进程都启动。四份分片包括 QSA 的主缓存与索引、GDN 的卷积和递归状态、PLE 历史。P 的预测不替换原始第 5 个词元。单次检查后仍应复核设备空闲状态；私有目录含可还原的输入与状态，勿公开或复用。

[当前 0.36 验证](../validation/README.md) · [0.35 双端同驻及中止对照](../validation/validation.md#双端同驻及中止对照) · [串行对照与传输边界](../experiments/pd.md)
