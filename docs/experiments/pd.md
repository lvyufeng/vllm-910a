# 单机 PD 交接诊断

> **历史实验 · vLLM 0.35**。本页结论仅适用于当时的构建。新版见 [0.36 交接结果](../validation/README.md#四卡预填充到四卡解码)、[双四卡复现](../guides/dual-tp4.md#预填充与解码分离)和[环境准备](../guides/quickstart.md#真机环境)。

用途是验证两个独立的 vLLM 0.35 引擎能否交接 Qwen4 的混合状态。使用上游 V1 调度器、`SupportsHMA` 和实际注册的缓存视图，外接[同步诊断连接器](../../tools/pd_connector_910a.py)。它不是 Mooncake、RDMA 或常驻服务。只在受信任、已分配的机器上用非敏感测试文本执行。

## 复现

按[真机准备](../guides/quickstart.md#真机环境)设置 CANN、Python 和 `model`；在源码根目录或安装目录中执行。先用 `npu-smi info -t topo` 确认两个卡组。两端必须使用相同且不变的模型目录、组装产物、并行度、精度和缓存布局。以下 Bash 命令顺序执行，P 退出后再启动 D；任何一步失败都应停止，不要复用失败的目录。

```bash
set -e
umask 077
work=$(mktemp -d /dev/shm/qwen4-pd.XXXXXXXX)
mkdir -m 700 "$work/pages"
echo "Private test directory: $work"
args=(--model "${model:?}" --real --tp-size 4 --max-num-batched-tokens 8
      --kv-cache-mib 256 --max-tokens 8 --logprobs 5
      --prompt-ids 760 6511 314 9338 369)
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 ./run.sh tools/probe.py "${args[@]}" \
  --repeat 2 --trace-steps "$work/control"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 ./run.sh tools/probe.py "${args[@]}" \
  --pd-role producer --pd-dir "$work/pages" --trace-steps "$work/p"
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 ./run.sh tools/probe.py "${args[@]}" \
  --pd-role consumer --pd-dir "$work/pages" --trace-steps "$work/d"
./run.sh tools/compare_qwen4_logits.py --shared-prefix \
  "$work/control/run-001.safetensors" "$work/d/run-001.safetensors" --json "$work/compare.json"
```

## 判据

1. **三个命令均传完整提示**。P 只计算前 N−1 个 token，预测 1 个 token 作旁证。D 消费的是原提示的第 N 个 token，不依赖 P 的猜测是否命中。
2. P 在同一次前向结束时发布每个 rank 的独立文件。D 启动前检查完整性及精确前缀，调度器分配本地物理块，worker 在首次前向之前恢复相应页并回读比较。应有四个不同的 `verified restore` rank，不能只看引擎启动成功。
3. 查看 `PD_OK`：P 应为 `cached=0`，D 应为 `cached=4`。缺失、部分命中或静默重算都会导致验证失败。D 的逐步记录中首步应只有 `ids=[369]` 和 `positions=[4]`。比较工具在首个 top-1 分叉处停止比较，保存报告并返回非零状态。

当前只支持一次短文本请求，不启用本地前缀缓存、投机解码、多模态或跨并行度转换。完整提示必须放得进批次。回读会强制同步，且整页传输包括未使用区域，勿用作性能数据。目录含可还原的提示、模型状态和得分，不能公开、混用或作为不可信输入；完成后核对路径并按本地数据保留要求清理。见[真机结果](../validation/validation.md)。

## 两个 TP4 引擎同时驻留

先确认已独占分配同一台机器的八张卡，且本地有足够空间保存四个完整分片。下列命令是串行实验的**独立替代方案**，每次创建新目录，不读取串行实验的缓存。

```bash
set -e
umask 077
base=$(mktemp -d /dev/shm/qwen4-pair.XXXXXXXX)
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 \
  ./run.sh -m probe_pd_pair_910a --model "${model:?}" --real \
  --p-devices 0,1,2,3 --d-devices 4,5,6,7 --kv-cache-mib 256 \
  --max-num-batched-tokens 8 --prompt-ids 760 6511 314 9338 369 \
  --max-tokens 8 --logprobs 5 --work-dir "$base/request" \
  --ready-timeout 550 --handoff-timeout 480 --run-timeout 820 --stop-timeout 60
```

[协调器](../../tools/probe_pd_pair_910a.py)不导入 torch 或 vLLM。`--work-dir` 必须是尚不存在的绝对路径；其下的两个工作目录与 `pages` 均为私有目录。两个子进程分别只看到四张卡。收到两条 `PD_PAIR_READY` 后才放行，D 等待完整、前缀相符的文件再提交请求。P 在 D 退出并通过复核后才接收停止指令。

检查末尾有 `PD_PAIR_OK cached=4 restored_ranks=0,1,2,3 tp=4`，并核对退出码和实际输出。P 的文件头须具有同一个请求号；D 的四条 `verified restore` 也须具有同一个请求号、分量数与字节数。两个独立引擎的请求号不要求彼此相等。保留默认 INFO 日志，否则无法验证回读。该模式不采集逐步 logits，不能替代串行模式的同历史分数对照。

四个超时参数单位均为秒，分别限制两端就绪、分片就绪、放行至完成及退出等待。运行期限包含 D 等待分片的时间，冷启动可能显著变慢。拒绝重用目录；即使失败也不会删除页文件。超时或收到终止信号时只清理本次创建的两个进程组，仍需用 `npu-smi info` 复核。**仅限单次交接**，并非多请求流水线。

## 原生传输依赖核对

`SupportsHMA` 只是允许连接器接入混合缓存管理器，不保证它能传输所有页。在锁定的 vllm-ascend `cf929ec9bcb1` 中，优先考察新版 Mooncake Pull：`distributed/kv_transfer/kv_p2p/mooncake/base_worker.py` 有共享页、循环页和 Mamba 分支。传输引擎在 worker 初始化时才加载 `mooncake.engine` 或 `memfabric_hybrid`。**只导入调度器不能证明可传输。** 上游 NIXL 的默认设备映射不包含 NPU；AscendStore 共享池的双状态约束也不能直接用于只有一份短卷积状态的 PLE。

以下只检查当前隔离解释器的可见模块，不导入传输库、不安装依赖、不打开监听端口。ts-87 实测前三项均指向隔离构建或已校验的补充依赖，后十项全部不可见。因此未做网络或 RDMA 验收，也没有用模拟传输替代。需要先提供与 ARM64、CANN 和 910A 兼容的可信传输环境，再验证两端初始化、各组页注册、实际命中、页内容和续写；不能只更换连接器名。

```bash
./run.sh - <<'PY'
from importlib.util import find_spec
for name in ("vllm", "vllm_ascend", "safetensors", "mooncake", "memfabric_hybrid",
             "memcache_hybrid", "nixl", "lmcache", "mori", "ucm", "yr", "flexkv", "hf3fs_fuse"):
    spec = find_spec(name)
    print(name, spec.origin if spec is not None else "absent")
PY
```
