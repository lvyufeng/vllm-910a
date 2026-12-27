# 单机 PD 交接诊断

用途是验证两个独立的 vLLM 0.35 引擎能否交接 Qwen4 的混合状态。使用上游 V1 调度器、`SupportsHMA` 和实际注册的缓存视图，外接[同步诊断连接器](../tools/pd_connector_910a.py)。它不是 Mooncake、RDMA 或常驻服务。只在受信任、已分配的机器上用非敏感测试文本执行。

## 复现

按[真机准备](../README.md)设置 CANN、Python 和 `model`；在源码根目录或安装目录中执行。先用 `npu-smi info -t topo` 确认两个卡组。两端必须使用相同且不变的模型目录、组装产物、并行度、精度和缓存布局。以下 Bash 命令顺序执行，P 退出后再启动 D；任何一步失败都应停止，不要复用失败的目录。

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

当前只支持一次短文本请求，不启用本地前缀缓存、投机解码、多模态或跨并行度转换。完整提示必须放得进批次。回读会强制同步，且整页传输包括未使用区域，勿用作性能数据。目录含可还原的提示、模型状态和得分，不能公开、混用或作为不可信输入；完成后核对路径并按本地数据保留要求清理。见[真机结果](validation.md)。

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
