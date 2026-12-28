# 快速开始

[项目首页](../../README.md) · [双四卡部署](dual-tp4.md) · [维护与升级](maintenance.md) · [版本验证](../validation/README.md)

## 首次构建

在新的源码目录中运行，需要 Linux、Bash、Python 3.12 及 GNU patch。设置 `PYTHON` 可以选择解释器；下例不要求 torch、模型或 NPU。x86_64 主机只能检查、组装和测试 Python 代码，不能加载 ARM64 原生扩展。

```bash
./build.sh --check
./launcher.sh --validate-profiles
./build.sh
./build.sh --verify
./run.sh tools/check_environment.py --metadata-only
```

- `--check` 只检查配方。首次构建会下载 vLLM ARM64 wheel 和 vllm-ascend 源码包，缓存在 `.cache/upstream/`，再组装到 `build/runtime/`。
- `--verify` 按[输入锁](../../PROJECT_RELEASE.env)和补丁配方核对完整文件清单。`RUNTIME_OK` 表示包和插件发现正常，不表示设备已通过验证。
- 更新源码后如果 `run.sh` 报 `Runtime release mismatch`，请按下节新建候选目录。不要用新探针启动旧版本目录。

## 离线和并列构建

在联网机器准备缓存，将其原样复制到目标机器。在目标机的同一源码版本中，从第二行开始执行。已有 `build/runtime/` 时也可以用该方法保留旧产物。

```bash
./build.sh --fetch-only --cache /path/to/cache
./build.sh --offline --cache /path/to/cache --output build/candidate
./build.sh --verify --output build/candidate
export VLLM_910A_RUNTIME="$PWD/build/candidate"
./run.sh tools/check_environment.py --metadata-only
```

需要搬运时，从验证过的目录安装到**不存在的新路径**。默认构建用 `--runtime build/runtime`。安装目录自带入口和运行时，不包含驱动、CANN、第三方 Python 环境、模型权重、构建源码或 `profiles/local/`。

```bash
prefix="$HOME/opt/vllm-910a/0.2.0.dev0"
./install.sh --runtime build/candidate --prefix "$prefix"
unset VLLM_910A_RUNTIME
"$prefix/run.sh" tools/check_environment.py --metadata-only
```

## 真机环境

只在已分配的 Linux aarch64 910A 主机执行。当前设备检查要求 Python 3.12、torch 2.14.0+cpu、torch-npu 2.14.0；候选环境使用 CANN 9.3.0.P252、匹配的驱动和 glibc ≥ 2.28。实测范围见[当前验证](../validation/README.md)。

vLLM wheel 的 CUDA 依赖和 Ascend 插件上游的开发依赖都不是本机安装命令。请使用独立环境，不要用默认 `pip install vllm` 覆盖设备 torch。旧版的[补充包列表](../validation/ts87-deps35.txt)只是历史记录，不是 0.36 依赖锁。

```bash
# 在源码根目录或已安装前缀下执行，替换为实际路径。
source /usr/local/Ascend/cann-9.3.0.P252/set_env.sh
export PYTHON=/path/to/ascend-venv/bin/python
# 可选：仅指向已核验的第三方包，不能混入其他版本的 vLLM 或插件。
# export VLLM_910A_DEPS=/path/to/verified-deps
npu-smi info -t topo
./run.sh tools/check_environment.py --device
```

应依次看到 `RUNTIME_OK`、`IMPORT_OK` 和 `DEVICE_OK soc=102`。如有导入或设备错误，请先停止，不要直接启动模型。

## 准备文本模型

`--real` 与 `--dummy` 都使用本地模型的配置和分词器，并启用 `trust_remote_code`，**只使用受信任的模型目录**。工具在单独目录写入文本配置，保留 mRoPE 和 MTP 字段，链接权重及分词器，不复制权重。已有正确的文本目录时可跳过生成。

```bash
model=/models/Qwen4-35B-A3B-vllm36
"$PYTHON" tools/prepare_qwen4_text_config.py --src /models/Qwen4-35B-A3B --dst "$model"
```

默认后缀为 `-vllm36`，不要覆盖旧版模型目录。双四卡同驻时，两端使用同一份本地快照，但各自持有一份模型参数。先看[卡组选择](dual-tp4.md)。

## 单个引擎

`--print-config` 只打印参数，不读模型、不分配设备。执行时必须显式选择 `--dummy` 或 `--real`。`--init-only` 只构造引擎。

```bash
profile=experimental/4x910a/qwen4-35b-a3b/fp16/ar.env
./launcher.sh --profile "$profile" --model "${model:?}" --real --print-config
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 ./launcher.sh --profile "$profile" --model "$model" --dummy --max-tokens 2
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 ./launcher.sh --profile "$profile" --model "$model" --real \
  --prompt-ids 96328 102357 96878 --max-tokens 3 --repeat 2
```

如需对照自回归和 MTP，在所有八张卡都空闲、已分配给本实验时，**逐个**运行以下两个 TP8 引擎。不要与双四卡任务同时占用这八张卡。

```bash
profiles=experimental/8x910a/qwen4-35b-a3b/fp16
for mode in ar mtp1; do
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./launcher.sh --profile "$profiles/$mode.env" \
    --model "${model:?}" --real --prompt-ids 760 6511 314 9338 369 --repeat 3 \
    --interleave-ids 96328 102357 96878 --trace-steps "results/$mode" || break
done
```

只对新目录采样。确认两次都成功后，比较共同历史对应的目标分数，包含首次分叉那一步。若 top-1 不同，工具在写出报告后以非零状态退出。

```bash
"$PYTHON" tools/compare_qwen4_logits.py --shared-prefix \
  results/ar/run-001.safetensors results/mtp1/run-001.safetensors --json results/compare.json
```

逐步记录会引入同步开销，不用于测速。`--trace` 仅适用于非投机、整段、真实权重请求；`--trace-prefill` 和 `--cube-steps` 等是[独立诊断](../README.md#实验与历史数据)，不应混入默认验收。不要上传原始词表、缓存页或日志。

## 容器打包

[构建入口](../../docker/ascend910a/build-image.sh)使用 `build/runtime/`，需要自行提供包含 CANN、Python、torch-npu、第三方依赖和 Bash 的可信 `linux/arm64` 基础镜像。`BASE_IMAGE` 必须以 `@sha256:实际摘要` 固定。宿主机提供驱动、设备映射和模型挂载；此命令不推送镜像。

```bash
BASE_IMAGE="${BASE_IMAGE:?set a trusted pinned ARM64 base image}" ./docker/ascend910a/build-image.sh
```
