# vllm-910a

**0.1.0.dev0 · 实验版。** 在第一代昇腾 910A（SoC 102）上运行 vLLM 0.35.0 和 vllm-ascend 的独立适配发行仓库。当前入口是 **Qwen4-35B-A3B 文本模型离线探针**，不是替换现有服务的安装包。不会自动安装驱动、切换系统 Python 或启动网络服务。

这里维护可直接编辑的 [910A 模块](runtime/ascend910a/overlay/vllm_ascend/)、[有序小补丁](runtime/ascend910a/series) 和实验配置。构建时再从校验过的官方输入组装两棵 Python 包目录，保留上游模型、调度器和混合缓存。原 `910a-qwen` 的 0.30 实现和 CPU 数值参考留在下游，**构建和启动不依赖相邻仓库**。

## 验证边界

| 入口 | 范围 | 状态 |
|---|---|---|
| [AR](profiles/experimental/8x910a/qwen4-35b-a3b/fp16/ar.env) | TP8、FP16、eager、单请求、总长 ≤128、无前缀缓存 | 真实权重短请求可运行；重复分数、专家选择有差异 |
| [MTP](profiles/experimental/8x910a/qwen4-35b-a3b/fp16/mtp1.env) | 同上，目标与草稿贪心、标准拒绝、k=1 | [短行 PLE 版四组复测](docs/validation.md#短行-ple-修改后的四组复测)的恢复计数吻合，但 8 对同预算 AR 与 k=1 中有 1 对输出分叉 |
| [PD 交接诊断](docs/pd.md) | TP4→TP4，单机串行或双端同驻，V1 混合缓存、私有文件 | 短样本逐字节回读及 8 个输出 ID 对齐，旧目录拒绝及超时退出已测；不是网络传输或常驻服务 |
| [INT8 输出头](docs/int8-head.md) | 可选本地编译，TP8 eager AR，保留 FP16 参数 | 同输入有翻转；[单开或与专家联合均未加速](docs/validation.md#tp8-eager-32-token-离线测速) |
| [路由专家 W8A8](docs/int8-moe.md) | 可选本地编译，TP8 eager AR，保留 FP16 参数及共享专家 | 40 层同路由对照通过；[32 token 暖机吞吐低于 FP16](docs/validation.md#tp8-eager-32-token-离线测速) |
| [图接口诊断](docs/graph.md) | TP8 第 0 层路由专家、GDN 递推副本及单卡卷积页池 | 专家 192 次、独立页池三流卷积 13 步对照通过；首层状态副本核对了槽复用和 k=1 恢复。未启用整模图 |
| 长上下文 | 尚无新版整模验收 | 旧栈性能不可套用 |

详见[真机记录](docs/validation.md)、[迁移验收与回退](docs/migration.md)及[版本记录](CHANGELOG.md)。[新版回环实测](docs/service.md#ts-87-新版回环实测)中，AR 与 k=1 流式解码中位速率分别为 2.274 和 3.590 词元/秒，但重复生成均出现分叉。尚无同协议的两版服务实测。

## 不用 NPU：检查和构建

从仓库根目录执行。需要 Linux、Bash、Python 3.12、GNU patch。可在 x86_64 上组装 ARM64 产物及检查元数据，不要在 x86_64 上导入其中的原生库。`PYTHON` 可指定 Python 解释器的绝对路径。

```bash
./build.sh --check                    # 校验版本、补丁清单，不下载
./launcher.sh --validate-profiles
./build.sh                            # 首次下载约 240 MB；输出到 build/runtime
./build.sh --verify                   # 重新检查文件哈希、配方和插件元数据
./run.sh tools/check_environment.py --metadata-only
./launcher.sh --print-config --real --model /models/Qwen4-35B-A3B-vllm35 \
  --profile experimental/8x910a/qwen4-35b-a3b/fp16/ar.env
```

离线场景可先 `./build.sh --fetch-only --cache /path/to/cache`，把缓存带到目标机器，再执行 `./build.sh --offline --cache /path/to/cache`。输入锁见 [PROJECT_RELEASE.env](PROJECT_RELEASE.env)，不以浮动的 `main` 构建。**不会覆盖已有输出**：再次构建可用 `./build.sh --output build/candidate`，再用 `./build.sh --verify --output build/candidate` 与 `VLLM_910A_RUNTIME="$PWD/build/candidate" ./run.sh tools/check_environment.py --metadata-only` 验证。

需要独立安装时，从已验证产物复制到一个新的、可写的空闲路径（目录本身不能已存在）：

```bash
./install.sh --prefix "$HOME/opt/vllm-910a/0.1.0.dev0"
# 如使用候选目录，在上面加 --runtime build/candidate。
```

安装目录可单独搬运，包含运行时、配置、启动和检测工具，不含权重、第三方依赖环境、补丁源码或本地配置。更新与回退采用并列版本目录，不在运行中的目录叠打补丁。参见[维护指南](docs/maintenance.md)。

## 真机：只在已分配的 910A 上运行

运行主机需 Linux aarch64、glibc ≥2.28、已匹配的驱动、CANN 9.3.0.P252、Python 3.12、torch 2.14.0+cpu、torch-npu 2.14.0 及文本推理所需的第三方包。[实测补充包列表](docs/ts87-deps35.txt)是一次环境记录，不是完整依赖锁。**不要用默认的 vLLM CUDA 依赖解析覆盖现有 torch。** 不要将其他版本的 vLLM、Triton 或临时 stub 混入环境。

```bash
# 在源码根或安装目录运行，按实际路径调整。
source /usr/local/Ascend/cann-9.3.0.P252/set_env.sh
export PYTHON=/path/to/ascend-venv/bin/python
# 仅当第三方补充依赖不在上述解释器内时指定：
# export VLLM_910A_DEPS=/path/to/verified-third-party-packages
./run.sh tools/check_environment.py --device

# 只对可信本地模型执行。新目录保留 mRoPE 和 MTP；跳过已有正确文本目录的生成。
"$PYTHON" tools/prepare_qwen4_text_config.py --src /models/Qwen4-35B-A3B
model=/models/Qwen4-35B-A3B-vllm35
profiles=experimental/8x910a/qwen4-35b-a3b/fp16
./launcher.sh --profile "$profiles/ar.env" --model "$model" --dummy --max-tokens 2
./launcher.sh --profile "$profiles/ar.env" --model "$model" --real \
  --prompt-ids 96328 102357 96878 --max-tokens 3 --repeat 2
./launcher.sh --profile "$profiles/mtp1.env" --model "$model" --real \
  --prompt-ids 760 6511 314 9338 369 --repeat 3 --interleave-ids 96328 102357 96878
```

启动器必须显式选择 `--real` 或 `--dummy`。两种模式均会使用本地模型配置和 tokenizer，启用了 `trust_remote_code`。`--init-only` 只构造引擎。`--trace` 只用于非投机、整段、真权重请求，指定新的 `.safetensors` 文件，记录首个请求的 rank 0 路由和 logits；同步开销会影响执行，不能据此测速。

排查重复请求和投机分叉时可改用 `--trace-steps 新目录`。两种配置均支持，每个请求保存一份目标模型得分和逐步核验记录。下例只比较两侧消费相同历史的预测，包含首次分叉那一步，不比较后续不同条件的得分：

```bash
for mode in ar mtp1; do
  ./launcher.sh --profile "$profiles/$mode.env" --model "$model" --real \
    --prompt-ids 760 6511 314 9338 369 --repeat 3 --interleave-ids 96328 102357 96878 \
    --trace-steps "results/$mode"
done
"$PYTHON" tools/compare_qwen4_logits.py --shared-prefix \
  results/ar/run-001.safetensors results/mtp1/run-001.safetensors --json results/compare.json
```

比较发现 top-1 不同会在写出报告后以非零状态退出。逐步记录只校验输入、采样决策、历史长度和递归状态的恢复计数。要逐字节核对第 0 层的有效卷积窗口和递归状态，使用[首层 GDN 副本回放探针](docs/graph.md#真实请求的首层-gdn-缓存副本对照)。两者都不能证明所有缓存内容一致。

要排查第一个预测前的分数波动，使用[逐层预填充对照](docs/drift.md)。这是 `tools/probe.py` 的独立选项 `--trace-prefill`，与上述两种记录模式互斥。`--check-short-cube` 只在生成后做[冻结输入对照](docs/short-projection.md)，不会回填。`--cube-prefill` 会[临时替换前四层的投影](docs/short-projection.md#临时改变前四层的预填充)，可再加 `--check-qsa` 观察[第 3 层注意力](docs/drift.md#第-3-层注意力的首处差异)，也可扩至[目标模型全层](docs/short-projection.md#ts-87-全层与-ba-实测)。

在全层投影对照中加 `--cube-ba --first-decode` 可[核对第一个解码位置](docs/drift.md#首个解码位置的逐层对照)的真实输入、GDN 与 PLE 交接和专家权重转换。`--check-ple` 仅在这组请求结束后复算门控。

`--cube-steps` 只与 `--trace-steps` 配合，单独做[全层投影八步对照](docs/short-projection.md#将全层对照延伸到八步生成)。验收默认路径时不要使用这些诊断开关，另跑[四组多步重复性检查](docs/validation.md#四组多步重复性检查)。

## 开发与容器

在独立的 CPU 测试环境中安装 `torch`、`numpy`、`pytest`、`safetensors`，运行 `./tools/check-release.sh`；完成组装后运行 `./tools/check-release.sh --assembled`。并列构建可用 `./tools/check-release.sh --assembled build/candidate`，校验、导入和 CPU 回归指向同一个候选目录。该检查不会调用 NPU。性能、数值、回滚、PD 是独立的设备验收项。

容器构建复用已验证的原生安装包。自行提供包含匹配的 CANN、Python、torch-npu、第三方包及 Bash 的 **linux/arm64** 基础镜像，镜像必须用 `@sha256:…` 固定。运行 `BASE_IMAGE='registry/name@sha256:实际摘要' ./docker/ascend910a/build-image.sh`。容器不自带宿主机驱动；运行环境需已设置 CANN 变量、映射所需设备并挂载可信模型。该路径尚未实机验收，不会推送镜像。

本项目为独立适配，非官方发布。见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
