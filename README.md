# vllm-910a

在第一代昇腾 **910A（SoC 102）** 上，用上游 vLLM 的 V1 调度器和混合缓存运行 **Qwen4-35B-A3B** 文本推理实验。仓库只维护设备实现、补丁和验证工具，不复制整套上游源码，不改系统 Python。

[快速开始](docs/guides/quickstart.md) · [双四卡部署](docs/guides/dual-tp4.md) · [架构与源码](docs/architecture.md) · [验证记录](docs/validation/README.md) · [维护与升级](docs/guides/maintenance.md)

> **实验版 0.2.0.dev0** · 2026-12-28 核对：[GitHub 最新正式版](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) 和 [PyPI ARM64 包](https://pypi.org/project/vllm/0.36.0/#files) 均为 **vLLM 0.36.0**。插件独立固定在 [vllm-ascend `fe469861a172`](https://github.com/vllm-project/vllm-ascend/commit/fe469861a17287d85ce68e270bdeaddc35201a2a)。[输入锁](PROJECT_RELEASE.env) 记录完整地址与 SHA-256，不在构建时追踪浮动分支。

## 八张卡怎么用？

**两组四卡已在 vLLM 0.36.0 上跑通。** 两个独立引擎同时驻留，各生成了 8 个词元。另一次实验把同一请求分给两组，解码端恢复了全部 4 份缓存，输出与独立 TP4 的同一英文样本一致。[实测结果与中文样本分叉](docs/validation/README.md#设备验证)

| 目标 | 卡组和执行方式 | 入口 |
|---|---|---|
| 两个请求各自生成 | **2 × TP4**，0–3 和 4–7 各运行一个完整引擎，不交接缓存 | [四卡 AR 配置](profiles/experimental/4x910a/qwen4-35b-a3b/fp16/ar.env) · [双副本示例](docs/guides/dual-tp4.md#两个独立副本) |
| 一个请求分两阶段执行 | **TP4 → TP4**，一组预填充，另一组恢复混合缓存并解码 | [单机交接示例](docs/guides/dual-tp4.md#预填充与解码分离) |
| 单引擎对照或投机解码 | **TP8**，一个请求由八张卡共同执行 | [AR](profiles/experimental/8x910a/qwen4-35b-a3b/fp16/ar.env) · [MTP k=1](profiles/experimental/8x910a/qwen4-35b-a3b/fp16/mtp1.env) |

以上配置均为 FP16、eager、每个引擎单请求，提示与输出合计不超过 128 个词元。两组四卡各需驻留一份模型，单机交接使用私有文件。

**验证 0.36 的解码加速**：使用[局部模型图和融合算子](docs/experiments/fast036.md)在隔离进程中对照同一批输入。默认配置不启用这些开关。已测四卡请求存在重复输出分叉，不能据此切换线上服务。

## 从构建到推理

[![构建器校验上游输入，合入补丁和设备模块；启动器通过 vLLM V1、Ascend 插件、torch-npu 和 CANN 驱动两组四卡。](docs/assets/architecture.svg)](docs/architecture.md)

## 不用 NPU，先验证构建

在 Linux 上准备 Git、Bash、Python 3.12 和 GNU patch。以下命令无需权重，不会加载 NPU、安装驱动或启动服务。首次构建下载约 243 MB，可在 x86_64 上组装 ARM64 产物。

```bash
git clone https://github.com/lvyufeng/vllm-910a.git
cd vllm-910a
./build.sh --check
./launcher.sh --validate-profiles
./build.sh
./build.sh --verify
./run.sh tools/check_environment.py --metadata-only
```

看到 `RUNTIME_OK` 表示版本和插件路径正确。要重新核对上游，运行 `python3 scripts/check_upstream.py`；它只读公开元数据，不下载 wheel、不更新锁。已有旧构建时请用[新目录组装](docs/guides/quickstart.md#离线和并列构建)，不要覆盖运行中的目录。

## 代码在哪里？

| 目录 | 职责 |
|---|---|
| [src/vllm_ascend](src/vllm_ascend/) | 910A 新增模块，包括 QSA、GDN、PLE、HC、MoE、采样与缓存页处理 |
| [patches](patches/) | 分别维护核心和插件修改，[应用顺序](patches/series)与[原件校验](patches/upstream.sha256)分开记录 |
| [scripts](scripts/) · [docker](docker/ascend910a/) | 构建、安装、上游检查、CPU 回归与 ARM64 容器打包 |
| [profiles](profiles/experimental/) · [tools](tools/) | 配置、启动、离线推理和数值诊断；配置中不保存权重路径或卡号 |
| [native](native/) · [tests](tests/) | 可选本地算子与测试；默认不启用 INT8 和整模图 |
| [docs](docs/) | 使用指南、版本验收与专题实验 |

**验证边界：** [0.36 当前记录](docs/validation/README.md)与 [0.35 真机历史](docs/validation/validation.md)分开维护。中文样本第 3 个输出词元与历史 CPU 参考不同。尚未通过数值一致性、长上下文和持续吞吐验收，不建议切换线上服务。

[版本记录](CHANGELOG.md) · [Apache-2.0](LICENSE) · [来源与声明](NOTICE) · 本项目为独立适配，非 vLLM 或华为官方发行版。
