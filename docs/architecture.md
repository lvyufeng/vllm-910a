# 架构与源码

[首页](../README.md) · [双四卡拓扑](guides/dual-tp4.md) · [验证范围](validation/README.md)

![固定上游输入，分开维护补丁与新增模块；每个引擎通过独立运行时使用 910A。](assets/architecture.svg)

## 构建时：补丁和新增实现分开

1. [构建器](../scripts/build.py)读取[输入锁](../PROJECT_RELEASE.env)，校验官方 ARM64 wheel 与插件源码归档的 SHA-256，再确认源码归档内的提交号。构建不执行上游安装器。
2. [原件清单](../patches/upstream.sha256)逐个约束将被修改的文件。[补丁队列](../patches/series)只修改已有文件；[设备源码](../src/vllm_ascend/)只新增文件，保持插件包内的相对路径。缺件、哈希不符、补丁偏移或新增文件撞名都会中止构建。
3. 在临时目录生成插件元数据和逐文件清单，校验通过后才发布到新目录。[安装器](../scripts/install.py)复制运行时、实验配置和允许的探针，不包含上游归档、构建脚本或本地权重。

## 运行时：谁负责什么

[启动器](../tools/launch.py)把配置解析成参数，不执行配置中的 shell 命令。[运行入口](../run.sh)先对照当前锁和运行时清单里的版本信息，再为子进程选择独立的包目录。它不会每次重新哈希所有文件；验证完整性仍要执行 `./build.sh --verify`。

[离线探针](../tools/probe.py)创建上游 `vllm.LLM`。V1 调度器管理请求、计算位置和混合缓存分配，Ascend 插件提供 NPU worker 和模型注册。本仓针对 SoC 102 接入 FP16 运算与 eager 回退，不另写调度器。vLLM 0.36 已支持 QSA 和索引器的 FP16 数据类型，因此不再修改这两个核心文件；实际的 910A 缓存读写和注意力计算仍通过插件适配。

## 按模块定位

| 关注点 | 代码入口 | 适配边界 |
|---|---|---|
| 设备识别 | [设备配置补丁](../patches/vllm-ascend/0001-device-profile.patch) | 构建目标、运行标志和设备型号须一致 |
| 工作线程 | [入口绑定](../src/vllm_ascend/patch/worker/patch_910a.py) · [批次和页表](../src/vllm_ascend/worker/v2/batch_910a.py) | 保留上游请求状态，替换设备不支持的内核 |
| 文本模型 | [模型与 MTP](../patches/vllm-ascend/0008-qwen4-model-and-mtp.patch) · [HC](../src/vllm_ascend/models/qwen4_exp/hc_910a.py) | 沿用 Qwen4Exp 的层结构和权重布局 |
| 混合状态 | [QSA](../src/vllm_ascend/models/qwen4_exp/qsa_910a.py) · [GDN](../src/vllm_ascend/attention/gdn_910a.py) · [PLE](../src/vllm_ascend/models/qwen4_exp/ple_910a.py) | 维护注意力页和索引、递归状态、卷积历史 |
| 专家与采样 | [MoE](../src/vllm_ascend/ops/fused_moe/moe_910a.py) · [采样](../src/vllm_ascend/worker/v2/sample/eager_910a.py) · [投机验证](../src/vllm_ascend/worker/v2/sample/spec_910a.py) | 默认 FP16；投机配置仅提供 TP8、贪心、k=1 |
| [可选解码加速](experiments/fast036.md) | [工作进程扩展](../tools/fast_worker_910a.py) · [递推图](../tools/ri_decode_910a.py) · [掩码注意力](../tools/ri_qsa_910a.py) · [专家图](../tools/ri_experts_910a.py) · [投影归约图](../tools/ri_projection_910a.py) | 不接管调度和页表；仅显式启用投影图时为其创建独立的张量并行通信域 |
| 双端交接 | [协调器](../tools/probe_pd_pair_910a.py) · [V1 连接器](../tools/pd_connector_910a.py) · [混合页](../src/vllm_ascend/distributed/kv_transfer/pages_910a.py) | 两个 TP4 引擎按逻辑页恢复；不要求物理块号相同 |

[可选本地算子](../native/)和[诊断工具](../tools/)用于隔离瓶颈。短行投影替换、INT8 与显式图回放都不是默认执行路径。验证一个局部算子不能证明整模吞吐、生成结果或跨机传输达标。
