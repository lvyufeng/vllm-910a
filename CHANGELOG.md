# 版本记录

## 0.2.0.dev0 — vLLM 0.36.0 实验版

- ts-87（私有 CANN 9.2.0、驱动 25.5.0）通过[合并专家整模生成](docs/experiments/fast036.md#专家与跨层合并图候选)与[固定网格链路的两种组合](docs/experiments/fast036.md#固定网格预填充与联合解码)：链路本身与链路加 `--ri-join-qsa` 的三次请求均正常退出，各图计数满足文档给出的等式。
- ts-87（私有 CANN 9.2.0、驱动 25.5.0）补上三处设备结果：[分页图内的融合递推](docs/experiments/fast036.md#分页图内的融合递推)八卡预检与三次请求通过；[合并专家分片预检](docs/experiments/fast036.md#八卡合成对照与分片预检)在合成与真实第 0 层分片上通过；[联合图重复请求计时](docs/experiments/fast036.md#联合图重复请求计时)的逐次核对与对照组通过，计时入口因跨卡路由表决不一致而停止，仍无计时结果。
- [真八位专家的固定网格预填充](docs/experiments/fast036.md#真八位专家的固定网格预填充)在 ts-87 取得首个八卡结果：单卡预检与原长度基线通过，`--ri-int8-prompt` 因各卡 FP16 路由权重位型不一致被跨卡表决拒绝，固定网格提示录制在这份模型的 TP8 切分下保持关闭。
- [短前缀与输出门合并图](docs/experiments/fast036.md#短前缀与输出门合并图)在 ts-87 八卡 910A 上完成 `--check-fast` 核对：三条命令的三次输出逐词元相同，`ri_join_qsa` 的 `calls=verify_calls=ri_join_attention.qsa_calls`。该轮使用私有 CANN 9.2.0 与驱动 25.5.0，不是锁定环境，也没有性能结论。
- 增加[双层 W8A8 合成对照](docs/experiments/fast036.md#双层图内重算真八位路由专家)。八卡单机可用 `--synthetic --check-pair` 验证两层连续回放、路由缓冲复用、页切换和第二列恢复，不加载模型或启用生成。
- 增加[八卡合并图分片预检](docs/experiments/fast036.md#八卡合成对照与分片预检)，区分合成专家和只读本地权重。以独立通信域验证 W8A8、本地相加、跨卡求和及 HC，不改变模型或服务的默认配置。
- 新增[图内物理页读写](docs/experiments/fast036.md#动态物理页与交错请求)与[八卡真八位生成对照](docs/experiments/fast036.md#八卡真八位生成对照)。分别在 TP8 投机和 TP8 自回归下校验，均只由离线参数显式开启，未改变默认部署。四卡短提示输入投影补零未通过精确对照，不发布该替换。
- 接入[注意力输出投影和跨卡求和](docs/experiments/fast036.md#八卡逐次校验与图内通信)的可选局部图，补充[双四卡同步生成](docs/experiments/fast036.md#两组四卡同步生成)及[真 INT8 分片联测](docs/experiments/fast036.md#真-int8-专家与词表投影联测)。这些实验不能代替整模等价性验收。
- 新增[可选的离线加速扩展](docs/experiments/fast036.md)，支持真实请求中的局部模型图、超连接、递推和路由专家融合。三个新增绑定仅在明确指定本地库时启用；默认启动配置及上游版本不变。
- [输入锁](PROJECT_RELEASE.env)切换到官方 vLLM 0.36.0 ARM64 wheel 和 vllm-ascend `fe469861a172`。移除已由上游支持的 QSA、索引器 FP16 核心改动。11 份补丁覆盖 21 个原件，在初版 11 个设备模块基础上增加 3 个可选绑定。
- 适配单词元采样的输出缓冲区及投机验证的草稿温度接口。启动时拒绝与当前输入锁不匹配的旧运行时。文本配置默认另建 `-vllm36` 目录。
- 新增[四卡 AR 配置](profiles/experimental/4x910a/qwen4-35b-a3b/fp16/ar.env)与[双四卡操作指南](docs/guides/dual-tp4.md)，区分两个独立副本和一次性缓存交接。卡组由调用者显式指定。
- 两组四卡独立推理和单机预填充到解码交接均完成真实权重短请求。英文样本两条路径的 8 个输出 ID 一致，独立副本的中文样本第 3 步偏离历史 CPU 参考。
- 设备实现、补丁与构建辅助程序分别移入 `src/`、`patches/` 和 `scripts/`。根目录入口不变；CPU 发布检查改用 `./scripts/check-release.sh`，新增[上游核验](scripts/check_upstream.py)。
- [架构图](docs/assets/architecture.svg)和[文档索引](docs/README.md)加入首页。[0.36 的结果](docs/validation/README.md)单独记录，不沿用旧版的性能与数值结论。

## 0.1.0.dev0 — vLLM 0.35.0 历史版本

- 用锁定的官方 vLLM 0.35.0 ARM64 wheel 和 vllm-ascend `cf929ec9bcb1` 组装私有运行时，新增模块和已有源码的补丁分开维护。
- 提供原生安装、基于用户自备 CANN 镜像的容器打包入口、实验配置预览和离线发布检查；没有公开发行或上传镜像。
- 迁入 910A 设备识别、FP16 回退、混合缓存及 k=1 贪心投机适配，保留上游模型与调度器。离线探针可记录真实 logits、路由专家和投机统计。
- 增加 AR / k=1 逐步对拍和共同前缀比较；新增可选的[单机 V1 前缀交接诊断](docs/experiments/pd.md)，校验调度命中数、设备页回读和真实起始位置。默认配置不启用传输。
- 新增双端同驻的 TP4→TP4 单请求探针：两端就绪后才放行，校验四个分片的请求身份与回读记录，拒绝旧目录并限制中止清理范围。
- 提供独立编译的[实验性 INT8 输出头](docs/experiments/int8-head.md)和单卡对照工具。只有显式指定本地共享库时才启用，保留上游词表汇聚、裁剪和原始 FP16 参数。
- 增加同一隐藏状态上的输出头配对诊断、[路由专家 W8A8](docs/experiments/int8-moe.md)及逐层局部对照。上游路由和归约不变，两种量化均不随默认配置启用。
- 新增[图接口诊断](docs/experiments/graph.md)和 32 token 离线对照；`--verify-ri-moe` 在 TP8 真实请求中逐次核对第 0 层路由专家显式图，不改变引擎默认的 eager 模式。
- 增加单卡 GDN 递归状态图诊断，以同形掩码选择两条独立状态，验证交错更新、未选槽和空步输出；未接管引擎物理页。
- `--verify-ri-gdn` 现可在八卡真实请求结束后对照首层状态副本，按目标采样历史检查卷积窗口、两列递归写回和 k=1 拒绝恢复。未改变模型生成路径。
- 增加[各卡预填充差异诊断](docs/experiments/drift.md)，对 2048 维 HC 归一化采用分组求和。首层 HC 在已测样本中可重复，后续 FP16 投影和最终分数仍有变化。
- 新增仅限 TP8 预填充诊断的 `--pad-qkvz`、单卡 GDN 分段对照和 PLE 有效卷积历史检查。补齐改变局部矩阵乘形状，未作为加速开关，也未改变默认配置。
- 调整 GDN 头内和 PLE 卷积前归一化。将 128 维平方和每批限制在 8 个头行后，已测补齐对照的首层 GDN 可重复、PLE 各阶段跨卡一致，后续 MLP 和整模分数仍有波动。四种 eager 量化组合的[实测结果](docs/validation/validation.md#tp8-eager-32-token-离线测速)均已记录。
- 细分 FP16 预填充观察点，单独追踪共享专家、本地合并、末端可选归约与两条 HC 投影。已测重复请求最早变化在共享专家投影，跨卡差异另见 HC 降维投影。
- `--check-projections` 在生成结束后复用各卡真实输入和权重。原行数、补零至 64 行及 128 行均有分片出现波动，未改变默认路径。
- 增加[本机隔离服务对拍客户端](docs/experiments/service.md)，核对返回的 ID 和用量，区分流式解码与端到端速度。客户端本身不会启动推理服务。
- 增加[四组多步审计](docs/validation/validation.md#四组多步重复性检查)，检查采集配置与文件摘要，分别报告组内重复、跨模式、跨预算及对 CPU 的共同历史分数。
- [固定内积求和对照](docs/experiments/drift.md#固定内积求和顺序)在 48 个冻结条件上重复得到相同结果。另提供限于前三层的临时预填充开关，默认关闭；未用单个预测验收多步生成。
- 单独提供短时回环验证器，给官方 API 传入预绑定的本机套接字，并核对服务身份、零缓存及可选 k=1 指标。安装、配置预览和离线探针均不启动该服务。
- 新增[独立卷积页池探针](docs/experiments/graph.md#独立页池的卷积与跨流顺序)，单独核对设备选页、历史重置和跨流读写依赖。其他显式图保持同步行为，未接管调度器的实际缓存。
- [两行 GDN 联合图](docs/experiments/graph.md#两行验证阶段的联合回放)在单张 910A 上通过 13 步逐字节对照；[整模 8 步复测](docs/experiments/drift.md#关闭干预后的多步复测)仍有输出翻转，不启用整模图、不切流。
- [新版回环实测](docs/experiments/service.md#ts-87-新版回环实测)通过协议和限时排空检查，未通过输出重复性检查。没有访问原服务或测量跨版本速度比。
- [短行投影实验](docs/experiments/short-projection.md)在 64 个固定输入条件下均可重复，但注意力与共享专家的局部耗时增加。另提供全层 HC 权重范围审计；逐行缩放不能直接覆盖所有行。默认推理路径不变。
- [用对齐列补算第 69 行](docs/experiments/short-projection.md#用对齐列补算第-69-行)，在冻结的第 3 层 MLP 输入上逐位命中现场结果。另提供 `--cube-prefill` 临时替换前四层 16 处投影，整段和分块的首词元相同，但仍有分数差异和专家集合变化。
- [短上下文 TP8 的 QSA](docs/experiments/drift.md#短上下文-qsa-归约的实机复测)对目标层 256 维 Q/K 归一化与密集打分固定加法顺序，保留原 V 加权求和。另提供[扩大全层预填充投影对照](docs/experiments/short-projection.md#扩大预填充投影对照的范围)的诊断选项，不默认替换投影。
- [全层与 BA 对照](docs/experiments/short-projection.md#ts-87-全层与-ba-实测)在两个预算下的六次首步词表分数一致，但四层路由仍有差异。[默认路径四组复测](docs/validation/validation.md#短上下文-qsa-修改后的四组复测)仍有 6/12 对英文重复在第六步分叉。
- [八步投影对照](docs/experiments/short-projection.md#ts-87-八步投影对照)独立使用 `--cube-steps` 和专用审计。12 次英文的输出 ID 与 CPU 一致，6 对重复在第二步出现分数差异，4 次中文在第三步偏离 CPU。未启用默认替换。
- 新增[首个解码位置的逐层对照](docs/experiments/drift.md#首个解码位置的逐层对照)和生成后的 `--check-ple` 冻结复算。短行 FP16 PLE 门控采用分组均方与固定点积顺序。[新模块的四次受控请求](docs/experiments/drift.md#ts-87-短行-ple-复测)两步词表分数均一致，五处路由中间结果仍有变化。
- [短行 PLE 版默认路径四组复测](docs/validation/validation.md#短行-ple-修改后的四组复测)仍未通过：12 对组内英文重复都从首步起有分数差异，2 对发生词元翻转，4 次中文和 1 次英文偏离 CPU。
- [短行 PLE 版的整段 AR 八步对照](docs/experiments/short-projection.md#短行-ple-版的整段-ar-八步对照)中，临时替换投影后三次英文的完整词表分数一致，中文在第 3 步偏离 CPU。未将该对照用于默认配置。
- 适用范围及未解决问题见[验证记录](docs/validation/validation.md)。
