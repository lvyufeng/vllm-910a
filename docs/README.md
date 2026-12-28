# vllm-910a 文档

[返回项目首页](../README.md) · [架构与源码](architecture.md) · [当前版本验证](validation/README.md)

## 先选任务

| 想做什么 | 从这里开始 |
|---|---|
| 在 CPU 主机组装 ARM64 包，或把运行时搬到隔离目录 | [快速开始](guides/quickstart.md) |
| 在 0.36 上对照解码图、融合算子和未加速推理 | [可选加速路径](experiments/fast036.md) |
| 同机两组 TP4 分别生成，或一组预填充、一组解码 | [双四卡部署与拓扑](guides/dual-tp4.md) |
| 核对上游正式版、重放补丁、验证候选和回退 | [维护与升级](guides/maintenance.md) |
| 找到原始补丁或对应的 910A 函数 | [从入口到设备实现](architecture.md#按模块定位) |
| 判断某个版本能否迁移 | [本版验证记录](validation/README.md) · [旧版回退演练](validation/migration.md) |

## 实验与历史数据

以下文档保留 vLLM 0.35 的实验条件、负例和命令。要逐项复现，请使用[对应的源码快照](https://github.com/lvyufeng/vllm-910a/tree/7e7b494503fd3bdce047cd7b79d3470d388027b3)及其输入锁；不要把旧版数字当作 0.36 的结论。

- **正确性**：[默认路径的四组复测](validation/validation.md#短行-ple-修改后的四组复测) · [定位首个分叉](experiments/drift.md) · [短行投影干预](experiments/short-projection.md)
- **推理与通信**：[混合缓存交接](experiments/pd.md) · [回环服务协议](experiments/service.md) · [迁移验收与回退](validation/migration.md)
- **算子**：[INT8 输出头](experiments/int8-head.md) · [W8A8 路由专家](experiments/int8-moe.md) · [局部图回放](experiments/graph.md)
- **复现条件**：[实测环境](validation/validation.md#组装与部署) · [历史补充包列表](validation/ts87-deps35.txt) · [版本记录](../CHANGELOG.md)
