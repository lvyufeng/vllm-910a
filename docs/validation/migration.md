# 0.35 实验版的迁移验收与回退

> **历史实验 · vLLM 0.35**。本页结论仅适用于当时的构建。新版见 [0.36 验证范围](README.md#设备验证)和[环境准备](../guides/quickstart.md#真机环境)。

**结论：保留现有 0.30 服务，不切流。** 可以在分配到的 910A 上用隔离安装复现短请求。下表按能力分别验收；任一必需能力缺少证据，都不能据其他项目通过推定可以迁移。目标是 Qwen4-35B-A3B 文本模型，版本见[输入锁](https://github.com/lvyufeng/vllm-910a/blob/7e7b494503fd3bdce047cd7b79d3470d388027b3/PROJECT_RELEASE.env)，硬件与软件见[实机环境](../validation/validation.md#组装与部署)。

| 项目 | 当前证据 | 还需满足的条件 |
|---|---|---|
| 独立安装 | 两套 0.35 实验前缀可独立选择，见下文 | 在实际部署环境中固定解释器、依赖和权重快照；不覆盖旧依赖 |
| FP16 与投机 | [短行 PLE 版默认路径](../validation/validation.md#短行-ple-修改后的四组复测)仍有 2/12 对组内输出分叉，全部 12 对首步分数不同，5/16 次偏离 CPU；[临时替换投影的两步对照](../experiments/drift.md#ts-87-短行-ple-复测)不能替代多步验收 | 先消除相同历史下的非预期翻转，重跑重复、交错、整段、分块与投机，再扩充提示集和长序列 |
| 吞吐和延迟 | [新版回环实测](../experiments/service.md#ts-87-新版回环实测)已验证两种返回方式、投机计数及正常关停；输出仍分叉。[离线测速](../validation/validation.md#tp8-eager-32-token-离线测速)不等于 HTTP 吞吐 | 在新旧两个独立实例上固定请求、并发、预热和计数方式，分别比较端到端、首批延迟和解码速度。约定目标和尾延迟门限后再做并发、长稳及容量验收 |
| INT8 | 路由专家、输出头单开及合用都未胜过同轮 eager FP16，且保留了 FP16 参数 | 在一致的历史下对照精度与路由，并实测稳态收益及常驻显存；目前不默认启用 |
| 图执行 | [局部显式回放](../experiments/graph.md)有单独证据；原生捕获不支持 | 对真实调度下的变长、物理页切换、空槽、跨流和拒绝回滚逐项验证；不把独立张量结果算作整模图 |
| PD | [同驻的 TP4→TP4](../validation/validation.md#双端同驻及中止对照)仅用同机私有文件交接 | 仍缺已核验的 910A 原生传输环境；需实际验证各组页、请求隔离、故障重试及并发传输 |
| 容器 | 已有[构建入口](../../docker/ascend910a/build-image.sh) | 仍缺可用的 buildx 与用户指定、按摘要固定的 ARM64 CANN 和 torch-npu 基础镜像；不能把原生安装当容器验收 |

## 两套独立前缀的离线回退演练

两个快照的版本号同为 `0.1.0.dev0`，所以**不能只看版本号**。此次在 CPU 主机分别核对两套运行时清单的 7,947 个文件。两者上游锁相同，运行时文件差别只有 [GDN 模块](../../src/vllm_ascend/attention/gdn_910a.py)。安装目录还含不同时间点的工具和配置。

| 快照 | 运行时清单 SHA-256 | 安装目录文件总数 |
|---|---|---:|
| 甲：此前的归一化候选 | `ec1d5a2b3a053e3704bb886d05e84cd739f83df5d7d1cb672bc66da2ee2eff54` | 7,973 |
| 乙：含四组多步审计的候选 | `a2c59557ff2248b1a26a3980e459a64aede01fadfb5e4677783d3b81697305f4` | 7,978 |

在两个前缀之外的空目录，以新进程依次选择甲、乙、甲。清除显式运行时和补充包覆盖变量，将 `PYTHONPATH` 指向另一份运行时以检查隔离。三次均从所选目录发现 vLLM、插件、探针和逐步检查工具；两套实验配置均通过，返回甲后的元数据和配置预览与最初相同。比较前后 15,951 个文件的内容摘要、权限和修改时间，没有变化。此记录只覆盖上述两个快照，不代表以后增加工具的安装目录也有相同文件数。

下面是操作员可重复执行的**只读预览**。事前应在各快照自己的源码和配方下核验清单及文件，不要用乙的配方判定甲的旧运行时。`previous` 和 `candidate` 应为两套已验证、互不包含的 0.35 安装目录；不能填在线服务目录。不要在演练期间重装、替换链接或重新构建。

```bash
(
  set -eu
  unset VLLM_910A_RUNTIME VLLM_910A_DEPS LATEST_ASCEND_ROOT PYTHONPATH PROFILE_DIR
  previous=$(realpath -e -- "${previous:?trusted previous test prefix}")
  candidate=$(realpath -e -- "${candidate:?trusted candidate test prefix}")
  [[ "$previous/" != "$candidate/"* && "$candidate/" != "$previous/"* ]] || exit 2
  for prefix in "$previous" "$candidate" "$previous"; do
    sha256sum "$prefix/build/runtime/runtime-910a.json"
    "$prefix/run.sh" tools/check_environment.py --metadata-only
    "$prefix/run.sh" -c 'from importlib.util import find_spec; print(find_spec("probe").origin, find_spec("qwen4_steps").origin)'
    "$prefix/launcher.sh" --validate-profiles
    for mode in ar mtp1; do
      "$prefix/launcher.sh" --profile "experimental/8x910a/qwen4-35b-a3b/fp16/$mode.env" \
        --print-config --real --model /not-loaded/preview-only
    done
  done
)
```

**回退范围**：以上验证的是下一次进程启动能选回原有实验目录，没有替换 0.30 或演练在线流量回切。独立试验失败时停止本次试验，检查本次工作进程、监听端口和卡占用，保留日志与摘要，后续使用原有已验证入口。不要跨版本复用缓存页、PD 中转目录、图对象或旧进程中的 Python 模块。任何后续在线切换都需要另行安排容量、请求排空、观测和回切演练，并单独获得授权。
