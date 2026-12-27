# 910A 图接口诊断

**这不是整模图模式。** 在 ts-87、驱动 26.1.0、CANN 9.3.0.P252、torch-npu 2.14.0 上，用[单卡探针](../tools/probe_graph_910a.py)分别启动三个独立进程。引擎的默认 `enforce_eager=True` 未改变。

按 [README](../README.md) 设置环境，在已分配的 910A 上执行。原生探针在本机返回非零，需单独运行，不要把它的失败当成显式建图的结果。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 ./run.sh tools/probe_graph_910a.py native
```

```bash
ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=0 ./run.sh tools/probe_graph_910a.py ri
make -B -C native/int8_moe -j2
ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=4 \
  ./run.sh tools/probe_graph_910a.py ri-moe --model "${model:?}" \
  --library "$PWD/build/int8_moe/lib910a_moe.so"
```

| 模式 | 实测结果 |
|---|---|
| `native` | `torch.npu.graph` 在 `capture_begin` 报功能不支持，未进入 ACTIVE，随后触发 `NPUGraph.cpp:323` 断言。没有发生回放。不能据提示断定根因是固件版本。 |
| `ri` | 通过 `aclmdlRIBuildBegin`、`aclmdlRIBindStream`、`aclmdlRIEndTask` 和 `aclmdlRIBuildEnd` 显式建图。`aclmdlRIExecuteAsync` 对 `[1,2048]` FP16 加法回放 4 次，逐位符合 CPU 参考。 |
| `ri-moe` | 使用真实第 0 层 TP8 rank 0 分片，固定 1 行和 2 行各建一张图。两张图各回放 5 次，全部与同一新版库的 eager 路由贡献逐位相同。 |

专家实验先用固定种子生成输入，依次改变专家 ID、路由权重、激活，再恢复初始输入。每次先清空临时区并把输出填成哨兵值，以防意外沿用前一轮结果。路由 ID 在主机验证后才写入固定设备缓冲区。[宿主发射器](../native/int8_moe/launch.c)在图销毁前保留四次发射的参数及描述符，不能让它们指向已退出的栈帧。一般 eager 入口仍拒绝图捕获。另在同一进程交替调用新版专家库和输出头，TP8/TP4 两种专家宽度均测了 1、2、16、17 行；通过局部数值对照及输出头单位比例整数检查。[八卡联合量化计时](validation.md#tp8-eager-32-token-离线测速)使用原 eager 库，未使用图。

## 八卡真实请求：只对照第 0 层路由专家

`--verify-ri-moe` 是正确性检查，不是加速开关。按上面步骤编译支持 `moe_record` 的专家库，在源码根目录执行：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 \
  ./run.sh tools/probe.py --model "${model:?}" --real --tp-size 8 \
  --prompt-ids 760 6511 314 9338 369 --interleave-ids 96328 102357 96878 \
  --max-num-batched-tokens 8 --kv-cache-mib 256 --repeat 2 --max-tokens 8 \
  --int8-moe "$PWD/build/int8_moe/lib910a_moe.so" --verify-ri-moe
```

- 每个 rank 的 40 层路由专家使用同一版 INT8 库。仅第 0 层在上游选完专家之后、通信之前，运行一次 eager INT8，再用相同激活、路由 ID 和权重回放一次。原生 TP 归约、共享专家、缓存和调度器均在图外。此处的回放不依赖 `torch.npu.graph`。
- [回放对象](../tools/probe_graph_910a.py)按实际行数分别建图，支持 1–16 行，不补假行。保留命令描述符和静态张量，录制前初始化索引，回放前刷新输入、清空临时区并覆盖输出。逐字节对比通过后返回输出副本，避免下一次回放覆盖已有结果。该模式强制同步，**不能用耗时评价加速**。
- [工作进程扩展](../tools/qwen4_steps.py)收到释放 RPC 时先恢复第 0 层原有的 INT8 调用，再关闭显式图；进程正常关闭时也有兜底。检查 `RI_MOE_RELEASED` 的 8 份回执、`RI_MOE_OK` 和全部进程正常退出。不能只看 `INT8_MOE_READY`。此模式禁止 INT8 输出头、跟踪、配对、MTP 和 PD。

ts-87 上先以真实首层 rank 0 权重和模拟输入，在同一个对象中交替执行 5、1、3、2 行，循环 5 遍。4 张图共 20 次回放、55 行，均与相同输入的 eager INT8 逐位一致；同形状路由 ID 变化 8 次，关闭后图计数为 0。

随后在 `cbb9dd4` 的归一化候选、未启用 QKVZ 补齐的 TP8 引擎上执行上面的英文 C、中文 A、英文 C。下表是每个 rank 的累计计数，8 卡完全相同。路由变化指本次 ID 矩阵与上一次**相同行数**的 ID 矩阵不同，不区分集合变更和顺序变化。

| 请求 | 处理行数 | 回放次数 | 存活图数 | 路由变化 | 1 / 3 / 5 行图回放次数 |
|---|---:|---:|---:|---:|---:|
| C | 12 | 8 | 2 | 6 | 7 / 0 / 1 |
| A | 22 | 16 | 3 | 13 | 14 / 1 / 1 |
| C | 34 | 24 | 3 | 20 | 21 / 1 / 2 |

合计 192 次分卡回放、272 行本地专家贡献，全部与相同输入的 eager INT8 逐位一致，8 个 rank 均回执恢复和关闭成功。两次 C 的第 6 个 token 仍分别为 `17163` 和 `9338`，A 的第 3 个 token 为 `98817`。这不是独立整模 eager 续写对照，不能说明整模可重复，更不能从中推断缓存槽切换或拒绝回滚正确。

## 单卡 GDN 状态图：交错槽与空步

使用[单步状态图探针](../tools/probe_gdn_graph_910a.py)在选定的一张 910A 上执行：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 \
  ./run.sh tools/probe_gdn_graph_910a.py --model "${model:?}" --rank 4
```

`--rank` 选择真实首层 TP8 权重分片，不是物理卡号。使用首层的 5 行 Q、K、V、衰减和更新系数循环取样，初始递归状态为固定种子的测试数据。对照路径在录制前按每步的实际槽号调用运行时的 `_ssm_run`，保存逐步参考值。单张显式图只包含一步 FP32 递推和掩码选槽。两个活动槽及空槽的位置固定，每步只更新输入和掩码内容，输出位置事先写入哨兵值。

首次预热时旧版 `Select` 拒绝广播条件（`E80029`）。把条件预先填成与输入相同的形状后，在 ts-87 上用 `2d72caa` 运行时执行 `1、空、2、1、2、空、2、1、空` 共 9 次回放。6 个有效步的输出和选中状态相对于 eager 的最大绝对差均为 0；每步未选槽逐字节不变，3 个空步的输出逐字节全零。`0` 是保留槽，空步没有选择任何活动槽。

这是**独立状态张量**的诊断，两个活动槽分别代表两个逻辑请求，并非调度器实际分配的物理页。没有捕获卷积、上游页表、TP 通信、拒绝回滚或调度。掩码传输与逐步回读也不适合测速。

## 真实请求的首层 GDN 缓存副本对照

`--verify-ri-gdn` 与 `--trace-steps` 配合，在每个 TP8 worker 的目标模型第 0 层[临时采集有效窗口](../tools/qwen4_gdn_replay.py)，用 rank 0 已核验的采样记录确定每一步该恢复哪一列。所有请求结束、移除采集钩子后，才对副本建图。**模型生成始终用 eager；图不会读写真实物理页。**

```bash
set -e
umask 077
args=(tools/probe.py --model "${model:?}" --real --tp-size 8
      --prompt-ids 760 6511 314 9338 369 --interleave-ids 96328 102357 96878
      --max-num-batched-tokens 8 --kv-cache-mib 256 --repeat 2 --max-tokens 8 --verify-ri-gdn)
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 \
  ./run.sh "${args[@]}" --trace-steps results/gdn-ar
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 \
  ./run.sh "${args[@]}" --trace-steps results/gdn-mtp --mtp
```

- 仅限本机单请求、FP16、每卡 256 MiB，禁用 PD 和 INT8。主提示重复 2 或 3 次，在末次前插入不同提示。提示长度、输出长度和批次预算均为 2–16。只在内存保留状态副本，采样记录和分数文件按私有数据管理，每次使用新目录。
- 新请求从零历史开始，不读取前一请求遗留的页内容。后续调用先逐字节核对实际读入的递归状态和卷积窗口；k=1 下拒绝草稿应从第一列恢复，接受后从第二列恢复。即使某列后来被拒绝，也要验证该列的实际写入。越过调度停止点的额外调用只检查数量，不计为接受或拒绝。
- 每卡单独建一张 FP32 递推图，按请求交替使用两个临时槽，遇到请求边界、回滚或低精度页重新装载状态。每个请求后追加一次合成空步。卷积、归一化、门控和物理页选择均在图外；检查卷积写入、递归状态写入及门控后的核心输出与实测字节相同。
- 除每个请求的 `DECODE_OK` 外，还须核对 `RI_GDN_OK`、引擎正常退出和工作进程回收。`layout` 依次列出每次请求每步的 `[有效行数, 物理槽列表, 恢复列偏移, 状态写入列数]`；`rows`、`state_writes`、`empty`、`reloads` 为每卡计数。仅凭空步和逻辑槽交替不能证明引擎重用了某个物理页。

### ts-87 八卡实测

使用 `6ab4c07` 探针、`2d72caa` 对应的运行时，先后在两套新引擎中执行上述命令。按采样记录逐步核对了 6 个请求的位置、消费历史和对应物理槽。两组都返回 `RI_GDN_OK`，各自正常退出，八卡均无残留工作进程。下表计数为**每卡**，所有 rank 的布局相同，每卡分别用自己的状态与输出做对照。

| 模式 | 英文、中文、英文的实际物理槽 | 有效行 | 递归状态写入列数 | 合成空步 | 重装次数 |
|---|---|---:|---:|---:|---:|
| AR | `1 → 6 → 1` | 34 | 24 | 3 | 3 |
| MTP k=1 | `[1,2] → [10,9] → [1,2]` | 39 | 29 | 3 | 7 |

k=1 组每个请求预填充只写第一列，随后每次校验写两列。13 个草稿中接受 9 个、拒绝 4 个；有后续有效步的 6 次接受从第二列恢复，4 次拒绝全部从第一列恢复。其余 3 次接受在请求末步，不能算作验证过后续恢复。两次英文请求各额外执行 1 步，均未计入有效步。7 次重装对应 3 次新请求和 4 次回滚。**这是对照实际写入的结果，不是让图通过物理页表寻址。**

英文两次在各自模式下都生成相同 ID，但重复间完整词表的最大绝对差为 AR `3.796875`、MTP `3.572266`。两次跨模式比较均在第 6 个词元首次分叉（AR `9338`、MTP `9564`），仅比较到该步，最大绝对差分别为 `2.609375` 和 `1.771973`。中文跨模式 8 个 ID 一致，最大绝对差 `1.222656`，两边第 3 个词元均为 `97155`，与[CPU 基准](validation.md#逐步核验区分本次拒绝与目标模型波动)不同。可见首层状态对照通过不能代替整模一致性检查，更不能归因于请求结束后才运行的图。

## 独立页池的卷积与跨流顺序

[卷积图诊断](../tools/probe_conv_pages_910a.py)用真实第 0 层的 TP8 卷积权重及预填充投影，另建四个 `[3, 1024]` 的 FP16 页，不占用引擎缓存。页 0 保留，另外三页由两个逻辑请求交错使用。每步只更新输入、请求号、两个物理页号和是否读取历史的标志。在图内比较页号、选择有效历史，以 FP32 累加四个抽头，做 SiLU 并转回 FP16，选择性写回移窗结果。每次新分配必须清除历史，禁止把旧所有者的字节当作新请求输入。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 \
  ./run.sh -m probe_conv_pages_910a --model "${model:?}" --rank 4
```

参考路径在录制前逐步用真实页号直接索引，运行原 eager 卷积。回放时生产流提交元数据和输入并写输出哨兵；执行流等生产事件后调用 `aclmdlRIExecuteAsync`；消费流等执行事件后保留整池和输出副本。下一步生产流先等消费完成。13 步之间不显式调用主机同步，整批结束后才统一同步并逐字节比对。3 个空步必须输出全零，所有未选页都必须保持原字节。这里检验依赖关系，不据此推断运行时有重叠或加速。其他图探针仍默认逐次同步。

ts-87 的 `893f4e9` 探针在单张 910A 上加载第 0 层 TP8 rank 4 分片。3 条流、39 个事件，13 步选择序列为 `1, 3, 1, 空, 2, 3, 2, 1, 空, 1, 2, 3, 空`，其中 5 次从零历史开始、5 次恢复、3 次为空。每步完整页池与输出均逐字节命中 eager 参考，进程正常退出，结束时八卡空闲。日志有分配器对齐填充提示，未据此判断性能。

此处只有独立小页池和单步卷积，没有将真实页交给图，也没有把卷积、GDN 递推和拒绝恢复接成同一张图。按固定页数展开选择不能直接扩展为长上下文缓存实现。

## 与上游引擎的边界

锁定的 Ascend V2 runner 通过 `worker/v2/utils.py` 调用 `torch.npu.graph`。显式 model-RI 不是该接口的直接替代。当前还不能把整个前向原样记录：

- [GDN](../runtime/ascend910a/overlay/vllm_ascend/attention/gdn_910a.py) 在主机读取随请求变化的状态槽、边界和恢复计数；[QSA](../runtime/ascend910a/overlay/vllm_ascend/models/qwen4_exp/qsa_910a.py) 按当前页表、位置和有效长度切片。把这些索引固化可能读写旧请求的页。
- [PLE](../runtime/ascend910a/overlay/vllm_ascend/models/qwen4_exp/ple_ops_910a.py) 仍有 CPU 上的 n-gram 计算，当前 eager INT8 入口还有主机回读和流同步。上述单卡图不包含这些步骤、共享专家、跨卡归约或调度器。
- 接入时要保留上游缓存所有权。需要验证请求切换、不同物理页及空槽、拒绝恢复和跨流依赖，不能以本次局部回放代替验收。
