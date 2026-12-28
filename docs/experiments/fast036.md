# 在 0.36 上验证解码图和融合算子

[返回首页](../../README.md) · [上游版本及设备](../validation/README.md) · [按模块定位](../architecture.md#按模块定位)

这些开关只接到[离线探针](../../tools/probe.py)。仍由上游 V1 调度、分配混合缓存、决定草稿接受数，整个引擎仍为 `enforce_eager=True`。下文的「图」是工作进程内显式创建的 **ACL model-RI 局部图**，不是把一次生成、整层通信或整个模型录成一张图。默认配置不安装加速器。

## 先检查同一输入，再计时

在[已配置好的真机环境](../guides/quickstart.md#真机环境)和本仓根目录操作。只使用已分配的卡、可信的本地源码与权重。若已有其他构建，请指定空的新目录。不要让执行目录下的 `runtime/` 与组装目录重名：上游会在前者写入运行配置。

```bash
root=$PWD
export VLLM_910A_RUNTIME="$root/build/fast036"
./build.sh --output "$VLLM_910A_RUNTIME"
./build.sh --verify --output "$VLLM_910A_RUNTIME"
for part in hc gdn moe; do make -B -C "native/fused_$part" -j2 || exit; done
hc="$root/build/fused_hc/lib910a_hc.so"
gdn="$root/build/fused_gdn/lib910a_gdn.so"
moe="$root/build/fused_moe/lib910a_fused_moe.so"
export TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1
export ASCEND_RT_VISIBLE_DEVICES=0
./run.sh -m probe_live_gdn_910a
./run.sh -m probe_ri_qsa_910a
./run.sh -m probe_fused_gdn_910a --library "$gdn"
./run.sh -m probe_fused_hc_910a --library "$hc"
./run.sh -m probe_fused_moe_910a --library "$moe" --model "${model:?}" --verify
./run.sh -m probe_ri_experts_910a --library "$moe" --model "$model"
```

`model` 指向准备好的 Qwen4Exp 文本模型目录。单卡探针在一张卡上模拟不同并行度的**单个分片**，不能当成多卡推理成绩。编译产物不随源码发布；更新源码后同时重建运行时和本地库，尤其不要混用两版 HC 权重接口。

随后在同一组四卡上**分别**执行。每个进程都需正常退出；做耗时比较时，不要打开 `--check-fast`、分数输出或采样跟踪。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
common=(--real --model "${model:?}" --tp-size 4 --kv-cache-mib 256
        --max-num-batched-tokens 8 --prompt-ids 760 6511 314 9338 369)
fast=(--ri-gdn --fused-hc "$hc" --fused-moe "$moe")
./run.sh tools/probe.py "${common[@]}" "${fast[@]}" --check-fast --max-tokens 8 --repeat 2
./run.sh tools/probe.py "${common[@]}" --max-tokens 32 --repeat 5
./run.sh tools/probe.py "${common[@]}" "${fast[@]}" --max-tokens 32 --repeat 5
```

先确认 `FAST_READY` 的卡数、每次 `FAST_STATS` 中实际命中及回退计数、`DECODE_OK` 的输出和 `FAST_RELEASED`。在校验模式下每次实际调用都做同输入对照，不能把仅装载库、只运行初始化样例或全程回退计为通过。性能模式首次回放仍会对照，后续重复只收集计数。计时仅包住 `generate()`，包括预填充、解码和采样，不含模型装载和请求后的统计 RPC。观察输出分叉和耗时分布，不用单次冷请求代表稳态。

## 各开关的边界

| 开关 | 在哪一段生效 | 如何核对 |
|---|---|---|
| [递推图](../../tools/ri_decode_910a.py) `--ri-gdn` | 目标模型的 30 层，单行解码或 k=1 的一、两行验证。不同层共用同形缓冲，每次重新复制层参数和历史 | 输出、卷积窗口、每行递推状态按字节比较；写回前拦截失败。新请求无初态时不录制 |
| [递推内核](../../src/vllm_ascend/attention/fused_gdn_910a.py) `--fused-gdn DSO` | 替代上一项，只融合 FP32 状态更新。投机路径保留中间状态，由原回调提交各列 | 安装预检与逐段对照分开计数；不支持的形状保留原实现 |
| [超连接](../../src/vllm_ascend/models/qwen4_exp/fused_hc_910a.py) `--fused-hc DSO` | 四组残差、归一化和门控。合并投影中的非连续注入切片先拷入对齐缓冲 | 与同一输入的原 FP16 路径按绝对和相对误差检查，不要求逐位相同 |
| [路由专家](../../src/vllm_ascend/ops/fused_moe/fused_fp16_910a.py) `--fused-moe DSO` | 仅本卡门控升维和加权降维；路由、共享专家和跨卡归约不变 | 发射前检查专家编号，按容差与原 FP16 计算比较 |
| [专家图](../../tools/ri_experts_910a.py) `--ri-experts DSO` | 替代上一项，仅 1/2 行、每行 8 个专家；每层和行数分别建图，持有权重和原生参数 | 对照相同融合内核的即时执行，逐字节比较。单卡工具另对照未融合 FP16 |
| [定长注意力图](../../tools/ri_qsa_910a.py) `--ri-qsa` | 单请求短稠密前缀，私有 128 行工作区。仅拷贝有效范围，尾部清零，按查询行设置因果掩码 | 对照动态前缀；显式稀疏选择仍走原路径。与 `--tbe-fa` 互斥 |

图外继续解析物理页号和恢复位置，图内不保存请求页指针。切页、草稿被拒绝或仅剩一个输出位置时，仍由本次元数据决定提交目的地。以上模式不支持与 PD、INT8 或跟踪扩展混用。移除开关并重启该离线进程即可回到原路径。

## 0.36 真机记录

与[基础验收](../validation/README.md#设备验证)同型号、同版本；本组显式设置 `TASK_QUEUE_ENABLE=0`。TP4 用卡 0–3，贪心、关闭前缀缓存、每引擎单请求、5 个输入 ID 如上。下列为第一轮移植的实测，**不代表后续修改后的任一组合**。

| TP4 自回归，每次输出 32 个词元 | 第 1 / 2 次耗时（秒） | 第 3 / 4 / 5 次耗时（秒） | 32 ÷ 后三次中位耗时 |
|---|---:|---:|---:|
| 未加速 | 382.708 / 38.471 | 30.438 / 30.371 / 30.616 | 1.051 词元/秒 |
| 递推图 + 第一版 HC + 即时融合专家 | 270.650 / 29.894 | 21.844 / 21.748 / 21.678 | 1.471 词元/秒 |

后三次中位耗时由 30.438 秒降到 21.748 秒，吞吐比为 1.40。每张卡累计命中 4,650 次 GDN 图、26,080 次 HC 和 6,400 次专家计算，未见回退。这是短请求离线端到端对照；没有扣除首词耗时，不能与旧栈流式解码的 40–46 词元/秒直接比较。两组各五次的输出都出现了五种序列，各自最早在第 6 个词元分叉。按请求序号配对，共同前缀分别为 26、21、32、32、8 个词元。只比较了一条提示，尚无整模数值等价或生产吞吐结论。

另用两次 8 词元请求打开逐次对照，每张卡分别校验 420 次 GDN 图（覆盖 30 层）、2,608 次 HC、640 次专家计算。GDN 回放逐字节一致；HC、专家的最大绝对误差为 0.125、0.001953125，均通过当时设置的绝对加相对容差。两次生成分别走了 `9564` 和 `9338` 两个分支。第一版 HC 沿用了旧内核的中间半精度舍入，现已改成 FP32 注入、门控和原始归一化权重，使用独立的 v2 符号。

单卡结果（不是整模计时）：

- 递推图两种切分各 10 次，含两层权重切换、拒绝、恢复第二列及单词元尾步。输出和完整页副本逐字节一致。torch-npu 对非零存储偏移报过警告，不能外推至未测布局。
- FP32 融合递推普通 4 段、投机 5 段均命中，卷积历史一致，状态最大绝对误差分别为 `4.77e-7` 和 `2.38e-7`。第一层真实专家权重在两种切分、1/2/16 行共 6 个用例中最大绝对误差为 `1.22e-4`，另测不支持的形状回退。
- 定长注意力图 2 头与 4 头各 10 次，覆盖不连续物理页、1/2/5 个查询行、最长 128 词元。最大绝对误差分别为 `7.63e-6` 和 `6.10e-5`；修改验证对的后一行值向量不改变前一行。这里用的是普通算子录图，并非独立 TBE 内核。

- 第二版 HC 的单卡合成输入为 1、2、5、8、16、64、128 行，四种操作各重复三次，共 84 次，无跳过或错误。最大绝对误差 `0.001953125`，最大相对误差约 `0.000974`。真实激活不一定落在这个范围内。
- 专家图在第一层真实权重上换用两种切分和两种行数，各测试 5 组路由。20 次回放与即时融合结果逐字节相同，与原 FP16 算子的最大绝对误差为 `0.00030518`。

### 八卡投机短请求

八卡 MTP k=1 首轮 32 词元的未加速对照，1000 秒预算包括引擎启动，首个请求未在时限内完成。日志出现草稿接受和拒绝，不能据此给出速度或认定单一根因。后续将两组的输出长度都缩短为 **8 个词元**。卡 0–7 全部分配给同一个引擎，每条命令正常退出后再执行下一条。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
mtp=(--real --model "${model:?}" --tp-size 8 --mtp --kv-cache-mib 256
     --max-num-batched-tokens 8 --prompt-ids 760 6511 314 9338 369 --max-tokens 8)
graphs=(--ri-gdn --ri-qsa --fused-hc "$hc" --ri-experts "$moe")
./run.sh tools/probe.py "${mtp[@]}" --repeat 5
./run.sh tools/probe.py "${mtp[@]}" "${graphs[@]}" --repeat 2 --check-fast
./run.sh tools/probe.py "${mtp[@]}" "${graphs[@]}" --repeat 5
```

| TP8，每次输出 8 个词元 | 第 1 / 2 次（秒） | 第 3 / 4 / 5 次（秒） | 8 ÷ 后三次中位耗时 |
|---|---:|---:|---:|
| 未加速 | 355.434 / 37.484 | 7.214 / 7.219 / 7.239 | 1.108 词元/秒 |
| 递推、注意力及专家图 + 第二版 HC | 329.363 / 16.889 | 4.530 / 4.526 / 4.584 | 1.766 词元/秒 |

同长度中位吞吐比为 **1.59**，不能与上表 TP4 的 32 词元结果直接比较。两组共 10 次请求，每次验证 4 个草稿、接受 3 个、拒绝 1 个。基线五次均输出 `11751 13 561 6511 314 9338 369 524`，组合图前四次相同，第五次从第 6 步起变为 `9564 369 19241`。本轮不是确定性或数值等价验收。

五次加速请求每卡调用 5,070 次 HC，750 次双行递推（450 次从第二列恢复），330 次定宽注意力，1,025 次专家回放。专家按层录制 41 张图，另有 205 次调用走原路径。八个分片计数一致。首张图或首次形状的同输入检查不等于逐次检查。测速后增加了切流检查、回退原因明细及输出预填非有限值的校验，不把这些防护当作已复测的性能增益。

### 外置 TBE 编译入口

只有在能提供可信、兼容的本地 `flash_attention` 源码时，才运行下面的步骤。`FA910A_REF_PKG` 指向包含该包的目录，`tbe.common.platform` 来自 CANN。仓库不附带参考包或编译产物。当前只验证宿主启动库能编译、模拟构建和 CPU 布局，**未在 0.36 上实测这个 TBE 内核**。

```bash
make -C native/masked_fa
for heads in 2 4; do
    "$PYTHON" native/masked_fa/build_kernel.py --heads "$heads" --ref-pkg "${FA910A_REF_PKG:?}" || exit
done
ASCEND_RT_VISIBLE_DEVICES=0 ./run.sh -m probe_ri_qsa_910a --tbe-fa "$PWD/build/masked_fa"
```

先完成单卡验证，才可在组合命令中用 `--tbe-fa "$PWD/build/masked_fa"` **替换** `--ri-qsa` 做同输入对照。掩码对象的物理宽度为 512，并不提高模型探针 128 词元的上限。
