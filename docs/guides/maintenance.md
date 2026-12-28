# 维护、升级与回退

## 改哪里

1. 新增设备实现放在 `src/`，相对路径即目标包路径，不能覆盖上游文件。每次构建都从干净输入开始，不修改已安装的插件。
2. 必须改动上游时，在 `patches/{vllm,vllm-ascend}/` 添加按功能划分的统一差异。使用带 `diff --git` 和 `a/`、`b/` 前缀的现有文件修改。相对路径加入 `series`；涉及新目标文件时，将**干净原件**的 SHA-256 加到 `upstream.sha256`。应用顺序以清单为准，不靠文件系统排序。
3. 使用 `./build.sh --check`，再以 `--output` 指向新目录组装。构建先检查整个归档和将被修改的原文件，拒绝不完整的队列、偏移和模糊匹配。清单记录每个产物的哈希及配方摘要，用于发现陈旧产物和意外修改，并非对不可信第三方包的签名认证。
4. 构建器直接读取固定插件 `setup.py` 的静态 entry points，借用已适配的纯 Python 硬件映射生成 `_build_info.py`。不运行上游安装器或安装 A2 原生扩展。`0.0.0+g…` 是私有导入根内用于插件发现的元数据版本；真实插件基线认完整 commit。不要把输出目录当作 pip 环境。
5. 新参数只在 `tools/launch.py` 的允许列表中声明。`profiles/` 是数据，不可 `source`，不存模型路径、设备选择或命令。本地覆盖放入被忽略的 `profiles/local/`，安装包不复制它。未验证档位放 `profiles/experimental/`。

## 取回本项目的新版本

`./update.sh` 只在已有跟踪分支、工作树干净的源码仓执行 `git pull --no-rebase --ff-only`，不会猜测或添加远端，不会改动已安装前缀。没有跟踪分支的本地开发仓会明确拒绝。更新后仍需在新目录重新构建、验证和安装；直接启动旧构建不会自动获取新补丁。

## 升级上游

```bash
python3 scripts/check_upstream.py
# 如果要求插件也与查询时的 main 对齐：
python3 scripts/check_upstream.py --strict-ascend
```

上面两条仅联网读取公开元数据，不需要凭据，也不会修改输入锁。默认检查 GitHub 最新稳定版是否与 PyPI、锁中的 vLLM 版本一致，核对 ARM64 wheel 的名称、下载地址、SHA-256 和撤回标志。插件以固定提交为准，若与 `main` 不同则输出可审查的比较链接。加 `--strict-ascend` 才将插件差异视为失败。退出码：`0` 匹配，`1` 存在差异，`2` 输入有误、远端不可达或两个发布源不一致。构建仍会对下载内容做独立校验。

- 先开本地维护分支。单独修改 `PROJECT_RELEASE.env` 的 wheel URL、版本、摘要或插件 commit 和对应归档摘要；逐个审查上游变更。不要把按 `main` 打包的 tar.gz 摘要当成按 commit 打包的摘要。
- 按功能重放，删除上游已修复的差异，并单独检查插件入口、硬件配置和缓存组 ABI。不要为通过构建而放宽哈希或 `--fuzz=0`。
- `VERSION` 与 `FORK_RELEASE` 同步变更，更新 `CHANGELOG.md` 和实测记录。项目版本独立于两个上游版本。用干净克隆验证构建，比较重复构建清单，执行 CPU 检查和目标机验证后再提升配置等级。
- `./install.sh --runtime build/candidate --prefix /path/to/new-version`。先从新前缀生成请求并记录结果，再明确切换调用方。需要回退时调用旧前缀。不自动拉取、不重启服务、不修改全局 Python。

## 测试分层

本版环境与结果见[当前验证](../validation/README.md)，两套旧前缀的只读回退演练见[历史迁移验收](../validation/migration.md)。回退检查不替换任何在线进程。

- `./scripts/check-release.sh`：Shell 语法、配方、配置、CPU 小张量测试。`--assembled` 还会检查完整清单、插件发现和组装位置中的 CPU 算子。默认检查 `build/runtime`；要验证并列的候选版本，用 `./scripts/check-release.sh --assembled build/candidate`。相对路径从源码根目录解析，忽略外部导入根变量，不会替换原构建。
- 真机：记录软件版本、可见设备、精度、缓存预算和实际输入。先执行 dummy，再对拍真实权重；对比 MTP 和 AR 时记录每个请求的接受、拒绝、目标消费历史和分数。首次编译、热首 token、稳态 decode、聚合吞吐分别统计。
- 对拍：`python tools/compare_qwen4_logits.py cpu.safetensors npu.safetensors --json compare.json`。CPU 参考由下游产生。两边必须有相同的 `input_ids`；分叉后先强制重放候选历史。只在比较完成后才把 top-1 不同作为非零退出结果。老 trace 没有路由时仍能比较 logits。
- 迁移到新模型或发布版本时，区分“构建通过”“真机能执行”“数值通过”“性能达标”。未覆盖的场景不标为支持。勿提交模型、运行时源码副本、缓存、私有配置、原始日志或测试张量。
