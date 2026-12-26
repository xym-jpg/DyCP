# DyCP · vLLM-Ascend 动态 PCP Prefill

DyCP 在纯 Prefill 步开始前，按本批请求的新增 token 数和历史长度，在原生 PCP、轮转 PCP 与整请求分配（RS）之间选择布局。首版依据动态 CP 设计稿 v1.1，在已有的 `2e86aace` 版动态 PCP 补丁上补齐保护逻辑、采样与验证，面向 Ascend 950PR / 950DT 上的 GLM-5.2 SFA。

**当前状态**　默认关闭。CPU 和 8 进程 Gloo 验证已通过。NPU 精度与端到端性能仍待实测。未提供生产校准表，`auto` 在未命中有效校准数据时沿用原生 PCP。

## 获取代码

[`src/`](src) 按 vllm-ascend 的相对路径保存 17 个新增或修改后的完整文件，便于审阅。[完整补丁](vllm-ascend-dynamic-pcp-312f64fc.patch) 用于将相同改动应用到下表中的上游版本。[`validation/`](validation) 提供独立的 CPU 复验、日志分析和服务验收工具。

| 仓库 | 拉取的 main 提交 | 本次改动 |
| --- | --- | --- |
| [vllm](https://github.com/vllm-project/vllm/tree/0e94d321cae600b177156c72d74fcf8dc887780a) | `0e94d321cae600b177156c72d74fcf8dc887780a` | 复用 PCP 分区、写入掩码和采样恢复 |
| [vllm-ascend](https://github.com/vllm-project/vllm-ascend/tree/312f64fc3a380eb8d6c9d60c7e493310d8bb6e61) | `312f64fc3a380eb8d6c9d60c7e493310d8bb6e61` | 增加同步动态 PCP、配置与单元测试 |

首次在新目录中复现时执行以下命令。已应用补丁的工作区可直接跳到[本机复验](#本机复验)。

```bash
git clone https://github.com/xym-jpg/DyCP.git
cd DyCP
git init vllm
git -C vllm remote add origin https://github.com/vllm-project/vllm.git
git -C vllm fetch --depth=1 origin 0e94d321cae600b177156c72d74fcf8dc887780a
git -C vllm checkout --detach FETCH_HEAD
git init vllm-ascend
git -C vllm-ascend remote add origin https://github.com/vllm-project/vllm-ascend.git
git -C vllm-ascend fetch --depth=1 origin 312f64fc3a380eb8d6c9d60c7e493310d8bb6e61
git -C vllm-ascend checkout --detach FETCH_HEAD
git -C vllm-ascend apply --check ../vllm-ascend-dynamic-pcp-312f64fc.patch
git -C vllm-ascend apply ../vllm-ascend-dynamic-pcp-312f64fc.patch
```

## 代码入口

- [配置和示例](src/docs/source/user_guide/configuration/additional_config.md#dynamic-pcp-for-sparse-prefill)以及 [AscendConfig](src/vllm_ascend/ascend_config.py)。
- [Runner](src/vllm_ascend/worker/v2/model_runner.py) 在缓存初始化后绑定能力，在最终排序完成后生成计划。[PCP Manager](src/vllm_ascend/worker/v2/pcp_manager.py) 让 Dispatch 和分区消费同一份计划，在异常退出时清理。
- [布局](src/vllm_ascend/worker/v2/dynamic_cp/layout.py) 实现原生首尾切分、轮转首尾切分和整请求分配。RS 先按新增 Q 降序、再按扫描量排序，按各卡累计 Q 和扫描量分配。每步只执行一个布局，同一请求可在相邻步换布局。
- [运行时检查](src/vllm_ascend/worker/v2/dynamic_cp/model_spec.py) 和 [决策](src/vllm_ascend/worker/v2/dynamic_cp/policy.py) 校验层、Indexer、缓存、副本条件、工作区与容量。保留现有主 KV、Indexer K/scale、O 投影、MoE 同步与输出恢复。调度器、全局预算、KV 块分配与通信组保持原样。

## 启用与回退

沿用能装下模型和 KV 的单机 MRV2 运行环境，PCP=8，DP=TP=PP=DCP=1，Eager，保持基线的 EP 配置。先确认进程加载的是修改后的 Ascend 插件。把以下配置合并到各 Rank 相同的 `--additional-config` 中。

```json
{"dynamic_cp":{"mode":"shadow","sample_every_steps":1,"verify_plan":true}}
```

1. 先用 `shadow` 核对日志中的 `runtime_key`、容量和 q/H，实际始终执行原生 PCP。联调时用 `verify_plan` 检查全组一致性，计时前关闭此项，避免把调试通信算作收益。
2. 分别重启运行 `force_native`、`force_rotate`、`force_rs`。强制模式保留安全检查。轮转要求峰值行数降低且负载保护通过。RS 要求每个 Rank 都有工作，且不超过原生峰值和已验证容量。以日志的 `choice` 和 `reason` 确认实际生效比例。
3. 使用独立恢复的等价缓存做配对实验，生成对应机型的校准表，再启用 `auto`。无表、桶未命中、校准不匹配或容量不符时回退原生 PCP。默认 `mode=off`，重启设回此值即可回滚。

仅纯文本纯 Prefill 且每条 q 大于 1 才能切换。Decode、混批、dummy、profile、图模式、投机、外部 KV 传输、KVPP、稀疏卸载以及未验证后端保留框架原有处理。原生 PCP 自身的部署约束仍适用。暂不开放方案 C 的异步副本更新、在线探索和 `load_threshold`。本版选用文档首推的成对耗时差策略。

## 校准和观测

从相同快照交错测两种布局，保证前一步布局相同。配对耗时包含切换开销，单位为整数微秒。每个桶按有序 q/H 和前一布局精确匹配，避免外推。硬件、软件、模型执行路径与容量进入运行时指纹。轮转基线须用 `pcp_layout=rotate` 单独建表。

每条 JSONL 包含 `runtime_key`、`pcp_layout`、`bucket`、`native_us`、`rs_us`、`split` 和 `p90_guard_passed`。前 3 项来自计划日志。每桶至少 5 对训练数据和 10 对独立验证数据，任一条未通过服务 P90 保护即排除该桶。示例格式见上方配置文档。不要把回退后的耗时记成 RS。没有随包提供生产校准表。

```bash
python validation/step_report.py server.log
python -I vllm-ascend/vllm_ascend/worker/v2/dynamic_cp/calibration.py pairs.jsonl profile.json
```

校准脚本报告 0%、1%、3% 三档留出集误选损失与放弃收益。下例要求预测净收益减去留出集绝对误差 P90 后仍严格大于基线整步时间的 3%。表在初始化时读取。出现漂移时剔除对应桶并在下次部署加载新表。

```json
{"dynamic_cp":{"mode":"auto","profile_path":"/data/dycp/profile.json","min_saving_ratio":0.03}}
```

可选 `sample_device_time=true` 在 Rank 0 记录前向流的事件区间及已覆盖桶的同布局 EMA。只读已完成事件，队列满时丢弃采样。该时间排除了部分调度和采样工作，仅用于观察漂移。每步计划不读取本地计时数据。

## 本机复验

在两仓同级目录运行。CPU 脚本使用 Python 3.12、NumPy、Pydantic 2、pytest 与支持 Gloo 的 CPU PyTorch。每个测试程序独立启动，隔离对设备模块的替身。脚本从两个实际源码树加载主机侧实现和选定测试，替换 NPU、模型、分配器及部分导入边界。

```bash
python validation/run_cpu.py --gloo
```

本机通过 22 项规划、配置与校准测试，36 项选定的 Manager 测试和 6 项报告工具测试。另有 600 组输入 × 3 种布局 × 2 种补齐宽度的 3,600 个映射检查，覆盖 PCP 2/4/8/16。8 进程 Gloo 用合成缓存载荷验证了跨步副本、恢复、自动命中与未命中、错误拦截。末尾的配置不一致警告来自故意注入的故障。完整仓库环境可直接在 vllm-ascend 根目录运行以下测试。

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tests/ut/worker/test_dynamic_cp*.py tests/ut/worker/test_pcp_manager_v2.py
```

本机也核对了补丁在干净基线上的应用结果。17 个改动文件适用的 Ruff、codespell 和 typos 检查均通过。仓库全量 `bash format.sh ci` 在安装 markdownlint 所需的 Node.js 环境时下载超时，尚未跑完。

## 仍需在真机验收

1. 固定权重、输入、采样、缓存快照，强制原生 → RS → 原生和反向切换，核对每层有效主 KV、Indexer K/scale、Top-k、隐藏状态、logits、输出归属和 HCCL 顺序。记录峰值显存、等待及通信时间。CPU 用例无法验证这些设备结果。
2. 复现 32 条 H=1024、q=18 的纯 Prefill，原生峰值 128 行、补齐 448 行，轮转与 RS 峰值 72 行、补齐 0 行。再测 8 条 q=1024 后同一长请求 H=1024、q=8192 的回退。以上为布局预期，未推断性能。
3. 在四种模式上交错重复同一到达流，使用 [服务验收脚本](validation/service_replay.py) 文件头的 JSONL 格式。执行 `python validation/service_replay.py results.jsonl`。脚本按完成请求数除以首个到达至最后完成时间计算 QPS，输出 TTFT 的均值和分位数。缺失、超时、失败或未完成都会阻止验收。
4. 脚本按每个指标的配对差值中位数给出至少 95% 的非参数置信区间，至少需要 6 轮才能给出有限区间。保守放行条件为自动模式相对原生 QPS 差值下界大于 0、P90 TTFT 差值上界不大于 0。固定流量试验和最大可持续到达率应分开报告。当前没有真机性能或精度结论。
