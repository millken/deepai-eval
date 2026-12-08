# HANDOFF — 2026-12-08

接手前读这一份就够。它是自包含的，记录了 `deepai-eval evolve` 自我进化闭环的当前状态、设计边界、关键不变量与两天后实盘验收清单。

---

## 1. 仓库与跨仓关联状态

### 本仓库（`/Users/millken/github.com/millken/deepai-eval`）
- 当前分支：`main`，已合入并推送 `deepai-eval evolve` 自我进化闭环（通过 `go vet ./...`、`go test -race ./...`，并已编译 `./bin/deepai-eval`）：
  - `cmd/deepai-eval/main.go`：增加 `signal.NotifyContext`（`SIGINT`/`SIGTERM`）透传给 `root.ExecuteContext(ctx)`，确保中断时优雅取消 Agent 且**不推进**水位线。
  - `internal/evalcmd/helpers.go`：`AddCommands` 注册 `addEvolve(root)`。
  - `internal/evalcmd/evolve.go`：`deepai-eval evolve` 增量遥测采集、切片落盘、水位线管理与闭环 AI 进化 Agent 调度。
  - `internal/evalcmd/evolve_test.go`：覆盖增量偏移/文件轮转/半行保护、无损数据包导出、以及端到端 AI Agent 读切片改源码并推进水位线的单测。

### 主仓库关联（`/Users/millken/github.com/millken/deepai`）
- **PR [#95](https://github.com/millken/deepai/pull/95)**（分支 `feat/evolve-telemetry-logs`，提交 `015e391`）：
  1. `TurnMetrics` / `ToolResultMetric` 新增可选字段 `ts`（RFC3339）、`session_id`、`model`、`agent_type`、`cache_read_tokens`、`duration_ms` 及失败工具 `status: "failed"`（全部 `omitempty`，兼容旧 JSONL）。
  2. 未显式配置 `DEEPAI_ERROR_FILE` 时，CLI 默认将 `Warn/Error` 异步写入 `~/.deepai/logs/error.log`（自动创建目录，超过 `10 MiB` 轮转为 `error.log.1`），并在 `react.go` 中为非取消的 LLM 流错误补齐 `slog.Warn("llm stream failed", ...)`。
- **注意**：合入 PR #95 后需在 `millken/deepai` 执行一次 `make install`，让日常运行的 `~/.local/bin/deepai` 开始产出带 `ts`/`session_id` 的 `metrics.jsonl` 与 `~/.deepai/logs/error.log`。

---

## 2. 为什么做 `evolve`，以及被否掉的错误方向

### 背景
仓库原有 `deepai-eval analyze`（`internal/evalcmd/analyze.go`）只看 `task` 子代理委派的 `subagent_stats` 与一条 `bash` 符号大纲正则，从未在日常真正用起来——主代理单轮串行跑 50 步、自动压缩与 `token_aging` 从未触发、`run_code` 报错后整场退回 `bash`、单步思考阻塞 4–7 分钟，它全部报告“✓ 无问题”。

### 已否掉的弯路（不要走回去）
第一版尝试在 Go 里写六条确定性 `detect*` 根因规则，先判定好问题再喂给模型修。**这条路是错的，已彻底撤掉**：
1. 写死在 Go 里的 `if` 阈值只能抓已知问题，对新型退化（缓存命中率崩塌、新工具误路由、提示词相互干扰等）完全失明；
2. 一旦没命中写死的阈值，连 AI 都不会被唤醒，所谓“自我进化”退化成了静态 lint。

### 当前架构定稿：Go 只做无损增量切片，AI 全权完成「分析 → 源码追查 → 修复与单测」
- **Go 侧职责（纯数据层，零主观诊断）**：
  1. 维护增量水位线 `~/.deepai/evolve_state.json`。
  2. 若距上次水位线**没有任何新增 session 消息、metrics 行或告警日志**（且未传 `--force-agent`），直接退出，零 Token 消耗。
  3. 只要有新增数据，立刻在 `~/.deepai/evolve/<YYYYMMDD_HHMMSS>/` 下落盘完整增量证据包：
     - `overview.md` / `overview.json`：无偏见的客观统计索引（`config.yaml` 快照；每个增量会话的步数、活跃耗时 vs 人类跨轮空闲耗时、LLM 耗时 vs 工具耗时、最慢单步、单步最高输出 token、工具调用分布、压缩标记数；metrics 聚合与缓存占比；日志与 SSE 流异常聚类）。
     - `sessions.jsonl`：逐消息轨迹切片（含 `seq`、`is_new`、`delta_sec`、`input_tokens`/`output_tokens`/`cache_read_tokens`、`compacted`、工具参数摘要与报错预览）。
     - `metrics.jsonl`：本窗口新增的原始 token/tool 指标行。
     - `logs.txt`：本窗口新增的 `error.log` / `debug.log` / `$DEEPAI_STREAM_TRACE_FILE`（`kind:"stall"` 或非 `eof` 断流）原始行。
- **AI Agent 职责（分析 + 修复闭环）**：
  - 挂载 `run_code`、`FileTools`（`code_map`/`read_file`/`edit_file`/`write_file`/`glob`/`grep`）、`bash`、`todo_write`，工作目录直接切入 `deepai` 源码仓。
  - 先读 `overview.md`，再用 `run_code` / `read_file` / `grep` 穿透查 `<bundle_dir>/sessions.jsonl`、`metrics.jsonl`、`logs.txt` 自主发现异常，再进 `deepai` 源码核实 `file:line`。
  - 确认属于 `deepai` 机制/代码/提示词缺陷的，直接做最小化修复并补单测，跑过受影响包的 `gofmt -l`、`go vet`、`go test`；确认属于用户本地 `~/.deepai/config.yaml` 配置失配的，只写建议绝不改写配置文件；若窗口内会话健康无缺陷，明确结论“无需改动”，不制造垃圾 diff。

---

## 3. 关键不变量（改 `evolve.go` 前必读）

1. **水位线推进时机**：`saveEvolveState`（临时文件 + `os.Rename` 原子写）**只能**在 `runEvolveAgent` 完整成功返回之后执行，且 `--dry-run` 与 `--collect-only` 绝不推进水位线。任何中途报错或 `Ctrl+C` 必须保留旧水位线，保证重跑不会漏掉未处理完的数据窗口。
2. **文件增量尾读（`readIncrementalLines`）**：
   - 当 `currentSize < prevOffset` 时（如日志或 `.deepai-metrics.jsonl` 被轮转/清空），自动将偏移重置为 `0` 从头读，防止永久 seek 到 EOF 之外失明。
   - 只消费到最后一个 `\n`（`bytes.LastIndexByte(buf, '\n')`），末尾未写完的半行留给下一次读取，防止撕裂并发正在写入的 JSONL 行。
3. **续跑会话的增量与上下文兼顾**：`SessionSeqs[sessionID]` 记录上次已分析到的最大 `messages.seq`。旧会话被 `deepai -c/-r` 续跑后，`maxSeq > prevSeq` 会重新纳入该会话，`sessions.jsonl` 中每步带 `"is_new": seq > prevSeq` 标记，既不丢前文上下文，又能区分新增回合。
4. **活跃持锁空会话保护**：查询 `session_locks` 表，对心跳 `< 90s` 且当前仅有 1 条 `human` 消息、尚无任何 AI 回复落盘的正在运行会话自动跳过，不在它跑完首轮前提前消费它的序号。
5. **`os.Chdir(repoRoot)` 不可删**：`deepai` 的 `builtin.FileTools()` 与 `sandbox.ExecDirect`（`bash`）均按当前进程 `cwd` 解析相对路径。`runEvolve` 入口先把 `StatePath`/`OutDir`/`DBPath`/`ConfigPath` 全部转为绝对路径，`runEvolveAgent` 再 `os.Chdir(repoRoot)`（配 `defer os.Chdir(origWD)`），否则从 `deepai-eval` 目录启动时 Agent 的相对路径读写和 `go test ./pkg/...` 都会打错仓库。
6. **Git 与配置红线**：进化 Agent 被硬约束禁止执行 `git commit`、`git push`、`git merge`、`git reset --hard`、`git checkout --`，且禁止修改 `~/.deepai/config.yaml` 与 `~/.deepai/.env`。修复一律以干净的工作区 `git diff` 交付人工审阅。

---

## 4. 两天后首次实盘运行与验收基准

2026-12-08 当天清理过 `deepai.db` 与 `.deepai-metrics.jsonl`，计划日常使用两天积累真实数据后再跑首次正式进化。

### 操作命令

```bash
# 0. 确保主仓库 PR #95 合入并安装到 ~/.local/bin/deepai
cd /Users/millken/github.com/millken/deepai && make install

# 1. （可选）两天后先零副作用预览采集到的增量概览（不写磁盘、不调模型、不推水位线）
/Users/millken/github.com/millken/deepai-eval/bin/deepai-eval evolve --dry-run

# 2. （可选）只落盘增量证据包供人工抽查，不调模型、不推水位线
/Users/millken/github.com/millken/deepai-eval/bin/deepai-eval evolve --collect-only

# 3. 正式运行 AI 闭环分析与代码修复（成功后推进 ~/.deepai/evolve_state.json）
/Users/millken/github.com/millken/deepai-eval/bin/deepai-eval evolve --repo /Users/millken/github.com/millken/deepai
```

### 预期 AI 应能自主从真实数据中抓出的已知隐患（可作首次进化效果对照）
在清理前对 9 个历史会话做过一次静态抽样，发现以下真实机制问题仍存在于 `millken/deepai` 与本地配置中——两天后跑 `evolve` 时可观察 AI 能否自行从 `sessions.jsonl` / `metrics.jsonl` 定位并修对：
1. **`token_aging` 被默认滑动窗口静默屏蔽**：`config.yaml` 开了 `token_aging: true`，但 `KeepFullTurns` 默认解析为 `10`，而 `pkg/agent/session_window.go` 的 `promptViewForRequest` 在 `keepFullTurns > 0` 时直接原样返回 `messages`，跳过 `buildPromptView`；同时单次用户输入内跑 30–50 步 ReAct 循环时 `RoleHuman` 数 `≤ 10`，`splitKept` 的 `boundary=0` 不触发后台摘要，叠加本地 `config.yaml` 的 `context_window: 1000000` 把 `guardWindowPressure` 推到 `750k` tokens，导致 150k–300k 上下文零压缩、零老化。
2. **`glm-5.4` 默认高思考强度乘以多步未老化上下文**：`effort` 未设时 `glm-5.4` 默认 `max`，在 `tool_use` 中间步单步生成 1.5 万–2.5 万 output/thinking tokens，单步推理高达 200s–450s。
3. **`run_code` 触碰内部 `max_tool_calls` 上限报错后整场退回串行 `bash`**：脚本抛 `tool call limit exceeded` 后模型不再使用 `run_code`；此外检索仓库外路径（如 `/opt/homebrew/...`）时模型习惯退回 `bash` `cd && grep/cat`。

---

## 5. 后续可选跟进项

- **升级 `deepai-eval/go.mod` 的 `github.com/millken/deepai` 版本**：当前 `go.mod` 仍钉在 `4c85555`（间接依赖旧 `fastschema/qjs` + `wazero`）。待 `millken/deepai#95` 合入 `main` 后，可在 `deepai-eval` 执行 `go get github.com/millken/deepai@main && go mod tidy`，使 `evolve` 内置的进化 Agent 也一并切到纯 Go 的 `go-quickjs`（PR #93）与最新压缩计量修复（PR #94）。
