package evalcmd

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/millken/deepai/pkg/llm"
	"github.com/millken/deepai/pkg/models"
)

func TestReadIncrementalLines_OffsetRotationAndPartialTail(t *testing.T) {
	path := filepath.Join(t.TempDir(), "metrics.jsonl")
	if err := os.WriteFile(path, []byte("{\"a\":1}\n{\"b\":2}\n{\"partial\":"), 0o600); err != nil {
		t.Fatal(err)
	}

	lines, off1, err := readIncrementalLines(path, 0)
	if err != nil {
		t.Fatalf("first read: %v", err)
	}
	if len(lines) != 2 || lines[0] != `{"a":1}` || lines[1] != `{"b":2}` {
		t.Fatalf("unexpected lines: %v", lines)
	}
	if off1 != int64(len("{\"a\":1}\n{\"b\":2}\n")) {
		t.Fatalf("offset = %d, want only newline-terminated prefix", off1)
	}

	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString("3}\n{\"c\":4}\n"); err != nil {
		f.Close()
		t.Fatal(err)
	}
	f.Close()

	lines2, off2, err := readIncrementalLines(path, off1)
	if err != nil {
		t.Fatalf("second read: %v", err)
	}
	if len(lines2) != 2 || lines2[0] != `{"partial":3}` || lines2[1] != `{"c":4}` {
		t.Fatalf("unexpected incremental lines: %v", lines2)
	}
	if off2 <= off1 {
		t.Fatalf("expected offset to advance: %d -> %d", off1, off2)
	}

	if err := os.WriteFile(path, []byte("{\"rotated\":true}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	lines3, off3, err := readIncrementalLines(path, off2)
	if err != nil {
		t.Fatalf("post-rotation read: %v", err)
	}
	if len(lines3) != 1 || lines3[0] != `{"rotated":true}` || off3 != int64(len("{\"rotated\":true}\n")) {
		t.Fatalf("post-rotation got lines=%v off=%d", lines3, off3)
	}
}

func createEvolveTestDB(t *testing.T, dbPath string) *sql.DB {
	t.Helper()
	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { db.Close() })
	schema := `
	CREATE TABLE sessions (
		id TEXT PRIMARY KEY,
		user_id TEXT DEFAULT '',
		title TEXT DEFAULT '',
		model TEXT DEFAULT '',
		cwd TEXT DEFAULT '',
		source TEXT DEFAULT 'cli',
		state TEXT DEFAULT 'active',
		created_at REAL NOT NULL,
		updated_at REAL NOT NULL,
		metadata TEXT DEFAULT '{}'
	);
	CREATE TABLE messages (
		id TEXT PRIMARY KEY,
		session_id TEXT NOT NULL,
		seq INTEGER NOT NULL,
		role TEXT NOT NULL,
		content TEXT DEFAULT '',
		tool_calls TEXT DEFAULT '[]',
		tool_result TEXT DEFAULT '',
		metadata TEXT DEFAULT '',
		created_at REAL NOT NULL
	);
	CREATE TABLE session_locks (
		session_id TEXT PRIMARY KEY,
		pid INTEGER NOT NULL,
		host TEXT DEFAULT '',
		acquired_at REAL NOT NULL,
		heartbeat_at REAL NOT NULL
	);`
	if _, err := db.Exec(schema); err != nil {
		t.Fatal(err)
	}
	return db
}

func insertEvolveMsg(t *testing.T, db *sql.DB, sid string, seq int, role, content, calls, result, meta string, at time.Time) {
	t.Helper()
	id := sid + "_" + time.Duration(seq).String()
	if _, err := db.Exec(`INSERT INTO messages (id, session_id, seq, role, content, tool_calls, tool_result, metadata, created_at) VALUES (?,?,?,?,?,?,?,?,?)`,
		id, sid, seq, role, content, calls, result, meta, float64(at.Unix())); err != nil {
		t.Fatal(err)
	}
}

func TestCollectAndWriteEvolveBundle_ExportsTrajectoryMetricsAndLogs(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("HOME", tmp)
	home := filepath.Join(tmp, ".deepai")
	if err := os.MkdirAll(filepath.Join(home, "logs"), 0o700); err != nil {
		t.Fatal(err)
	}

	dbPath := filepath.Join(home, "deepai.db")
	db := createEvolveTestDB(t, dbPath)
	now := time.Now().UTC().Truncate(time.Second)
	base := now.Add(-4 * time.Hour)

	sid := "20261208_100000_aaaa"
	if _, err := db.Exec(`INSERT INTO sessions (id, title, model, created_at, updated_at, metadata) VALUES (?,?,?,?,?,?)`,
		sid, "排查性能退化", "glm-5.4", float64(base.Unix()), float64(now.Add(-5*time.Minute).Unix()), `{"model":"glm-5.4"}`); err != nil {
		t.Fatal(err)
	}

	insertEvolveMsg(t, db, sid, 1, "human", "排查问题", "[]", "", "", base)
	t1 := base.Add(180 * time.Second)
	insertEvolveMsg(t, db, sid, 2, "ai", "", `[{"id":"c1","name":"grep","arguments":{"pattern":"foo"}}]`, "", `{"usage_metadata":"{\"input_tokens\":95000,\"output_tokens\":14000,\"cache_read_tokens\":80000}"}`, t1)
	insertEvolveMsg(t, db, sid, 3, "tool", "match line", "[]", `{"call_id":"c1","tool_name":"grep","status":"completed","duration":100000000}`, "", t1.Add(time.Second))

	tTurn2 := t1.Add(150 * time.Minute)
	insertEvolveMsg(t, db, sid, 4, "human", "继续", "[]", "", "", tTurn2)
	insertEvolveMsg(t, db, sid, 5, "ai", "完成分析", "[]", "", "", tTurn2.Add(10*time.Second))

	metricsPath := filepath.Join(tmp, "metrics.jsonl")
	metricsLines := strings.Join([]string{
		`{"type":"turn","ts":"` + now.Add(-20*time.Minute).Format(time.RFC3339) + `","session_id":"` + sid + `","model":"glm-5.4","turn":1,"input_tokens":145000,"cache_read_tokens":100000,"context":{"tool_bytes":220000,"total_bytes":310000}}`,
		`{"type":"tool","ts":"` + now.Add(-20*time.Minute).Format(time.RFC3339) + `","session_id":"` + sid + `","turn":1,"tool_name":"run_code","result_bytes":2048,"nested_bytes":18432,"rc_outcome":"ok"}`,
	}, "\n") + "\n"
	if err := os.WriteFile(metricsPath, []byte(metricsLines), 0o600); err != nil {
		t.Fatal(err)
	}

	errLogPath := filepath.Join(home, "logs", "error.log")
	errLog := `time=` + now.Add(-15*time.Minute).Format(time.RFC3339) + ` level=WARN msg="session summary failed" err="context deadline exceeded"` + "\n"
	if err := os.WriteFile(errLogPath, []byte(errLog), 0o600); err != nil {
		t.Fatal(err)
	}

	tracePath := filepath.Join(tmp, "stream-trace.jsonl")
	t.Setenv("DEEPAI_STREAM_TRACE_FILE", tracePath)
	traceLine := `{"kind":"stall","started_at":"` + now.Add(-10*time.Minute).Format(time.RFC3339) + `","last_event_type":"content_block_delta","pings":0}` + "\n"
	if err := os.WriteFile(tracePath, []byte(traceLine), 0o600); err != nil {
		t.Fatal(err)
	}

	cfg := Config{
		Model:         "glm-5.4",
		ContextWindow: 1000000,
		TokenAging:    true,
		RunCode:       true,
		TokenMetrics:  metricsPath,
	}

	bundle, rawSlices, _, err := collectEvolveBundle(now, now.Add(-24*time.Hour), true, cfg, dbPath, home, EvolveState{}, EvolveState{})
	if err != nil {
		t.Fatalf("collectEvolveBundle: %v", err)
	}
	if len(bundle.Sessions) != 1 {
		t.Fatalf("sessions = %d, want 1", len(bundle.Sessions))
	}
	st := bundle.Sessions[0]
	if st.IdleSeconds < 8900 || st.ActiveSeconds != 191 || st.PeakInputTokens != 145000 || st.MaxStepOutTok != 14000 {
		t.Fatalf("unexpected session stats: %+v", st)
	}
	if bundle.Metrics.RunCodeRuns != 1 || bundle.Metrics.RunCodeSavedBytes != 16384 || len(bundle.Logs) != 2 {
		t.Fatalf("unexpected metrics/logs summary: metrics=%+v logs=%+v", bundle.Metrics, bundle.Logs)
	}

	bundleDir := filepath.Join(tmp, "bundle-out")
	if err := writeEvolveBundleFiles(bundleDir, bundle, rawSlices); err != nil {
		t.Fatalf("writeEvolveBundleFiles: %v", err)
	}
	for _, fn := range []string{"overview.json", "overview.md", "sessions.jsonl", "metrics.jsonl", "logs.txt"} {
		if _, err := os.Stat(filepath.Join(bundleDir, fn)); err != nil {
			t.Errorf("missing bundle file %s: %v", fn, err)
		}
	}
}

type fakeEvolveProvider struct {
	mu    sync.Mutex
	calls int
}

var bundleDirRE = regexp.MustCompile("原始切片位于 `([^`]+)`")

func (p *fakeEvolveProvider) Chat(context.Context, llm.ChatRequest) (llm.ChatResponse, error) {
	return llm.ChatResponse{}, nil
}

func (p *fakeEvolveProvider) Stream(_ context.Context, req llm.ChatRequest) (<-chan llm.StreamChunk, error) {
	p.mu.Lock()
	step := p.calls
	p.calls++
	p.mu.Unlock()

	var bundleDir string
	for _, m := range req.Messages {
		if match := bundleDirRE.FindStringSubmatch(m.Content); len(match) == 2 {
			bundleDir = match[1]
			break
		}
	}

	ch := make(chan llm.StreamChunk, 1)
	go func() {
		defer close(ch)
		switch step {
		case 0:
			ch <- llm.StreamChunk{
				ToolCalls: []models.ToolCall{
					{ID: "tc1", Name: "read_file", Arguments: map[string]any{"path": filepath.Join(bundleDir, "sessions.jsonl")}},
					{ID: "tc2", Name: "read_file", Arguments: map[string]any{"path": "pkg/sample/target.go"}},
				},
				Stop: "tool_calls",
				Done: true,
			}
		case 1:
			ch <- llm.StreamChunk{
				ToolCalls: []models.ToolCall{
					{
						ID:   "tc3",
						Name: "edit_file",
						Arguments: map[string]any{
							"path":       "pkg/sample/target.go",
							"old_string": "const Enabled = false",
							"new_string": "const Enabled = true",
						},
					},
				},
				Stop: "tool_calls",
				Done: true,
			}
		default:
			ch <- llm.StreamChunk{
				Message: &models.Message{Role: models.RoleAI, Content: "已完成分析与修复：开启 Enabled。"},
				Stop:    "end_turn",
				Done:    true,
			}
		}
	}()
	return ch, nil
}

func TestRunEvolve_EndToEndAIAgentAnalyzesBundleFixesRepoAndAdvancesWatermark(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("HOME", tmp)
	t.Setenv("DEEPAI_TOKEN_METRICS", "")
	t.Setenv("DEEPAI_ERROR_FILE", "")
	t.Setenv("DEEPAI_DEBUG_FILE", "")
	t.Setenv("DEEPAI_STREAM_TRACE_FILE", "")

	home := filepath.Join(tmp, ".deepai")
	if err := os.MkdirAll(filepath.Join(home, "logs"), 0o700); err != nil {
		t.Fatal(err)
	}
	cfgPath := filepath.Join(home, "config.yaml")
	if err := os.WriteFile(cfgPath, []byte("provider: anthropic\nmodel: glm-5.4\nrun_code: true\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	fakeRepo := filepath.Join(tmp, "fake-deepai")
	if err := os.MkdirAll(filepath.Join(fakeRepo, "pkg", "sample"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fakeRepo, "go.mod"), []byte("module github.com/millken/deepai\n\ngo 1.26.1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	targetFile := filepath.Join(fakeRepo, "pkg", "sample", "target.go")
	if err := os.WriteFile(targetFile, []byte("package sample\n\nconst Enabled = false\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	dbPath := filepath.Join(home, "deepai.db")
	db := createEvolveTestDB(t, dbPath)
	now := time.Now().UTC().Truncate(time.Second)
	sid := "20261208_120000_inc1"
	if _, err := db.Exec(`INSERT INTO sessions (id, title, model, created_at, updated_at) VALUES (?,?,?,?,?)`,
		sid, "闭环测试", "glm-5.4", float64(now.Add(-10*time.Minute).Unix()), float64(now.Add(-5*time.Minute).Unix())); err != nil {
		t.Fatal(err)
	}
	insertEvolveMsg(t, db, sid, 1, "human", "test query", "[]", "", "", now.Add(-10*time.Minute))
	insertEvolveMsg(t, db, sid, 2, "ai", "test answer", "[]", "", "", now.Add(-9*time.Minute))

	statePath := filepath.Join(home, "evolve_state.json")
	outDir := filepath.Join(home, "evolve")
	provider := &fakeEvolveProvider{}

	var out1, errOut1 bytes.Buffer
	if err := runEvolve(context.Background(), EvolveOptions{
		RepoPath:     fakeRepo,
		StatePath:    statePath,
		OutDir:       outDir,
		DBPath:       dbPath,
		ConfigPath:   cfgPath,
		Format:       "json",
		DryRun:       true,
		testProvider: provider,
	}, &out1, &errOut1); err != nil {
		t.Fatalf("dry-run evolve: %v", err)
	}
	if provider.calls != 0 {
		t.Fatalf("dry-run must not invoke AI Agent, calls=%d", provider.calls)
	}
	if _, err := os.Stat(statePath); !os.IsNotExist(err) {
		t.Fatalf("dry-run must not write state file")
	}

	var out2 bytes.Buffer
	if err := runEvolve(context.Background(), EvolveOptions{
		RepoPath:     fakeRepo,
		StatePath:    statePath,
		OutDir:       outDir,
		DBPath:       dbPath,
		ConfigPath:   cfgPath,
		Format:       "json",
		testProvider: provider,
	}, &out2, &errOut1); err != nil {
		t.Fatalf("closed-loop evolve: %v", err)
	}

	var b2 EvolveBundle
	if err := json.Unmarshal(out2.Bytes(), &b2); err != nil {
		t.Fatal(err)
	}
	if !b2.AgentRan || !strings.Contains(b2.AgentOutput, "开启 Enabled") {
		t.Fatalf("expected AI Agent to run and return report, got %+v", b2)
	}
	patched, err := os.ReadFile(targetFile)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(patched), "const Enabled = true") {
		t.Fatalf("expected AI Agent to patch repo file, got %q", string(patched))
	}

	prevCalls := provider.calls
	var out3 bytes.Buffer
	if err := runEvolve(context.Background(), EvolveOptions{
		RepoPath:     fakeRepo,
		StatePath:    statePath,
		OutDir:       outDir,
		DBPath:       dbPath,
		ConfigPath:   cfgPath,
		Format:       "json",
		testProvider: provider,
	}, &out3, &errOut1); err != nil {
		t.Fatalf("second evolve with empty delta: %v", err)
	}
	var b3 EvolveBundle
	if err := json.Unmarshal(out3.Bytes(), &b3); err != nil {
		t.Fatal(err)
	}
	if b3.AgentRan || provider.calls != prevCalls {
		t.Fatalf("empty incremental window must skip AI Agent, got AgentRan=%v calls=%d->%d", b3.AgentRan, prevCalls, provider.calls)
	}
}

// truncatedEvolveProvider drives the real agent into the exact shape of the
// 2026-12-16 evolve incident: one tool call exhausts a MaxToolCalls=1 budget,
// the forced wrap-up starts streaming its report, and the run's wall-clock
// deadline kills the stream mid-generation.
type truncatedEvolveProvider struct {
	mu    sync.Mutex
	calls int
}

func (p *truncatedEvolveProvider) Chat(context.Context, llm.ChatRequest) (llm.ChatResponse, error) {
	return llm.ChatResponse{}, nil
}

func (p *truncatedEvolveProvider) Stream(ctx context.Context, req llm.ChatRequest) (<-chan llm.StreamChunk, error) {
	p.mu.Lock()
	step := p.calls
	p.calls++
	p.mu.Unlock()

	ch := make(chan llm.StreamChunk, 2)
	go func() {
		defer close(ch)
		if step == 0 {
			ch <- llm.StreamChunk{
				ToolCalls: []models.ToolCall{{ID: "tc1", Name: "read_file", Arguments: map[string]any{"path": "pkg/sample/target.go"}}},
				Stop:      "tool_calls",
				Done:      true,
			}
			return
		}
		ch <- llm.StreamChunk{Delta: "## 1. 增量数据发现的问题与证据\n\n（报告在此处被超时截断"}
		<-ctx.Done()
		ch <- llm.StreamChunk{Err: ctx.Err()}
	}()
	return ch, nil
}

// TestRunEvolve_AgentDeadlineKeepsPartialReportWithoutAdvancingWatermark: when
// the evolution agent's deadline kills its wrap-up report mid-generation, the
// partial report Run preserved must still reach the user (stdout + report.md
// next to the bundle), while the watermark invariant stays intact — the run
// did not finish, so the same window is re-analyzed next time.
func TestRunEvolve_AgentDeadlineKeepsPartialReportWithoutAdvancingWatermark(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("HOME", tmp)
	t.Setenv("DEEPAI_TOKEN_METRICS", "")
	t.Setenv("DEEPAI_ERROR_FILE", "")
	t.Setenv("DEEPAI_DEBUG_FILE", "")
	t.Setenv("DEEPAI_STREAM_TRACE_FILE", "")

	home := filepath.Join(tmp, ".deepai")
	if err := os.MkdirAll(filepath.Join(home, "logs"), 0o700); err != nil {
		t.Fatal(err)
	}
	cfgPath := filepath.Join(home, "config.yaml")
	if err := os.WriteFile(cfgPath, []byte("provider: anthropic\nmodel: glm-5.4\nrun_code: true\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	fakeRepo := filepath.Join(tmp, "fake-deepai")
	if err := os.MkdirAll(filepath.Join(fakeRepo, "pkg", "sample"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fakeRepo, "go.mod"), []byte("module github.com/millken/deepai\n\ngo 1.26.1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fakeRepo, "pkg", "sample", "target.go"), []byte("package sample\n\nconst Enabled = false\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	dbPath := filepath.Join(home, "deepai.db")
	db := createEvolveTestDB(t, dbPath)
	now := time.Now().UTC().Truncate(time.Second)
	sid := "20261216_090000_trunc"
	if _, err := db.Exec(`INSERT INTO sessions (id, title, model, created_at, updated_at) VALUES (?,?,?,?,?)`,
		sid, "截断测试", "glm-5.4", float64(now.Add(-10*time.Minute).Unix()), float64(now.Add(-5*time.Minute).Unix())); err != nil {
		t.Fatal(err)
	}
	insertEvolveMsg(t, db, sid, 1, "human", "test query", "[]", "", "", now.Add(-10*time.Minute))
	insertEvolveMsg(t, db, sid, 2, "ai", "test answer", "[]", "", "", now.Add(-9*time.Minute))

	statePath := filepath.Join(home, "evolve_state.json")
	outDir := filepath.Join(home, "evolve")

	var out, errOut bytes.Buffer
	err := runEvolve(context.Background(), EvolveOptions{
		RepoPath:     fakeRepo,
		StatePath:    statePath,
		OutDir:       outDir,
		DBPath:       dbPath,
		ConfigPath:   cfgPath,
		Format:       "text",
		MaxToolCalls: 1,
		Timeout:      time.Second,
		testProvider: &truncatedEvolveProvider{},
	}, &out, &errOut)
	if err == nil || !strings.Contains(err.Error(), "evolve agent failed") {
		t.Fatalf("runEvolve error = %v, want the agent's deadline error surfaced", err)
	}
	if _, statErr := os.Stat(statePath); !os.IsNotExist(statErr) {
		t.Fatalf("a failed agent run must not advance the watermark: stat err = %v", statErr)
	}

	entries, err := os.ReadDir(outDir)
	if err != nil || len(entries) != 1 {
		t.Fatalf("bundle dirs = %v, %v; want exactly one", entries, err)
	}
	report, err := os.ReadFile(filepath.Join(outDir, entries[0].Name(), "report.md"))
	if err != nil {
		t.Fatalf("the partial report must be persisted next to the bundle: %v", err)
	}
	if !strings.Contains(string(report), "（报告在此处被超时截断") {
		t.Fatalf("report.md = %q, want the truncated report text", report)
	}
	if !strings.Contains(out.String(), "报告不完整") {
		t.Fatalf("stdout must flag the report as incomplete, got:\n%s", out.String())
	}
}
