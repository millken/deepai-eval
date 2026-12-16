package evalcmd

import (
	"bytes"
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/millken/deepai/pkg/agent"
	"github.com/millken/deepai/pkg/config"
	"github.com/millken/deepai/pkg/llm"
	"github.com/millken/deepai/pkg/models"
	"github.com/millken/deepai/pkg/runcode"
	"github.com/millken/deepai/pkg/tools"
	"github.com/millken/deepai/pkg/tools/builtin"
	"github.com/spf13/cobra"
)

const (
	defaultEvolveLookback     = 7 * 24 * time.Hour
	defaultEvolveMaxToolCalls = 50
	defaultEvolveTimeout      = 60 * time.Minute
	maxIncrementalReadBytes   = 16 << 20
	calibratedBytesPerToken   = 3.3
)

// EvolveOptions configures an incremental AI-driven self-evolution run.
type EvolveOptions struct {
	RepoPath     string
	StatePath    string
	OutDir       string
	DBPath       string
	ConfigPath   string
	Since        string
	Model        string
	Format       string
	MaxToolCalls int
	Timeout      time.Duration
	Reset        bool
	CollectOnly  bool
	DryRun       bool
	ForceAgent   bool
	testProvider llm.LLMProvider
}

// EvolveState persists incremental watermarks across evolve invocations.
type EvolveState struct {
	LastRunAt   time.Time        `json:"last_run_at"`
	SessionSeqs map[string]int   `json:"session_seqs,omitempty"`
	FileOffsets map[string]int64 `json:"file_offsets,omitempty"`
}

// SessionSummaryStat records objective factual telemetry for one session.
type SessionSummaryStat struct {
	ID              string         `json:"id"`
	Title           string         `json:"title"`
	Model           string         `json:"model"`
	Effort          string         `json:"effort,omitempty"`
	CWD             string         `json:"cwd,omitempty"`
	Messages        int            `json:"messages"`
	NewMessages     int            `json:"new_messages"`
	HumanTurns      int            `json:"human_turns"`
	AISteps         int            `json:"ai_steps"`
	ToolCalls       int            `json:"tool_calls"`
	FailedTools     int            `json:"failed_tools,omitempty"`
	ToolBreakdown   map[string]int `json:"tool_breakdown,omitempty"`
	Compactions     int            `json:"compactions"`
	TranscriptBytes int            `json:"transcript_bytes"`
	PeakInputTokens int            `json:"peak_input_tokens"`
	MaxStepOutTok   int            `json:"max_step_output_tokens,omitempty"`
	CacheReadTokens int            `json:"cache_read_tokens,omitempty"`
	ActiveSeconds   float64        `json:"active_seconds"`
	IdleSeconds     float64        `json:"idle_seconds"`
	LLMSeconds      float64        `json:"llm_seconds"`
	ToolSeconds     float64        `json:"tool_seconds"`
	MaxLLMStepSec   float64        `json:"max_llm_step_seconds"`
}

// MetricsSummary aggregates raw incremental JSONL token and tool records.
type MetricsSummary struct {
	FilesRead         []string       `json:"files_read,omitempty"`
	TurnRecords       int            `json:"turn_records"`
	ToolRecords       int            `json:"tool_records"`
	PeakInputTokens   int            `json:"peak_input_tokens"`
	TotalInputTokens  int64          `json:"total_input_tokens,omitempty"`
	TotalCacheTokens  int64          `json:"total_cache_read_tokens,omitempty"`
	AvgToolFraction   float64        `json:"avg_tool_fraction"`
	OffloadedResults  int            `json:"offloaded_results"`
	FailedToolCalls   int            `json:"failed_tool_calls"`
	RunCodeRuns       int            `json:"run_code_runs"`
	RunCodeSavedBytes int64          `json:"run_code_saved_bytes"`
	RunCodeOutcomes   map[string]int `json:"run_code_outcomes,omitempty"`
	ToolCounts        map[string]int `json:"tool_counts,omitempty"`
}

// LogEntryGroup summarizes incremental Warn/Error log or SSE stream-trace events.
type LogEntryGroup struct {
	Source    string `json:"source"`
	Level     string `json:"level"`
	Signature string `json:"signature"`
	Count     int    `json:"count"`
	Sample    string `json:"sample"`
}

// ConfigSnapshot captures current runtime configuration for the AI analyzer.
type ConfigSnapshot struct {
	Model                  string `json:"model"`
	ContextWindow          int    `json:"context_window"`
	KeepFullTurns          int    `json:"keep_full_turns"`
	TokenAging             bool   `json:"token_aging"`
	TokenMetrics           string `json:"token_metrics,omitempty"`
	RunCode                bool   `json:"run_code"`
	ToolSearch             bool   `json:"tool_search"`
	ReasoningEffort        string `json:"reasoning_effort,omitempty"`
	SessionSummaryDisabled bool   `json:"session_summary_disabled"`
}

// EvolveBundle holds the objective incremental data handed to the AI Evolution Agent.
type EvolveBundle struct {
	GeneratedAt time.Time            `json:"generated_at"`
	Since       time.Time            `json:"since"`
	FirstRun    bool                 `json:"first_run"`
	Config      ConfigSnapshot       `json:"config"`
	Sessions    []SessionSummaryStat `json:"sessions"`
	Metrics     MetricsSummary       `json:"metrics"`
	Logs        []LogEntryGroup      `json:"logs,omitempty"`
	BundleDir   string               `json:"bundle_dir,omitempty"`
	AgentRan    bool                 `json:"agent_ran"`
	AgentOutput string               `json:"agent_output,omitempty"`
}

func (b EvolveBundle) hasIncrementalData() bool {
	return len(b.Sessions) > 0 || b.Metrics.TurnRecords > 0 || b.Metrics.ToolRecords > 0 || len(b.Logs) > 0
}

type rawIncrementalSlices struct {
	sessions   []parsedSession
	metricRows []string
	logRows    []string
}

func addEvolve(topLevel *cobra.Command) {
	var opts EvolveOptions
	var timeoutStr string

	cmd := &cobra.Command{
		Use:   "evolve",
		Short: "Collect incremental sessions/metrics/logs and let an AI Agent analyze and evolve deepai",
		Long: `Incrementally collect all sessions, token metrics, and warning/error logs
produced since the previous evolve watermark, materialize a structured telemetry
bundle on disk, and launch an AI Evolution Agent against the deepai repository.

Go only performs lossless incremental slicing and factual indexing; the AI Agent
itself inspects the session trajectories, metrics, logs, and deepai source code
to diagnose root causes (e.g. why run_code was bypassed or failed, why auto-
compaction or token aging never triggered, why certain turns took a long time)
and implements verified code fixes and unit tests.`,
		Example: `  deepai-eval evolve
  deepai-eval evolve --repo /Users/millken/github.com/millken/deepai
  deepai-eval evolve --collect-only --dry-run`,
		RunE: func(cmd *cobra.Command, args []string) error {
			if opts.Format != "text" && opts.Format != "json" {
				return fmt.Errorf("--format must be 'text' or 'json', got %q", opts.Format)
			}
			d, err := parseEvalTimeout(timeoutStr)
			if err != nil {
				return err
			}
			opts.Timeout = d
			return runEvolve(cmd.Context(), opts, cmd.OutOrStdout(), cmd.ErrOrStderr())
		},
	}

	cmd.Flags().StringVar(&opts.RepoPath, "repo", "", "Path to deepai source repository (auto-detected if omitted)")
	cmd.Flags().StringVar(&opts.Since, "since", "", "Override incremental watermark with a lookback window (e.g. 24h, 7d)")
	cmd.Flags().BoolVar(&opts.Reset, "reset", false, "Ignore saved watermark and scan fresh 7d baseline")
	cmd.Flags().BoolVar(&opts.CollectOnly, "collect-only", false, "Only collect incremental telemetry overview without running the AI Agent or advancing the watermark")
	cmd.Flags().BoolVar(&opts.DryRun, "dry-run", false, "Preview incremental telemetry overview with zero disk writes")
	cmd.Flags().BoolVar(&opts.ForceAgent, "force-agent", false, "Launch the AI Agent even when there is no new incremental data")
	cmd.Flags().StringVar(&opts.Model, "model", "", "Override model alias for the AI Evolution Agent")
	cmd.Flags().IntVar(&opts.MaxToolCalls, "max-tool-calls", defaultEvolveMaxToolCalls, "Max tool calls for the AI Evolution Agent")
	cmd.Flags().StringVar(&timeoutStr, "timeout", defaultEvolveTimeout.String(), "Wall-clock timeout for the AI Evolution Agent")
	cmd.Flags().StringVar(&opts.Format, "format", "text", "Output format: text or json")
	cmd.Flags().StringVar(&opts.OutDir, "out", "", "Directory for evolve bundles (default ~/.deepai/evolve)")
	cmd.Flags().StringVar(&opts.StatePath, "state", "", "Path to evolve watermark state file (default ~/.deepai/evolve_state.json)")

	topLevel.AddCommand(cmd)
}

func runEvolve(ctx context.Context, opts EvolveOptions, stdout, stderr io.Writer) error {
	now := time.Now()
	home := Home()
	if opts.StatePath == "" {
		opts.StatePath = filepath.Join(home, "evolve_state.json")
	}
	if opts.OutDir == "" {
		opts.OutDir = filepath.Join(home, "evolve")
	}
	if opts.DBPath == "" {
		opts.DBPath = DBFile()
	}
	if opts.ConfigPath == "" {
		opts.ConfigPath = ConfigFile()
	}
	for _, ptr := range []*string{&opts.StatePath, &opts.OutDir, &opts.DBPath, &opts.ConfigPath} {
		if *ptr != "" {
			if abs, err := filepath.Abs(*ptr); err == nil {
				*ptr = abs
			}
		}
	}

	cfg, err := LoadConfig(opts.ConfigPath)
	if err != nil {
		return err
	}
	config.ApplyTokenEfficiencyEnv(cfg)

	prevState, stateExisted, err := loadEvolveState(opts.StatePath)
	if err != nil {
		return err
	}

	since := prevState.LastRunAt
	firstRun := !stateExisted || opts.Reset || since.IsZero()
	useCursors := !firstRun && opts.Since == ""
	if opts.Since != "" {
		win, err := parseSince(opts.Since)
		if err != nil {
			return err
		}
		since = now.Add(-win)
	} else if firstRun {
		since = now.Add(-defaultEvolveLookback)
	}

	var activeCursors EvolveState
	if useCursors {
		activeCursors = prevState
	}

	bundle, rawSlices, nextState, err := collectEvolveBundle(now, since, firstRun, cfg, opts.DBPath, home, activeCursors, prevState)
	if err != nil {
		return err
	}

	shouldRunAgent := !opts.CollectOnly && !opts.DryRun && (bundle.hasIncrementalData() || opts.ForceAgent)

	if !opts.DryRun && (bundle.hasIncrementalData() || shouldRunAgent) {
		bundleDir := filepath.Join(opts.OutDir, now.Format("20060102_150405"))
		if err := writeEvolveBundleFiles(bundleDir, bundle, rawSlices); err != nil {
			return fmt.Errorf("write evolve bundle: %w", err)
		}
		bundle.BundleDir = bundleDir
	}

	if opts.Format == "text" {
		fmt.Fprint(stdout, formatEvolveOverviewMarkdown(bundle))
		if bundle.BundleDir != "" {
			fmt.Fprintf(stdout, "\n增量数据包已落盘: %s\n", bundle.BundleDir)
		}
	}

	if shouldRunAgent {
		repoRoot, err := resolveDeepaiRepo(opts.RepoPath)
		if err != nil {
			return err
		}
		report, err := runEvolveAgent(ctx, cfg, opts, repoRoot, bundle, stdout, stderr)
		if report != "" && bundle.BundleDir != "" {
			_ = os.WriteFile(filepath.Join(bundle.BundleDir, "report.md"), []byte(report+"\n"), 0o600)
		}
		if err != nil {
			return err
		}
		bundle.AgentRan = true
		bundle.AgentOutput = report
		if bundle.BundleDir != "" {
			_ = writeOverviewJSON(bundle.BundleDir, bundle)
		}
	} else if opts.Format == "text" && !opts.CollectOnly && !opts.DryRun && !bundle.hasIncrementalData() {
		fmt.Fprintln(stdout, "\n自上次进化水位线以来无新增会话、指标或日志数据，跳过 AI 分析。")
	}

	if opts.Format == "json" {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(bundle); err != nil {
			return err
		}
	}

	// Only advance watermark when the AI run finished (or when window was empty) and neither --dry-run nor --collect-only was set.
	if !opts.DryRun && !opts.CollectOnly {
		if err := saveEvolveState(opts.StatePath, nextState); err != nil {
			return err
		}
	}
	return nil
}

func loadEvolveState(path string) (EvolveState, bool, error) {
	st := EvolveState{
		SessionSeqs: map[string]int{},
		FileOffsets: map[string]int64{},
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return st, false, nil
		}
		return st, false, fmt.Errorf("read evolve state %s: %w", path, err)
	}
	if err := json.Unmarshal(data, &st); err != nil {
		return st, false, fmt.Errorf("parse evolve state %s: %w", path, err)
	}
	if st.SessionSeqs == nil {
		st.SessionSeqs = map[string]int{}
	}
	if st.FileOffsets == nil {
		st.FileOffsets = map[string]int64{}
	}
	return st, true, nil
}

func saveEvolveState(path string, st EvolveState) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return fmt.Errorf("mkdir state dir: %w", err)
	}
	data, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".evolve-state-*")
	if err != nil {
		return err
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if _, err := f.Write(append(data, '\n')); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// readIncrementalLines tails complete newline-terminated lines from prevOffset,
// resetting to 0 when a file has shrunk (rotation/truncation). Leaving any
// incomplete trailing bytes unconsumed prevents tearing a concurrent write.
func readIncrementalLines(path string, prevOffset int64) ([]string, int64, error) {
	info, err := os.Stat(path)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, 0, nil
		}
		return nil, prevOffset, err
	}
	size := info.Size()
	offset := prevOffset
	if offset < 0 || size < offset {
		offset = 0
	}
	if size == offset {
		return nil, offset, nil
	}
	if size-offset > maxIncrementalReadBytes {
		offset = size - maxIncrementalReadBytes
	}

	f, err := os.Open(path)
	if err != nil {
		return nil, prevOffset, err
	}
	defer f.Close()

	if _, err := f.Seek(offset, io.SeekStart); err != nil {
		return nil, prevOffset, err
	}
	buf, err := io.ReadAll(io.LimitReader(f, size-offset))
	if err != nil {
		return nil, prevOffset, err
	}
	lastNL := bytes.LastIndexByte(buf, '\n')
	if lastNL < 0 {
		return nil, offset, nil
	}
	consumed := buf[:lastNL]
	newOffset := offset + int64(lastNL+1)

	var lines []string
	for line := range strings.SplitSeq(string(consumed), "\n") {
		line = strings.TrimSpace(line)
		if line != "" {
			lines = append(lines, line)
		}
	}
	return lines, newOffset, nil
}

type parsedSession struct {
	id         string
	title      string
	model      string
	effort     string
	cwd        string
	createdAt  time.Time
	updatedAt  time.Time
	maxSeq     int
	prevSeq    int
	liveLocked bool
	messages   []parsedMessage
}

type parsedMessage struct {
	seq          int
	role         string
	content      string
	createdAt    time.Time
	toolCalls    []parsedToolCall
	toolResult   *parsedToolResult
	metadata     map[string]string
	inputTokens  int
	outputTokens int
	cacheTokens  int
	totalBytes   int
}

type parsedToolCall struct {
	ID        string         `json:"id"`
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

type parsedToolResult struct {
	CallID   string         `json:"call_id"`
	ToolName string         `json:"tool_name"`
	Status   string         `json:"status"`
	Content  string         `json:"content"`
	Error    string         `json:"error"`
	Duration time.Duration  `json:"duration"`
	Data     map[string]any `json:"data"`
}

func collectEvolveBundle(now, since time.Time, firstRun bool, cfg Config, dbPath, home string, activeCursors, prevState EvolveState) (EvolveBundle, rawIncrementalSlices, EvolveState, error) {
	nextState := EvolveState{
		LastRunAt:   now.UTC(),
		SessionSeqs: maps.Clone(prevState.SessionSeqs),
		FileOffsets: maps.Clone(prevState.FileOffsets),
	}
	if nextState.SessionSeqs == nil {
		nextState.SessionSeqs = map[string]int{}
	}
	if nextState.FileOffsets == nil {
		nextState.FileOffsets = map[string]int64{}
	}

	snap := snapshotConfig(cfg)
	sessions, err := loadIncrementalSessions(dbPath, now, since, activeCursors.SessionSeqs, nextState.SessionSeqs)
	if err != nil {
		return EvolveBundle{}, rawIncrementalSlices{}, nextState, err
	}

	metricsSum, sessionMetricPeaks, metricRows := collectIncrementalMetrics(cfg, since, activeCursors.FileOffsets, nextState.FileOffsets)
	logGroups, logRows := collectIncrementalLogs(home, since, activeCursors.FileOffsets, nextState.FileOffsets)

	stats := make([]SessionSummaryStat, 0, len(sessions))
	for i := range sessions {
		st := summarizeParsedSession(cfg, &sessions[i], sessionMetricPeaks[sessions[i].id])
		stats = append(stats, st)
	}

	bundle := EvolveBundle{
		GeneratedAt: now.UTC(),
		Since:       since.UTC(),
		FirstRun:    firstRun,
		Config:      snap,
		Sessions:    stats,
		Metrics:     metricsSum,
		Logs:        logGroups,
	}
	slicesData := rawIncrementalSlices{
		sessions:   sessions,
		metricRows: metricRows,
		logRows:    logRows,
	}
	return bundle, slicesData, nextState, nil
}

func snapshotConfig(cfg Config) ConfigSnapshot {
	cw := cfg.ContextWindow
	if cw <= 0 {
		cw = 192000
	}
	return ConfigSnapshot{
		Model:                  cfg.Model,
		ContextWindow:          cw,
		KeepFullTurns:          agent.ResolveKeepFullTurns(cfg.SessionKeepTurns),
		TokenAging:             cfg.TokenAging || os.Getenv("DEEPAI_TOKEN_AGING") == "1",
		TokenMetrics:           resolveMetricsPath(cfg),
		RunCode:                cfg.RunCode || runCodeEnabled(),
		ToolSearch:             cfg.ToolSearch || os.Getenv("DEEPAI_TOOL_SEARCH") == "1",
		ReasoningEffort:        strings.TrimSpace(cfg.ReasoningEffort),
		SessionSummaryDisabled: cfg.SessionSummaryDisabled,
	}
}

func resolveMetricsPath(cfg Config) string {
	v := strings.TrimSpace(cmp.Or(os.Getenv("DEEPAI_TOKEN_METRICS"), cfg.TokenMetrics))
	switch strings.ToLower(v) {
	case "", "0", "false", "no", "off":
		return ""
	case "1", "true", "yes", "on":
		return filepath.Join(os.TempDir(), "deepai-token-metrics.jsonl")
	default:
		return v
	}
}

func resolveModelContextWindow(cfg Config, modelName string) int {
	for _, m := range cfg.Models {
		if strings.EqualFold(m.Name, modelName) || m.Model == modelName {
			if m.ContextWindow > 0 {
				return m.ContextWindow
			}
		}
	}
	if cfg.ContextWindow > 0 {
		return cfg.ContextWindow
	}
	return 192000
}

func resolveModelEffort(cfg Config, sessEffort, modelName string) string {
	if s := strings.TrimSpace(sessEffort); s != "" {
		return s
	}
	for _, m := range cfg.Models {
		if strings.EqualFold(m.Name, modelName) || m.Model == modelName {
			if e := strings.TrimSpace(m.Effort); e != "" {
				return e
			}
		}
	}
	if e := strings.TrimSpace(cfg.ReasoningEffort); e != "" {
		return e
	}
	low := strings.ToLower(modelName)
	if strings.HasPrefix(low, "glm-5.2") || strings.HasPrefix(low, "glm-5.3") || strings.HasPrefix(low, "glm-5.4") {
		return "default(max)"
	}
	return ""
}

func loadIncrementalSessions(dbPath string, now, since time.Time, prevSeqs, nextSeqs map[string]int) ([]parsedSession, error) {
	if _, err := os.Stat(dbPath); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	dsn := dbPath + "?_pragma=journal_mode(WAL)&_pragma=foreign_keys(1)&_pragma=busy_timeout(5000)"
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open session db: %w", err)
	}
	defer db.Close()

	var tbl int
	if err := db.QueryRow(`SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='sessions'`).Scan(&tbl); err != nil || tbl == 0 {
		return nil, nil
	}

	liveLocks := map[string]bool{}
	if lockRows, err := db.Query(`SELECT session_id, heartbeat_at FROM session_locks`); err == nil {
		for lockRows.Next() {
			var sid string
			var hb float64
			if lockRows.Scan(&sid, &hb) == nil && now.Sub(time.Unix(int64(hb), 0)) < 90*time.Second {
				liveLocks[sid] = true
			}
		}
		lockRows.Close()
	}

	rows, err := db.Query(`
		SELECT id, title, model, cwd, created_at, updated_at, metadata
		FROM sessions
		WHERE updated_at >= ?
		ORDER BY updated_at DESC
	`, float64(since.Unix()-1))
	if err != nil {
		return nil, fmt.Errorf("query sessions: %w", err)
	}
	var candidates []parsedSession
	for rows.Next() {
		var s parsedSession
		var createdF, updatedF float64
		var metaStr sql.NullString
		if err := rows.Scan(&s.id, &s.title, &s.model, &s.cwd, &createdF, &updatedF, &metaStr); err != nil {
			rows.Close()
			return nil, err
		}
		s.createdAt = timeFromUnixFloat(createdF)
		s.updatedAt = timeFromUnixFloat(updatedF)
		s.liveLocked = liveLocks[s.id]
		if metaStr.Valid && metaStr.String != "" {
			var meta map[string]string
			if json.Unmarshal([]byte(metaStr.String), &meta) == nil {
				if s.model == "" {
					s.model = meta["model"]
				}
				if s.cwd == "" {
					s.cwd = meta["cwd"]
				}
				s.effort = meta["effort"]
			}
		}
		s.prevSeq = prevSeqs[s.id]
		candidates = append(candidates, s)
	}
	rows.Close()

	var out []parsedSession
	for _, s := range candidates {
		msgs, maxSeq, err := loadParsedSessionMessages(db, s.id)
		if err != nil {
			return nil, err
		}
		if maxSeq == 0 || maxSeq <= s.prevSeq {
			continue
		}
		if s.liveLocked && len(msgs) <= 1 && msgs[0].role == string(models.RoleHuman) {
			continue
		}
		s.messages = msgs
		s.maxSeq = maxSeq
		nextSeqs[s.id] = max(nextSeqs[s.id], maxSeq)
		out = append(out, s)
	}
	return out, nil
}

func loadParsedSessionMessages(db *sql.DB, sessionID string) ([]parsedMessage, int, error) {
	rows, err := db.Query(`
		SELECT seq, role, content, tool_calls, tool_result, COALESCE(metadata, ''), created_at
		FROM messages WHERE session_id = ? ORDER BY seq ASC
	`, sessionID)
	if err != nil {
		return nil, 0, err
	}
	defer rows.Close()

	var msgs []parsedMessage
	maxSeq := 0
	for rows.Next() {
		var pm parsedMessage
		var tcJSON, trJSON, metaJSON string
		var createdF float64
		if err := rows.Scan(&pm.seq, &pm.role, &pm.content, &tcJSON, &trJSON, &metaJSON, &createdF); err != nil {
			return nil, 0, err
		}
		pm.createdAt = timeFromUnixFloat(createdF)
		pm.totalBytes = len(pm.content)
		if tcJSON != "" && tcJSON != "[]" {
			pm.totalBytes += len(tcJSON)
			_ = json.Unmarshal([]byte(tcJSON), &pm.toolCalls)
		}
		if trJSON != "" {
			var tr parsedToolResult
			if json.Unmarshal([]byte(trJSON), &tr) == nil {
				pm.toolResult = &tr
			}
		}
		if metaJSON != "" && metaJSON != "{}" {
			if json.Unmarshal([]byte(metaJSON), &pm.metadata) == nil {
				if rawUsage := pm.metadata["usage_metadata"]; rawUsage != "" {
					var u struct {
						InputTokens     int `json:"input_tokens"`
						OutputTokens    int `json:"output_tokens"`
						CacheReadTokens int `json:"cache_read_tokens"`
					}
					if json.Unmarshal([]byte(rawUsage), &u) == nil {
						pm.inputTokens = u.InputTokens
						pm.outputTokens = u.OutputTokens
						pm.cacheTokens = u.CacheReadTokens
					}
				}
			}
		}
		if pm.seq > maxSeq {
			maxSeq = pm.seq
		}
		msgs = append(msgs, pm)
	}
	return msgs, maxSeq, rows.Err()
}

func timeFromUnixFloat(ts float64) time.Time {
	sec := int64(ts)
	nsec := int64((ts - float64(sec)) * 1e9)
	return time.Unix(sec, nsec)
}

type rawMetricLine struct {
	Type            string `json:"type"`
	Timestamp       string `json:"ts"`
	SessionID       string `json:"session_id"`
	Model           string `json:"model"`
	Turn            int    `json:"turn"`
	InputTokens     int    `json:"input_tokens"`
	CacheReadTokens int    `json:"cache_read_tokens"`
	ToolName        string `json:"tool_name"`
	Status          string `json:"status"`
	ResultBytes     int    `json:"result_bytes"`
	Offloaded       bool   `json:"offloaded"`
	NestedBytes     int    `json:"nested_bytes"`
	Outcome         string `json:"rc_outcome"`
	Context         struct {
		ToolBytes  int `json:"tool_bytes"`
		TotalBytes int `json:"total_bytes"`
	} `json:"context"`
}

func collectIncrementalMetrics(cfg Config, since time.Time, prevOffsets, nextOffsets map[string]int64) (MetricsSummary, map[string]int, []string) {
	sum := MetricsSummary{
		RunCodeOutcomes: map[string]int{},
		ToolCounts:      map[string]int{},
	}
	sessionPeaks := map[string]int{}
	var keptLines []string

	var candidates []string
	if p := resolveMetricsPath(cfg); p != "" {
		candidates = append(candidates, p)
	}
	defaultTmp := filepath.Join(os.TempDir(), "deepai-token-metrics.jsonl")
	if !slices.Contains(candidates, defaultTmp) {
		candidates = append(candidates, defaultTmp)
	}

	var tfSum float64
	var tfCount int

	for _, path := range candidates {
		prev, hadCursor := prevOffsets[path]
		lines, newOff, err := readIncrementalLines(path, prev)
		if err != nil || newOff == 0 {
			continue
		}
		nextOffsets[path] = newOff
		if len(lines) == 0 {
			continue
		}
		sum.FilesRead = append(sum.FilesRead, path)
		for _, line := range lines {
			var rec rawMetricLine
			if json.Unmarshal([]byte(line), &rec) != nil {
				continue
			}
			if !hadCursor && rec.Timestamp != "" {
				if ts, err := time.Parse(time.RFC3339, rec.Timestamp); err == nil && ts.Before(since) {
					continue
				}
			}
			keptLines = append(keptLines, line)
			switch rec.Type {
			case "turn":
				sum.TurnRecords++
				sum.TotalInputTokens += int64(rec.InputTokens)
				sum.TotalCacheTokens += int64(rec.CacheReadTokens)
				if rec.InputTokens > sum.PeakInputTokens {
					sum.PeakInputTokens = rec.InputTokens
				}
				if rec.SessionID != "" && rec.InputTokens > sessionPeaks[rec.SessionID] {
					sessionPeaks[rec.SessionID] = rec.InputTokens
				}
				if rec.Context.TotalBytes > 0 {
					tfSum += float64(rec.Context.ToolBytes) / float64(rec.Context.TotalBytes)
					tfCount++
				}
			case "tool":
				sum.ToolRecords++
				sum.ToolCounts[rec.ToolName]++
				if rec.Offloaded {
					sum.OffloadedResults++
				}
				if rec.Status == "failed" {
					sum.FailedToolCalls++
				}
				if rec.ToolName == "run_code" {
					sum.RunCodeRuns++
					outcome := cmp.Or(rec.Outcome, "ok")
					sum.RunCodeOutcomes[outcome]++
					if saved := int64(rec.NestedBytes - rec.ResultBytes); saved > 0 {
						sum.RunCodeSavedBytes += saved
					}
				}
			}
		}
	}
	if tfCount > 0 {
		sum.AvgToolFraction = tfSum / float64(tfCount)
	}
	return sum, sessionPeaks, keptLines
}

func collectIncrementalLogs(home string, since time.Time, prevOffsets, nextOffsets map[string]int64) ([]LogEntryGroup, []string) {
	var paths []string
	addPath := func(p string) {
		p = strings.TrimSpace(p)
		if p != "" && !slices.Contains(paths, p) {
			paths = append(paths, p)
		}
	}
	addPath(os.Getenv("DEEPAI_ERROR_FILE"))
	if home != "" {
		addPath(filepath.Join(home, "logs", "error.log"))
	}
	addPath(os.Getenv("DEEPAI_DEBUG_FILE"))
	addPath(os.Getenv("DEEPAI_STREAM_TRACE_FILE"))

	byKey := map[string]*LogEntryGroup{}
	var order []string
	var keptLines []string

	for _, path := range paths {
		prev, hadCursor := prevOffsets[path]
		lines, newOff, err := readIncrementalLines(path, prev)
		if err != nil || newOff == 0 {
			continue
		}
		nextOffsets[path] = newOff
		base := filepath.Base(path)
		for _, line := range lines {
			level, sig, ts, keep := parseDiagnosticLogLine(line)
			if !keep {
				continue
			}
			if !hadCursor && !ts.IsZero() && ts.Before(since) {
				continue
			}
			keptLines = append(keptLines, "["+base+"] "+line)
			key := base + "|" + level + "|" + sig
			entry, ok := byKey[key]
			if !ok {
				entry = &LogEntryGroup{
					Source:    base,
					Level:     level,
					Signature: sig,
					Sample:    clipUTF8(line, 220),
				}
				byKey[key] = entry
				order = append(order, key)
			}
			entry.Count++
		}
	}

	out := make([]LogEntryGroup, 0, len(order))
	for _, k := range order {
		out = append(out, *byKey[k])
	}
	slices.SortFunc(out, func(a, b LogEntryGroup) int {
		return cmp.Compare(b.Count, a.Count)
	})
	return out, keptLines
}

func parseDiagnosticLogLine(line string) (level, sig string, ts time.Time, keep bool) {
	if strings.HasPrefix(line, "{") {
		var m map[string]any
		if json.Unmarshal([]byte(line), &m) == nil {
			if kind, _ := m["kind"].(string); kind != "" {
				if tStr, _ := m["started_at"].(string); tStr != "" {
					ts, _ = time.Parse(time.RFC3339, tStr)
				}
				if kind == "stall" {
					lastEvt, _ := m["last_event_type"].(string)
					return "WARN", "stream_trace stall (last_event=" + cmp.Or(lastEvt, "none") + ")", ts, true
				}
				endReason, _ := m["end_reason"].(string)
				if endReason != "" && endReason != "eof" {
					return "WARN", "stream_trace " + clipUTF8(endReason, 60), ts, true
				}
				return "", "", ts, false
			}
			lvl := strings.ToUpper(argString(m["level"]))
			if lvl != "WARN" && lvl != "WARNING" && lvl != "ERROR" {
				return "", "", ts, false
			}
			if tStr := argString(m["time"]); tStr != "" {
				ts, _ = time.Parse(time.RFC3339, tStr)
			}
			msg := cmp.Or(argString(m["msg"]), "log_event")
			return lvl, msg, ts, true
		}
	}

	if !strings.Contains(line, "level=WARN") && !strings.Contains(line, "level=ERROR") {
		return "", "", time.Time{}, false
	}
	level = "WARN"
	if strings.Contains(line, "level=ERROR") {
		level = "ERROR"
	}
	if tVal := extractSlogField(line, "time"); tVal != "" {
		ts, _ = time.Parse(time.RFC3339, tVal)
	}
	msg := cmp.Or(extractSlogField(line, "msg"), "unknown")
	return level, msg, ts, true
}

func extractSlogField(line, key string) string {
	prefix := key + "="
	_, rest, ok := strings.Cut(line, prefix)
	if !ok || rest == "" {
		return ""
	}
	if rest[0] == '"' {
		var unq string
		end := 1
		for end < len(rest) {
			if rest[end] == '\\' && end+1 < len(rest) {
				end += 2
				continue
			}
			if rest[end] == '"' {
				if err := json.Unmarshal([]byte(rest[:end+1]), &unq); err == nil {
					return unq
				}
				return rest[1:end]
			}
			end++
		}
	}
	val, _, _ := strings.Cut(rest, " ")
	return val
}

func summarizeParsedSession(cfg Config, s *parsedSession, metricPeak int) SessionSummaryStat {
	st := SessionSummaryStat{
		ID:            s.id,
		Title:         s.title,
		Model:         cmp.Or(s.model, cfg.Model),
		Effort:        resolveModelEffort(cfg, s.effort, cmp.Or(s.model, cfg.Model)),
		CWD:           s.cwd,
		Messages:      len(s.messages),
		ToolBreakdown: map[string]int{},
	}

	var episodeActive bool
	var lastMsgAt time.Time
	for _, m := range s.messages {
		if m.seq > s.prevSeq {
			st.NewMessages++
		}
		st.TranscriptBytes += m.totalBytes
		if m.inputTokens > st.PeakInputTokens {
			st.PeakInputTokens = m.inputTokens
		}
		st.CacheReadTokens += m.cacheTokens
		if isCompactedMessage(m) {
			st.Compactions++
		}

		isSummary := m.metadata["session_summary"] == "true"
		switch m.role {
		case string(models.RoleHuman):
			if !isSummary {
				st.HumanTurns++
				if episodeActive && !lastMsgAt.IsZero() && m.createdAt.After(lastMsgAt) {
					st.IdleSeconds += m.createdAt.Sub(lastMsgAt).Seconds()
				}
				episodeActive = true
				lastMsgAt = m.createdAt
			}
		case string(models.RoleAI):
			st.AISteps++
			if len(m.toolCalls) > 0 && m.outputTokens > st.MaxStepOutTok {
				st.MaxStepOutTok = m.outputTokens
			}
			for _, tc := range m.toolCalls {
				st.ToolCalls++
				st.ToolBreakdown[tc.Name]++
			}
			if episodeActive && !lastMsgAt.IsZero() && m.createdAt.After(lastMsgAt) {
				stepSec := m.createdAt.Sub(lastMsgAt).Seconds()
				st.ActiveSeconds += stepSec
				st.LLMSeconds += stepSec
				if stepSec > st.MaxLLMStepSec {
					st.MaxLLMStepSec = stepSec
				}
			}
			if !m.createdAt.IsZero() {
				lastMsgAt = m.createdAt
			}
		case string(models.RoleTool):
			if m.toolResult != nil && m.toolResult.Status == string(models.CallStatusFailed) {
				st.FailedTools++
			}
			if episodeActive && !lastMsgAt.IsZero() && m.createdAt.After(lastMsgAt) {
				stepSec := m.createdAt.Sub(lastMsgAt).Seconds()
				st.ActiveSeconds += stepSec
				st.ToolSeconds += stepSec
			}
			if !m.createdAt.IsZero() && m.createdAt.After(lastMsgAt) {
				lastMsgAt = m.createdAt
			}
		}
	}

	if metricPeak > st.PeakInputTokens {
		st.PeakInputTokens = metricPeak
	}
	if st.PeakInputTokens == 0 && st.TranscriptBytes > 0 {
		st.PeakInputTokens = int(float64(st.TranscriptBytes) / calibratedBytesPerToken)
	}
	return st
}

func isCompactedMessage(m parsedMessage) bool {
	if m.metadata["session_summary"] == "true" {
		return true
	}
	if strings.HasPrefix(m.content, "[tool result: ") || strings.HasPrefix(m.content, "[…trimmed to fit the context window…]") {
		return true
	}
	for _, tc := range m.toolCalls {
		if _, ok := tc.Arguments["_compacted"]; ok {
			return true
		}
	}
	return false
}

type exportedTrajectoryStep struct {
	SessionID       string             `json:"session_id"`
	Seq             int                `json:"seq"`
	IsNew           bool               `json:"is_new"`
	Role            string             `json:"role"`
	Timestamp       string             `json:"ts,omitempty"`
	DeltaSec        float64            `json:"delta_sec,omitempty"`
	InputTokens     int                `json:"input_tokens,omitempty"`
	OutputTokens    int                `json:"output_tokens,omitempty"`
	CacheReadTokens int                `json:"cache_read_tokens,omitempty"`
	Compacted       bool               `json:"compacted,omitempty"`
	ContentBytes    int                `json:"content_bytes"`
	ContentPreview  string             `json:"content_preview,omitempty"`
	ToolCalls       []exportedToolCall `json:"tool_calls,omitempty"`
	ToolResult      *exportedToolRes   `json:"tool_result,omitempty"`
}

type exportedToolCall struct {
	Name        string `json:"name"`
	ArgsPreview string `json:"args_preview,omitempty"`
}

type exportedToolRes struct {
	ToolName   string `json:"tool_name"`
	Status     string `json:"status"`
	DurationMs int64  `json:"duration_ms,omitempty"`
	Bytes      int    `json:"bytes"`
	Error      string `json:"error,omitempty"`
}

func writeEvolveBundleFiles(dir string, b EvolveBundle, raw rawIncrementalSlices) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	b.BundleDir = dir
	if err := writeOverviewJSON(dir, b); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "overview.md"), []byte(formatEvolveOverviewMarkdown(b)), 0o600); err != nil {
		return err
	}
	if err := writeSessionsTrajectoryJSONL(filepath.Join(dir, "sessions.jsonl"), raw.sessions); err != nil {
		return err
	}
	if len(raw.metricRows) > 0 {
		if err := os.WriteFile(filepath.Join(dir, "metrics.jsonl"), []byte(strings.Join(raw.metricRows, "\n")+"\n"), 0o600); err != nil {
			return err
		}
	}
	if len(raw.logRows) > 0 {
		if err := os.WriteFile(filepath.Join(dir, "logs.txt"), []byte(strings.Join(raw.logRows, "\n")+"\n"), 0o600); err != nil {
			return err
		}
	}
	return nil
}

func writeOverviewJSON(dir string, b EvolveBundle) error {
	raw, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "overview.json"), append(raw, '\n'), 0o600)
}

func writeSessionsTrajectoryJSONL(path string, sessions []parsedSession) error {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()

	enc := json.NewEncoder(f)
	for _, s := range sessions {
		var prevAt time.Time
		for _, m := range s.messages {
			var delta float64
			if !prevAt.IsZero() && m.createdAt.After(prevAt) {
				delta = float64(int(m.createdAt.Sub(prevAt).Seconds()*10)) / 10
			}
			if !m.createdAt.IsZero() {
				prevAt = m.createdAt
			}
			step := exportedTrajectoryStep{
				SessionID:       s.id,
				Seq:             m.seq,
				IsNew:           m.seq > s.prevSeq,
				Role:            m.role,
				DeltaSec:        delta,
				InputTokens:     m.inputTokens,
				OutputTokens:    m.outputTokens,
				CacheReadTokens: m.cacheTokens,
				Compacted:       isCompactedMessage(m),
				ContentBytes:    len(m.content),
				ContentPreview:  previewText(m.content, 240),
			}
			if !m.createdAt.IsZero() {
				step.Timestamp = m.createdAt.Local().Format(time.RFC3339)
			}
			for _, tc := range m.toolCalls {
				step.ToolCalls = append(step.ToolCalls, exportedToolCall{
					Name:        tc.Name,
					ArgsPreview: summarizeToolArgs(tc.Arguments),
				})
			}
			if m.toolResult != nil {
				step.ToolResult = &exportedToolRes{
					ToolName:   m.toolResult.ToolName,
					Status:     m.toolResult.Status,
					DurationMs: m.toolResult.Duration.Milliseconds(),
					Bytes:      len(m.content),
					Error:      previewText(m.toolResult.Error, 240),
				}
			}
			if err := enc.Encode(step); err != nil {
				return err
			}
		}
	}
	return nil
}

func summarizeToolArgs(args map[string]any) string {
	if len(args) == 0 {
		return ""
	}
	for _, k := range []string{"command", "path", "file_path", "pattern", "query", "code", "agent_type", "skill"} {
		if v, ok := args[k].(string); ok && strings.TrimSpace(v) != "" {
			return k + "=" + previewText(v, 160)
		}
	}
	raw, err := json.Marshal(args)
	if err != nil {
		return ""
	}
	return previewText(string(raw), 160)
}

func previewText(s string, maxBytes int) string {
	s = strings.TrimSpace(strings.ReplaceAll(s, "\n", " "))
	return clipUTF8(s, maxBytes)
}

func formatToolBreakdown(m map[string]int) string {
	if len(m) == 0 {
		return "-"
	}
	type kv struct {
		k string
		v int
	}
	items := make([]kv, 0, len(m))
	for k, v := range m {
		items = append(items, kv{k, v})
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].v != items[j].v {
			return items[i].v > items[j].v
		}
		return items[i].k < items[j].k
	})
	parts := make([]string, 0, len(items))
	for _, it := range items {
		parts = append(parts, fmt.Sprintf("%s×%d", it.k, it.v))
	}
	return strings.Join(parts, ", ")
}

func formatEvolveOverviewMarkdown(b EvolveBundle) string {
	var out strings.Builder
	mode := "增量窗口"
	if b.FirstRun {
		mode = "首次基线窗口"
	}
	fmt.Fprintf(&out, "# deepai 增量运行遥测快照\n\n")
	fmt.Fprintf(&out, "- 窗口: %s (`%s` → `%s`)\n", mode, b.Since.Local().Format("2006-01-02 15:04:05"), b.GeneratedAt.Local().Format("2006-01-02 15:04:05"))
	fmt.Fprintf(&out, "- 当前配置: `model=%s` `context_window=%d` `keep_full_turns=%d` `token_aging=%v` `run_code=%v` `tool_search=%v` `effort=%s` `summary_disabled=%v`\n",
		cmp.Or(b.Config.Model, "-"), b.Config.ContextWindow, b.Config.KeepFullTurns,
		b.Config.TokenAging, b.Config.RunCode, b.Config.ToolSearch,
		cmp.Or(b.Config.ReasoningEffort, "default"), b.Config.SessionSummaryDisabled)
	fmt.Fprintf(&out, "- 增量规模: `%d` 个活跃 session，metrics `%d` turn / `%d` tool 记录，日志/流告警簇 `%d` 个\n",
		len(b.Sessions), b.Metrics.TurnRecords, b.Metrics.ToolRecords, len(b.Logs))
	if b.BundleDir != "" {
		fmt.Fprintf(&out, "- 原始切片目录: `%s`（含逐回合轨迹 `sessions.jsonl`、增量 `metrics.jsonl` 与 `logs.txt`）\n", b.BundleDir)
	}
	out.WriteString("\n")

	if len(b.Sessions) > 0 {
		out.WriteString("## 增量 Session 客观指标\n\n")
		for _, s := range b.Sessions {
			title := cmp.Or(strings.TrimSpace(s.Title), "(无标题)")
			fmt.Fprintf(&out, "- `%s` **%s** (`model=%s`, `effort=%s`, `cwd=%s`)\n",
				s.ID, title, cmp.Or(s.Model, "-"), cmp.Or(s.Effort, "-"), cmp.Or(s.CWD, "-"))
			fmt.Fprintf(&out, "  - 步数与体积: msgs=%d (+%d new) | human_turns=%d | ai_steps=%d | tool_calls=%d (failed=%d) | compactions=%d | bytes=%dKiB | peak_in≈%dk tok | max_step_out=%d tok\n",
				s.Messages, s.NewMessages, s.HumanTurns, s.AISteps, s.ToolCalls, s.FailedTools, s.Compactions,
				s.TranscriptBytes/1024, s.PeakInputTokens/1000, s.MaxStepOutTok)
			fmt.Fprintf(&out, "  - 耗时分布: active=%.1fm (LLM=%.1fm, max_llm_step=%.0fs | tool=%.1fm) | human_idle=%.1fm\n",
				s.ActiveSeconds/60, s.LLMSeconds/60, s.MaxLLMStepSec, s.ToolSeconds/60, s.IdleSeconds/60)
			fmt.Fprintf(&out, "  - 工具分布: %s\n", formatToolBreakdown(s.ToolBreakdown))
		}
		out.WriteString("\n")
	}

	if b.Metrics.TurnRecords > 0 || b.Metrics.ToolRecords > 0 {
		cacheHitPct := 0.0
		if b.Metrics.TotalInputTokens > 0 {
			cacheHitPct = float64(b.Metrics.TotalCacheTokens) * 100 / float64(b.Metrics.TotalInputTokens)
		}
		out.WriteString("## Metrics 客观聚合\n\n")
		fmt.Fprintf(&out, "- Turns=%d | PeakInput=%d tok | CacheHit=%.1f%% | AvgToolBytesShare=%.1f%% | Offloaded=%d | FailedTools=%d\n",
			b.Metrics.TurnRecords, b.Metrics.PeakInputTokens, cacheHitPct, b.Metrics.AvgToolFraction*100, b.Metrics.OffloadedResults, b.Metrics.FailedToolCalls)
		fmt.Fprintf(&out, "- `run_code`: runs=%d | saved_out_of_context=%d KiB | outcomes=%v\n",
			b.Metrics.RunCodeRuns, b.Metrics.RunCodeSavedBytes/1024, b.Metrics.RunCodeOutcomes)
		fmt.Fprintf(&out, "- ToolCounts: %s\n\n", formatToolBreakdown(b.Metrics.ToolCounts))
	}

	if len(b.Logs) > 0 {
		out.WriteString("## 增量 Warn/Error 日志与 SSE 流异常\n\n")
		for _, lg := range b.Logs {
			fmt.Fprintf(&out, "- `[%s/%s]` `%s` ×%d — 示例: `%s`\n", lg.Source, lg.Level, lg.Signature, lg.Count, lg.Sample)
		}
		out.WriteString("\n")
	}

	return out.String()
}

func resolveDeepaiRepo(explicit string) (string, error) {
	if explicit != "" {
		abs, err := filepath.Abs(explicit)
		if err != nil {
			return "", err
		}
		if info, err := os.Stat(abs); err != nil || !info.IsDir() {
			return "", fmt.Errorf("--repo %q is not a valid directory", explicit)
		}
		return abs, nil
	}

	var candidates []string
	if wd, err := os.Getwd(); err == nil {
		candidates = append(candidates, wd, filepath.Join(wd, "..", "deepai"))
	}
	if userHome, err := os.UserHomeDir(); err == nil {
		candidates = append(candidates, filepath.Join(userHome, "github.com", "millken", "deepai"))
	}
	for _, c := range candidates {
		modPath := filepath.Join(c, "go.mod")
		data, err := os.ReadFile(modPath)
		if err == nil && strings.Contains(string(data), "module github.com/millken/deepai\n") {
			return filepath.Clean(c), nil
		}
	}
	return "", fmt.Errorf("cannot locate github.com/millken/deepai repository; pass --repo <path>")
}

const evolveAgentSystemPrompt = `你是 deepai 的自我进化工程师（Self-Evolving Harness Agent）。本命令只负责为你增量收集上次水位线以来的客观数据；**所有的异常发现、根因推理与代码修复均由你独立完成**。

你的工作流程：
1. 深度分析增量遥测数据：
   - 先审阅下方增量概览，再用 run_code（配合 read_file / grep）深入检查原始切片目录中的 sessions.jsonl、metrics.jsonl、logs.txt。
   - 主动排查但不限于以下核心维度，同时捕捉任何新型退化：
     a) 工具编排与 run_code：为什么多跳检索或批量探索没走 run_code？是否因 bash 越权执行 cat/grep/find、子代理工具集遗漏、提示词误导，或 run_code 内部报错/限额导致模型中途放弃并退回串行调用？
     b) 自动压缩、上下文老化与前缀缓存：大体积会话为什么 compactions=0 或 token_aging 未生效？缓存命中率为何偏低？结合当前 config 快照与源码追查真实门控条件。
     c) 长耗时与慢回合归因：剔除 human_idle 与正常构建耗时后，慢在单步 LLM 思考推理（如高 effort 在 tool_use 步吐出上万 token × 未压缩上下文 × 数十步串行 ReAct）、工具阻塞、重试乒乓，还是流断连超时？
     d) 工具失败簇、重复调用、子代理委派截断以及 error.log / stream_trace 中的告警。
2. 对照 deepai 源码定位机制根因：
   - 在当前工作目录（deepai 源码仓库）用 run_code / code_map / read_file 核实精确的 file:line 与调用链，不凭猜测下结论。
3. 闭环修复与测试验证（仅针对真实缺陷）：
   - 若确认存在 deepai 代码/提示词/默认门控缺陷：直接在仓库中实施最小作用域的根因修复并补齐单元测试，用 bash 执行受影响包的 gofmt -l、go vet 与 go test 确保全绿。若增量会话完全健康、无值得修改的代码问题，明确说明无需改动，切勿制造无意义的改动。
   - 若问题源于用户本地 ~/.deepai/config.yaml 配置项（如 context_window 或 effort 配置）：不要直接改写 ~/.deepai/config.yaml 或 ~/.deepai/.env，在报告中给出精确配置调整建议。
4. 安全红线：
   - 严禁执行 git commit、git push、git merge，也严禁对仓库既有未提交改动执行 git reset --hard 或 git checkout --；将通过测试的干净 diff 留在工作区供开发者审阅。
5. 输出精炼中文进化报告：按「增量数据发现的问题与证据」「源码级根因定位（附 file:line）」「已落地的代码修复与测试结果（或无需改动的理由）」「建议的配置调整」四节输出。`

func runEvolveAgent(ctx context.Context, cfg Config, opts EvolveOptions, repoRoot string, bundle EvolveBundle, stdout, stderr io.Writer) (string, error) {
	var provider llm.LLMProvider
	modelAlias := cmp.Or(opts.Model, cfg.Model, "default")
	modelName := modelAlias
	if opts.testProvider != nil {
		provider = opts.testProvider
	} else {
		modelRegistry, resolvedAlias, err := buildEvalModelRegistry(cfg, opts.Model)
		if err != nil {
			return "", err
		}
		modelAlias = resolvedAlias
		provider, modelName, err = modelRegistry.ProviderFor(modelAlias)
		if err != nil {
			return "", fmt.Errorf("resolve model %q: %w", modelAlias, err)
		}
	}

	// Builtin file/bash tools resolve relative paths against process cwd.
	if origWD, wdErr := os.Getwd(); wdErr == nil {
		if err := os.Chdir(repoRoot); err != nil {
			return "", fmt.Errorf("chdir repo %s: %w", repoRoot, err)
		}
		defer func() { _ = os.Chdir(origWD) }()
	}

	toolReg := tools.NewRegistry()
	mustRegisterTool(toolReg, builtin.BashTool())
	mustRegisterTool(toolReg, runcode.RunCodeTool())
	mustRegisterTool(toolReg, builtin.TodoWriteTool())
	for _, t := range builtin.FileTools() {
		mustRegisterTool(toolReg, t)
	}

	sysPrompt := evolveAgentSystemPrompt
	for _, p := range []string{
		config.GlobalInstructions(),
		config.ProjectInstructions(repoRoot),
	} {
		if data, err := os.ReadFile(p); err == nil {
			if s := strings.TrimSpace(string(data)); s != "" {
				sysPrompt += "\n\n" + s
			}
		}
	}

	cw := resolveModelContextWindow(cfg, modelAlias)
	maxToolCalls := opts.MaxToolCalls
	if maxToolCalls <= 0 {
		maxToolCalls = defaultEvolveMaxToolCalls
	}
	evoAgent := agent.New(agent.AgentConfig{
		LLMProvider:    provider,
		Tools:          toolReg,
		Model:          modelName,
		ContextWindow:  cw,
		MaxTokens:      subagentMaxTokens(),
		MaxToolCalls:   maxToolCalls,
		RequestTimeout: opts.Timeout,
		SystemPrompt:   sysPrompt,
		WorkDir:        repoRoot,
		NonInteractive: true,
	})

	fmt.Fprintf(stderr, "\n=== 启动 AI 自我进化 Agent (model=%s, repo=%s, bundle=%s, max_tools=%d, timeout=%s) ===\n",
		modelName, repoRoot, bundle.BundleDir, maxToolCalls, opts.Timeout)

	eventsDone := make(chan struct{})
	go func() {
		defer close(eventsDone)
		for evt := range evoAgent.Events() {
			switch evt.Type {
			case agent.AgentEventToolCallStart:
				if evt.ToolEvent != nil && evt.ToolEvent.ParentID == "" {
					fmt.Fprintf(stderr, "  ⚙ %s\n", evt.ToolEvent.Name)
				}
			case agent.AgentEventToolCallEnd:
				if evt.ToolEvent != nil && evt.ToolEvent.ParentID == "" && evt.ToolEvent.Status == models.CallStatusFailed {
					fmt.Fprintf(stderr, "  ✗ %s failed: %s\n", evt.ToolEvent.Name, clipUTF8(evt.ToolEvent.Error, 120))
				}
			case agent.AgentEventError:
				if evt.Err != "" {
					fmt.Fprintf(stderr, "  ! agent error: %s\n", evt.Err)
				}
			}
		}
	}()

	prompt := fmt.Sprintf(
		"请分析以下增量运行数据（原始切片位于 `%s`，deepai 源码仓库位于 `%s`），找出深层问题并在仓库中完成根因修复与测试验证：\n\n%s",
		bundle.BundleDir, repoRoot, formatEvolveOverviewMarkdown(bundle),
	)
	res, runErr := evoAgent.Run(ctx, "evolve_"+time.Now().UTC().Format("20060102_150405"), []models.Message{{
		Role:    models.RoleHuman,
		Content: prompt,
	}})
	<-eventsDone
	out := ""
	if res != nil {
		out = strings.TrimSpace(res.FinalOutput)
	}
	if diffStat := gitDiffStat(repoRoot); diffStat != "" {
		out = strings.TrimSpace(out + "\n\n### 工作区变更统计 (`git status -sb` / `git diff --stat`)\n```text\n" + diffStat + "\n```")
	}
	if runErr != nil {
		// Run keeps a wrap-up report the deadline cut off in FinalOutput;
		// surface it (and whatever the agent already changed) for review, but
		// still return the error so the watermark is not advanced.
		if out != "" && opts.Format == "text" {
			fmt.Fprintf(stdout, "\n## AI 进化分析与修复结果（Agent 出错，报告不完整）\n\n%s\n", out)
		}
		return out, fmt.Errorf("evolve agent failed: %w", runErr)
	}
	if opts.Format == "text" {
		fmt.Fprintf(stdout, "\n## AI 进化分析与修复结果\n\n%s\n", out)
	}
	return out, nil
}

func gitDiffStat(repoRoot string) string {
	statusCmd := exec.Command("git", "status", "-sb")
	statusCmd.Dir = repoRoot
	stOut, err := statusCmd.Output()
	if err != nil {
		return ""
	}
	diffCmd := exec.Command("git", "diff", "--stat")
	diffCmd.Dir = repoRoot
	dOut, _ := diffCmd.Output()
	return strings.TrimSpace(string(stOut) + "\n" + string(dOut))
}

func clipUTF8(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	for maxBytes > 0 && !utf8.RuneStart(s[maxBytes]) {
		maxBytes--
	}
	return s[:maxBytes] + "…"
}
