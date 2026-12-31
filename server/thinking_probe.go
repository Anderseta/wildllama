package server

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/thinking"
	"github.com/ollama/ollama/types/model"
)

const thinkingProbeSchema = "thinking-v1"

var (
	thinkingProbeGate   = make(chan struct{}, 1)
	thinkingProbeRecent thinkingProbeCache
)

// Probe paths include the store, schema and exact template digest. Keep nil
// results too: rotating between models must not keep spawning a failed helper.
type thinkingProbeCache struct {
	sync.Mutex
	entries [32]struct {
		path   string
		result *model.Thinking
	}
	next int
}

func (c *thinkingProbeCache) lookup(path string) (*model.Thinking, bool) {
	c.Lock()
	defer c.Unlock()
	for i := range c.entries {
		if c.entries[i].path == "" {
			break
		}
		if c.entries[i].path == path {
			return c.entries[i].result, true
		}
	}
	return nil, false
}

// Stored values are immutable. A slow disk read never replaces a newer probe.
func (c *thinkingProbeCache) put(path string, controls *model.Thinking, replace bool) *model.Thinking {
	c.Lock()
	defer c.Unlock()
	for i := range c.entries {
		if c.entries[i].path == path {
			if replace {
				c.entries[i].result = controls
			}
			return c.entries[i].result
		}
	}
	c.entries[c.next].path, c.entries[c.next].result = path, controls
	c.next = (c.next + 1) % len(c.entries)
	return controls
}

func (m *Model) nativeThinkingSource() string {
	if m.Config.RemoteHost != "" || !m.HasChatTemplate || usesOllamaRenderedChat(m) || resolveRendererName(m) != "" || shouldUseHarmony(m) {
		return ""
	}
	return m.metadata.String("tokenizer.chat_template")
}

func canProbeThinking(source string) bool {
	return len(source) <= 1<<20 && (strings.Contains(source, "reasoning_effort") || strings.Contains(source, "reasoning_strength") ||
		strings.Contains(source, "enable_thinking")) && thinking.TemplateSupportsThinking(source)
}

func hasNamedThinking(controls *model.Thinking) bool {
	return controls.Valid() && slices.ContainsFunc(controls.Values, func(v any) bool {
		_, ok := v.(string)
		return ok
	})
}

func thinkingProbePath(source string) string {
	return filepath.Join(ggufMetadataDir(), thinkingProbeSchema, fmt.Sprintf("%x.json", sha256.Sum256([]byte(source))))
}

func loadThinkingProbe(path string) (*model.Thinking, bool) {
	if result, ok := thinkingProbeRecent.lookup(path); ok {
		return result.Clone(), true
	}
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() > 4096 {
		return nil, false
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, 4097))
	if err != nil || len(data) > 4096 {
		return nil, false
	}
	var controls *model.Thinking
	if json.Unmarshal(data, &controls) != nil || (controls != nil && !controls.Valid()) {
		return nil, false
	}
	return thinkingProbeRecent.put(path, controls, false).Clone(), true
}

func rememberThinkingProbe(path string, controls *model.Thinking) {
	thinkingProbeRecent.put(path, controls.Clone(), true)
}

func saveThinkingProbe(path string, controls *model.Thinking) {
	rememberThinkingProbe(path, controls)
	data, err := json.Marshal(controls)
	if err != nil {
		return
	}
	dir := filepath.Dir(path)
	if os.MkdirAll(dir, 0o755) != nil {
		return
	}
	file, err := os.CreateTemp(dir, ".probe-*")
	if err != nil {
		return
	}
	defer os.Remove(file.Name())
	_, writeErr := file.Write(data)
	closeErr := file.Close()
	if writeErr == nil && closeErr == nil {
		_ = os.Rename(file.Name(), path)
	}
}

var probeEfforts = []string{"minimal", "low", "medium", "high", "xhigh", "max", "ultra"}

func thinkingProbeAttempts(source string) []llm.TemplateProbeAttempt {
	attempts := []llm.TemplateProbeAttempt{
		{Thinking: true},
		{Thinking: false},
		{Thinking: true, Effort: "wildllama-undeclared-a"},
		{Thinking: true, Effort: "wildllama-undeclared-b"},
	}
	for _, effort := range probeEfforts {
		if strings.Contains(source, "'"+effort+"'") || strings.Contains(source, `"`+effort+`"`) {
			attempts = append(attempts, llm.TemplateProbeAttempt{Thinking: true, Effort: effort})
		}
	}
	return attempts
}

func probeThinkingControls(attempts []llm.TemplateProbeAttempt, results []llm.TemplateProbeResult) *model.Thinking {
	on, off := results[0], results[1]
	if on.Rejected || on.Prompt == "" {
		return nil
	}
	controls := &model.Thinking{}
	if !off.Rejected && off.Prompt != "" && off.Prompt != on.Prompt {
		controls.Values = append(controls.Values, false)
	}
	// If unknown levels change the rendered prompt differently, a template may
	// just echo arbitrary input. Distinct named results would not prove support.
	if results[2] == results[3] {
		for i, attempt := range attempts[4:] {
			result := results[i+4]
			if result.Rejected || result.Prompt == "" || result.Prompt == off.Prompt {
				continue
			}
			if result == results[2] && (result != on || !strings.Contains(result.Prompt, "Reasoning effort is set to "+attempt.Effort+".")) {
				continue
			}
			alreadySeen := false
			for _, previous := range results[4 : i+4] {
				if previous == result {
					alreadySeen = true
					break
				}
			}
			if alreadySeen {
				continue
			}
			controls.Values = append(controls.Values, attempt.Effort)
			if result == on {
				controls.Default = attempt.Effort
			}
		}
	}
	if controls.Default == nil && len(controls.Values) > 0 {
		controls.Values = append(controls.Values, true)
		controls.Default = true
	}
	if !controls.Valid() {
		return nil
	}
	return controls
}

// A download or the first metadata read runs the probe. Later requests only
// read the result, so serving a chat never spawns a template analysis process.
func analyzeNativeThinking(ctx context.Context, m *Model, available []model.Capability, report func(api.ThinkingProgress)) {
	if ctx.Err() != nil || !slices.Contains(available, model.CapabilityThinking) {
		return
	}
	source := m.nativeThinkingSource()
	if !canProbeThinking(source) {
		return
	}
	static := m.nativeThinkingControls(source)
	if hasNamedThinking(static) {
		return
	}
	path := thinkingProbePath(source)
	if _, ok := loadThinkingProbe(path); ok {
		return
	}
	parent := ctx
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	attempts := thinkingProbeAttempts(source)
	send := func(state string, checked int, controls *model.Thinking) {
		if report != nil && parent.Err() == nil {
			report(api.ThinkingProgress{State: state, Checked: checked, Total: len(attempts), Controls: controls})
		}
	}
	select {
	case thinkingProbeGate <- struct{}{}:
		defer func() { <-thinkingProbeGate }()
	case <-ctx.Done():
		send("unavailable", 0, nil)
		return
	}
	if _, ok := loadThinkingProbe(path); ok {
		return
	}
	send("checking", 0, nil)
	if ctx.Err() != nil {
		send("unavailable", 0, nil)
		return
	}
	results, err := llm.ProbeChatTemplate(ctx, source, attempts, func(n int) { send("checking", n, nil) })
	// A disconnected downloader says nothing about the template. Leave the
	// next lookup free to retry instead of remembering a failed probe.
	if ctx.Err() != nil {
		// A busy queue may leave the helper only a fraction of its budget.
		// Don't remember that timeout as a property of this model.
		send("unavailable", 0, nil)
		return
	}
	if err != nil {
		// Retry on the next daemon start without repeatedly spawning a failed
		// helper from every metadata lookup in the current session.
		rememberThinkingProbe(path, nil)
		send("unavailable", 0, nil)
		return
	}
	controls := probeThinkingControls(attempts, results)
	saveThinkingProbe(path, controls)
	send("complete", len(attempts), m.Thinking())
}

func reportDownloadedThinking(ctx context.Context, name model.Name, runner string, emit func(api.ProgressResponse)) {
	if ctx.Err() != nil {
		return
	}
	m, err := GetModelForRunner(name.LocalName().String(), runner)
	if err != nil || ctx.Err() != nil {
		return
	}
	available := m.publicCapabilities()
	if !slices.Contains(available, model.CapabilityCompletion) {
		return
	}
	reported := false
	report := func(progress api.ThinkingProgress) {
		reported = true
		status := fmt.Sprintf("checking reasoning controls (%d/%d)", progress.Checked, progress.Total)
		switch progress.State {
		case "complete":
			status = "reasoning check completed"
		case "unavailable":
			status = "reasoning check unavailable"
		}
		emit(api.ProgressResponse{Status: status, Thinking: &progress})
	}
	analyzeNativeThinking(ctx, m, available, report)
	if !reported && ctx.Err() == nil {
		report(api.ThinkingProgress{State: "complete", Checked: 1, Total: 1, Controls: m.thinkingWithCapabilities(available)})
	}
}
