package thinking

import (
	"crypto/sha256"
	"encoding/hex"
	"iter"
	"regexp"
	"slices"
	"strings"
	"sync/atomic"

	"github.com/ollama/ollama/types/model"
)

var (
	jinjaComment      = regexp.MustCompile(`(?s)\{#.*?#\}`)
	jinjaRaw          = regexp.MustCompile(`(?s)\{%[-+]?\s*raw\s*[-+]?%\}.*?\{%[-+]?\s*endraw\s*[-+]?%\}`)
	effortDefault     = regexp.MustCompile(`^set\s+([A-Za-z_][A-Za-z_0-9]*)\s*=\s*reasoning_effort\s*\|\s*default\s*\(\s*(?:'([A-Za-z0-9_-]+)'|"([A-Za-z0-9_-]+)")\s*\)\s*$`)
	effortOverride    = regexp.MustCompile(`^set\s+reasoning_effort\s*=`)
	jinjaAssignment   = regexp.MustCompile(`^set\s+([A-Za-z_][A-Za-z_0-9]*)\s*=`)
	thinkingDefault   = regexp.MustCompile(`^set\s+enable_thinking\s*=\s*enable_thinking\s*\|\s*default\s*\(\s*(?:true|false)\s*\)\s*$`)
	effortAllowed     = regexp.MustCompile(`^(?:if|elif)\s+([A-Za-z_][A-Za-z_0-9]*)\s+not\s+in\s*(\([^)]*\)|\[[^\]]*\])\s*$`)
	effortCondition   = regexp.MustCompile(`^(?:if|elif)\s+([A-Za-z_][A-Za-z_0-9]*)\s*==\s*(?:'([A-Za-z0-9_-]+)'|"([A-Za-z0-9_-]+)")\s*$`)
	thinkingCondition = regexp.MustCompile(`^(?:if|elif)\s+.*\benable_thinking\b`)
)

// Only the static analysis depends exclusively on the exact template source.
// A catalog scan or a model switch must not repeatedly run the Jinja analysis.
// Retain at most 1 MiB of exact template sources across the immutable snapshot.
// Effective settings and dynamic probes are never part of this cache.
type templateAnalysis struct {
	source   string
	controls *model.Thinking
}

const templateSourceLimit = 1 << 20

type templateAnalyses [16]*templateAnalysis

var recentAnalyses atomic.Pointer[templateAnalyses]

func (a *templateAnalyses) find(source string) *templateAnalysis {
	if a != nil {
		for _, entry := range a {
			if entry == nil || entry.source == source {
				return entry
			}
		}
	}
	return nil
}

func (a *templateAnalyses) prepend(entry *templateAnalysis) *templateAnalyses {
	next := &templateAnalyses{entry}
	if a == nil {
		return next
	}
	remaining := templateSourceLimit - len(entry.source)
	for i, old := range a[:len(a)-1] {
		if old == nil || len(old.source) > remaining {
			break
		}
		next[i+1] = old
		remaining -= len(old.source)
	}
	return next
}

// TemplateControls discovers controls explicitly declared by a native Jinja
// template. It never executes template code and does not infer effort levels from
// model names or prompt prose. Unrecognized contracts remain unknown.
//
// Named levels require a literal default, a literal validation allowlist, and a
// branch that actually uses the resolved value. This handles newer templates
// without tying support to an architecture or a particular quantization.
func TemplateControls(source string) *model.Thinking {
	if len(source) == 0 || len(source) > templateSourceLimit {
		return nil
	}
	snapshot := recentAnalyses.Load()
	if prev := snapshot.find(source); prev != nil {
		return prev.controls.Clone()
	}
	// A template can be a substring of a much larger metadata buffer.
	owned := strings.Clone(source)
	controls := parseTemplateControls(owned)
	entry := &templateAnalysis{source: owned, controls: controls}
	for !recentAnalyses.CompareAndSwap(snapshot, snapshot.prepend(entry)) {
		snapshot = recentAnalyses.Load()
		if snapshot.find(source) != nil {
			break
		}
	}
	return controls.Clone()
}

func parseTemplateControls(source string) *model.Thinking {
	// DavidAU's Qwen4 Turbo Brilliance wrapper saves and restores the API
	// effort around its prompt presets. A user tag may still override it.
	// Pin the reviewed template instead of trusting its marker or model name:
	// other wrappers can assign the same variables and ignore the API input.
	if strings.Contains(source, "set hold_reasoning_effort_DAU = reasoning_effort") {
		const reviewed = "b07a499bb7903def97ef4a90aedc1f0e7f5f93c8d51422261862ebb4fea96653"
		digest := sha256.Sum256([]byte(source))
		if hex.EncodeToString(digest[:]) == reviewed {
			return qwen4Thinking()
		}
	}
	if strings.Contains(source, "{#") {
		source = jinjaComment.ReplaceAllString(source, "")
	}
	if strings.Contains(source, "endraw") {
		source = jinjaRaw.ReplaceAllString(source, "")
	}
	hasEffort := strings.Contains(source, "reasoning_effort")
	if !hasEffort && !strings.Contains(source, "enable_thinking") {
		return nil
	}
	if !TemplateSupportsThinking(source) {
		return nil
	}
	// Inkling encodes effort in a dedicated message using its published
	// numeric lookup table. The minimum is an effort level, not a true off switch.
	if strings.Contains(source, `set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}`) &&
		strings.Contains(source, "reasoning_effort is not none else 0.9") &&
		strings.Contains(source, "set num = effort_map[key]") &&
		strings.Contains(source, "<|message_system|><|content_text|>Thinking effort level:") {
		return &model.Thinking{Values: []any{"none", "minimal", "low", "medium", "high", "xhigh", "max"}, Default: "high"}
	}
	if hasEffort {
		if qwen4 := qwen4EffortControls(source); qwen4 != nil {
			return qwen4
		}
	}
	toggle := false
	for statement := range jinjaStatements(source) {
		if !strings.Contains(statement, "enable_thinking") {
			continue
		}
		code := strings.TrimSpace(statement)
		if match := jinjaAssignment.FindStringSubmatch(code); match != nil && match[1] == "enable_thinking" && !thinkingDefault.MatchString(code) {
			return nil // A fixed or computed override need not honor the caller.
		}
		if thinkingCondition.MatchString(statement) {
			toggle = true
		}
	}
	if hasEffort {
		if named := templateEffortControls(source); named != nil {
			if toggle {
				named.Values = append([]any{false}, named.Values...)
			}
			return named
		}
	}
	if toggle {
		// Native thinking-capable models historically receive think:true on
		// omission at the serving boundary, even if Jinja has a different default.
		return &model.Thinking{Values: []any{false, true}, Default: true}
	}
	return nil
}

// Qwen4 uses a nullable input and resolves it separately for each value of
// enable_thinking. Match the published contract instead of guessing from the model name.
func qwen4EffortControls(source string) *model.Thinking {
	if !strings.Contains(source, "'Reasoning effort is set to ' + effort") {
		return nil
	}
	var toggle, input, guard, enabled, disabled int
	for code := range jinjaStatements(source) {
		switch code {
		case "set enable_thinking = enable_thinking | default(none)":
			toggle++
		case "set reasoning_effort = reasoning_effort | default(none)":
			input++
		case "if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off')":
			guard++
		case "set effort = reasoning_effort if reasoning_effort is not none else 'high'":
			enabled++
		case "set effort = 'off'":
			disabled++
		default:
			if m := jinjaAssignment.FindStringSubmatch(code); m != nil &&
				(m[1] == "effort" || m[1] == "reasoning_effort" || m[1] == "enable_thinking") {
				return nil
			}
		}
	}
	if toggle != 1 || input != 1 || guard != 1 || enabled != 2 || disabled != 1 {
		return nil
	}
	return qwen4Thinking()
}

func qwen4Thinking() *model.Thinking {
	// False sends enable_thinking=false; a named effort would enable thinking.
	return &model.Thinking{Values: []any{false, "low", "high", "xhigh"}, Default: "high"}
}

// Yield views into the original template. Whitespace-control markers are
// special only immediately next to a delimiter. Use Jinja's statement
// matcher whitespace here, including form feed but excluding vertical tab.
func jinjaStatements(source string) iter.Seq[string] {
	return func(yield func(string) bool) {
		const space = " \t\n\f\r"
		for rest := source; ; {
			_, body, ok := strings.Cut(rest, "{%")
			if !ok {
				return
			}
			statement, next, ok := strings.Cut(body, "%}")
			if !ok {
				return
			}
			if len(statement) > 0 && (statement[0] == '-' || statement[0] == '+') {
				statement = statement[1:]
			}
			if n := len(statement); n > 0 && (statement[n-1] == '-' || statement[n-1] == '+') {
				statement = statement[:n-1]
			}
			if !yield(strings.Trim(statement, space)) {
				return
			}
			rest = next
		}
	}
}

func templateEffortControls(source string) *model.Thinking {
	var alias, fallback string
	for statement := range jinjaStatements(source) {
		if !strings.Contains(statement, "reasoning_effort") {
			continue
		}
		code := strings.TrimSpace(statement)
		if match := effortDefault.FindStringSubmatch(code); match != nil {
			if alias != "" {
				return nil // Ambiguous assignments need a reviewed renderer.
			}
			alias, fallback = match[1], firstLiteral(match[2], match[3])
		} else if effortOverride.MatchString(code) {
			return nil // A hardcoded assignment would override the caller.
		}
	}
	if alias == "" {
		return nil
	}
	var levels []string
	used := false
	for statement := range jinjaStatements(source) {
		if !strings.Contains(statement, alias) {
			continue
		}
		code := strings.TrimSpace(statement)
		if match := jinjaAssignment.FindStringSubmatch(code); match != nil && match[1] == alias && !effortDefault.MatchString(code) {
			return nil
		}
		if match := effortAllowed.FindStringSubmatch(code); match != nil && match[1] == alias {
			if levels != nil {
				return nil
			}
			levels = templateStringList(match[2])
			if len(levels) < 2 || !slices.Contains(levels, fallback) {
				return nil
			}
		}
		if match := effortCondition.FindStringSubmatch(code); match != nil && match[1] == alias {
			used = true
		}
	}
	if !used || len(levels) < 2 {
		return nil
	}
	controls := &model.Thinking{Default: fallback}
	for _, level := range levels {
		controls.Values = append(controls.Values, level)
	}
	return controls
}

func firstLiteral(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

// Parse only simple literal names, rather than evaluating arbitrary Jinja lists.
func templateStringList(value string) []string {
	value = strings.TrimSpace(value[1 : len(value)-1])
	var result []string
	for value != "" {
		quote := value[0]
		if quote != '\'' && quote != '"' {
			return nil
		}
		end := strings.IndexByte(value[1:], quote)
		if end < 0 || end > 63 {
			return nil
		}
		name := value[1 : end+1]
		if name == "" || slices.Contains(result, name) {
			return nil
		}
		for _, ch := range name {
			if ch != '_' && ch != '-' && !(ch >= 'a' && ch <= 'z') && !(ch >= 'A' && ch <= 'Z') && !(ch >= '0' && ch <= '9') {
				return nil
			}
		}
		result = append(result, name)
		value = strings.TrimSpace(value[end+2:])
		if value == "" {
			break
		}
		if value[0] != ',' || len(result) >= 32 {
			return nil
		}
		value = strings.TrimSpace(value[1:])
	}
	return result
}
