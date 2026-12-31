package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math/bits"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func TestStrictInputBudgetNeverDropsTurns(t *testing.T) {
	for _, test := range []struct {
		context, budget, tokens int
		fail                    bool
	}{{100, 75, 75, false}, {100, 75, 76, true}, {60, 80, 61, true}, {0, 75, 75, false}, {0, 75, 76, true}} {
		ctx := context.WithValue(context.Background(), strictBudgetKey{}, test.budget)
		counts := 0
		start, err := fittingPromptStart(ctx, longTruncationHistory(), test.context, nil, func(i int) (int, error) {
			counts++
			if i != 0 {
				t.Fatal("unexpected history cut")
			}
			return test.tokens, nil
		})
		var status api.StatusError
		if start != 0 || counts != 1 || (err != nil) != test.fail || (test.fail && (!errors.As(err, &status) || status.StatusCode != 400)) {
			t.Fatalf("%+v: start %d, counts %d, error %v", test, start, counts, err)
		}
	}
}

func longTruncationHistory() []api.Message {
	messages := []api.Message{{Role: "system", Content: "Keep these instructions."}}
	for i := 0; i < 512; i++ {
		messages = append(messages, api.Message{Role: "user", Content: fmt.Sprintf("Question %d", i)}, api.Message{Role: "assistant", Content: "Answer"})
	}
	return append(messages, api.Message{Role: "user", Content: "Latest question"})
}

// Direct implementation against which to check indexed selections.
func promptMessagesFrom(messages []api.Message, start int) []api.Message {
	var selected []api.Message
	for _, msg := range messages[:start] {
		if promptInstruction(msg.Role) {
			selected = append(selected, msg)
		}
	}
	return append(selected, messages[start:]...)
}

func TestPromptHistorySelectionAcrossCuts(t *testing.T) {
	messages := []api.Message{
		{Role: "system", Content: "one"}, {Role: "user", Content: "question"},
		{Role: "developer", Content: "two"}, {Role: "assistant", Content: "answer"},
		{Role: "system", Content: "three"}, {Role: "user", Content: "continue"},
	}
	h := promptHistory{messages: messages}
	var scratch []api.Message
	for _, start := range []int{0, 5, 1, 3, 4, 2, 0} {
		want := promptMessagesFrom(messages, start)
		scratch = h.selectInto(scratch, start)
		if !reflect.DeepEqual(scratch, want) {
			t.Fatalf("cut %d: got %v, want %v", start, scratch, want)
		}
		scratch[0].Content = "edited by renderer"
	}
}

func TestPromptTruncationKeepsQwen35DeveloperInstruction(t *testing.T) {
	m := &Model{Config: testConfigWithRenderer("qwen3.5")}
	history := []api.Message{
		{Role: "user", Content: "old question"},
		{Role: "developer", Content: "Keep this instruction."},
		{Role: "assistant", Content: "old answer"},
		{Role: "user", Content: "next"},
	}
	want, err := renderPrompt(m, []api.Message{{Role: "system", Content: history[1].Content}, history[3]}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	opts := &api.Options{Runner: api.Runner{NumCtx: len(want)}}
	count := func(_ context.Context, prompt string) (int, error) { return len(prompt), nil }
	got, _, err := chatPrompt(t.Context(), m, count, opts, history, nil, nil, true)
	if err != nil || got != want {
		t.Fatalf("expected pinned instruction and latest query, got %q, error %v", got, err)
	}
	ctx := context.WithValue(t.Context(), strictBudgetKey{}, len(want)-1)
	var status api.StatusError
	if _, _, err := chatPrompt(ctx, m, count, opts, []api.Message{history[1], history[3]}, nil, nil, true); !errors.As(err, &status) || status.StatusCode != 400 {
		t.Fatalf("strict budget ignored the developer instruction: %v", err)
	}
}

func TestPromptTruncationKeepsRequiredQwenQueryWithFinalToolGroup(t *testing.T) {
	history := []api.Message{
		{Role: "system", Content: "rules"},
		{Role: "user", Content: "old"},
		{Role: "assistant", Content: "previous answer"},
		{Role: "user", Content: "latest question"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "id", Function: api.ToolCallFunction{Name: "lookup"}}}},
		{Role: "tool", ToolCallID: "id", Content: "result"},
	}
	opts := &api.Options{Runner: api.Runner{NumCtx: 1}}
	m := &Model{Config: testConfigWithRenderer("qwen3.8")}
	want := promptMessagesFrom(history, 3)
	rendered, err := renderPrompt(m, want, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Run("renderer", func(t *testing.T) {
		got, _, err := chatPrompt(t.Context(), m, promptTokenCounter(&mockRunner{}), opts, history, nil, nil, true)
		if err != nil || got != rendered {
			t.Fatalf("oversized final tool group: prompt %q, error %v", got, err)
		}
	})
	for _, path := range []string{"testdata/qwen35_chat_template.jinja", "../model/renderers/testdata/qwen38_chat_template.jinja"} {
		t.Run(path, func(t *testing.T) {
			source, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			native := &Model{metadata: ggufMetadata{KV: map[string]any{"general.architecture": "qwen35", "tokenizer.chat_template": string(source)}}}
			runner := &mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
				return renderPrompt(m, req.Messages, nil, nil)
			}}
			got, _, err := truncateNativeChatMessages(t.Context(), native, runner, opts, &llm.ChatRequest{Messages: history}, true, "", nil)
			if err != nil || !reflect.DeepEqual(got, want) {
				t.Fatalf("oversized final tool group: history %+v, error %v", got, err)
			}
		})
	}
}

func TestFittingPromptStartMatchesLinearWithFewerCounts(t *testing.T) {
	messages := longTruncationHistory()
	for _, budget := range []int{1, 4, 15, 100, 900, 2000} {
		linearCalls, fastCalls := 0, 0
		linear := func(i int) (int, error) { linearCalls++; return len(promptMessagesFrom(messages, i)), nil }
		fast := func(i int) (int, error) { fastCalls++; return len(promptMessagesFrom(messages, i)), nil }
		want, err := fittingPromptStart(t.Context(), messages, budget, func([]bool) int { return -1 }, linear)
		if err != nil {
			t.Fatal(err)
		}
		got, err := fittingPromptStart(t.Context(), messages, budget, func([]bool) int { return len(messages) - 1 }, fast)
		if err != nil || got != want {
			t.Fatalf("budget=%d start=%d want=%d err=%v", budget, got, want, err)
		}
		if fastCalls > 13 {
			t.Fatalf("budget=%d excessive counts=%d", budget, fastCalls)
		}
		t.Logf("budget=%d exact sizing calls: %d -> %d; same retained messages", budget, linearCalls, fastCalls)
	}
}

func TestFittingUniformTurnsVerifiesBothBoundaries(t *testing.T) {
	const turns = 257
	msgs := make([]api.Message, turns)
	for i := range msgs {
		msgs[i] = api.Message{Role: "user", Content: "Continue"}
	}
	for budget := 7; budget < turns*7; budget++ {
		calls := 0
		got, err := fittingPromptStart(t.Context(), msgs, budget, func([]bool) int { return turns - 1 }, func(i int) (int, error) {
			calls++
			return (turns - i) * 7, nil
		})
		if want := turns - budget/7; err != nil || got != want || calls > 4 {
			t.Fatalf("budget=%d cut=%d want=%d calls=%d err=%v", budget, got, want, calls, err)
		}
	}
}

func TestPromptSizingSkewAndPlateaus(t *testing.T) {
	const turns = 257
	messages := make([]api.Message, turns)
	for i := range messages {
		messages[i].Role = "user"
	}
	for _, spike := range []int{0, 23, turns - 2} {
		counts := make([]int, turns)
		for i := turns - 2; i >= 0; i-- {
			counts[i] = counts[i+1]
			if i%7 == 0 {
				counts[i] += 2
			}
			if i == spike {
				counts[i] += 4096
			}
		}
		for budget := 0; budget <= counts[0]; budget++ {
			want := 0
			for counts[want] > budget {
				want++
			}
			probes := 0
			got, err := fittingPromptStart(t.Context(), messages, budget, func([]bool) int { return turns - 1 }, func(i int) (int, error) {
				probes++
				return counts[i], nil
			})
			if err != nil || got != want || probes > 3+bits.Len(uint(turns-2)) {
				t.Fatalf("spike=%d budget=%d cut=%d want=%d probes=%d err=%v", spike, budget, got, want, probes, err)
			}
		}
	}
}

func TestNativeLongTruncationMatchesLinearForReviewedTemplates(t *testing.T) {
	for _, fixture := range []struct{ name, path string }{
		{"qwen3.5", "testdata/qwen35_chat_template.jinja"},
		{"qwen3.8", "../model/renderers/testdata/qwen38_chat_template.jinja"},
	} {
		t.Run(fixture.name, func(t *testing.T) {
			source, err := os.ReadFile(fixture.path)
			if err != nil {
				t.Fatal(err)
			}
			m := &Model{Config: testConfigWithRenderer(fixture.name), metadata: ggufMetadata{KV: map[string]any{"tokenizer.chat_template": string(source), "general.architecture": "qwen35"}}}
			messages := longTruncationHistory()
			// Include parallel tools, whose results arrive in reverse order.
			messages[100].ToolCalls = []api.ToolCall{{ID: "one"}, {ID: "two"}}
			messages[101] = api.Message{Role: "tool", ToolCallID: "two", Content: "second result"}
			messages[102] = api.Message{Role: "tool", ToolCallID: "one", Content: "first result"}
			original := slices.Clone(messages)
			if monotonicPromptLimit(m, messages, true, promptTruncationStarts(messages)) < 0 || monotonicPromptLimit(m, messages, false, promptTruncationStarts(messages)) < 0 {
				t.Fatal("reviewed template was not recognized")
			}
			for _, budget := range []int{120, 500, 1700} {
				counts := 0
				runner := &mockRunner{TemplateFn: func(ctx context.Context, req llm.ChatRequest) (string, error) {
					counts++
					return renderPrompt(m, req.Messages, req.Tools, nil)
				}}
				opts := &api.Options{Runner: api.Runner{NumCtx: budget}}
				req := llm.ChatRequest{Messages: messages}
				want, _, err := truncateNativeChatMessages(t.Context(), nil, runner, opts, &req, true, "", nil)
				if err != nil {
					t.Fatal(err)
				}
				linear := counts
				counts = 0
				got, _, err := truncateNativeChatMessages(t.Context(), m, runner, opts, &req, true, "", nil)
				if err != nil || !reflect.DeepEqual(got, want) {
					t.Fatalf("budget=%d different retained history, err=%v", budget, err)
				}
				if counts > 13 || counts >= linear {
					t.Fatalf("counts fast/linear=%d/%d", counts, linear)
				}
				if !reflect.DeepEqual(messages, original) {
					t.Fatal("preparation mutated original messages")
				}
				t.Logf("budget=%d render/tokenize calls %d -> %d", budget, linear, counts)
			}
		})
	}
}

func TestReviewedHistoryTemplateBoundToFamily(t *testing.T) {
	const qwen4 = "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f"
	const muse = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
	for _, tc := range []struct {
		digest      string
		arch, other string
	}{
		{qwen4, "qwen4exp", "muse-glimmer"}, {muse, "muse-glimmer", "qwen4exp"},
		{"cc1ede0b07bfb931eeafea64edd9d2e2018add2587aa5a491b8d48ff64f34a36", "nemochonk", "nanbeige"},
		{"36e3a42e5cf14cd0020e72d92e1fdd9970f59b82170e421f0cbe1bb42bead3f0", "gemma4", "qwen35"},
		{"480576bd2ef80726a0dba6406d72ca37f4f4f9ca747c7f1c8d159dbdf40f6929", "spark2_5", "gemma4"},
		{"f2b1e2a1be25d277e8c903a2aa4d69ca5fd8a0fcb37d4792088e72426df5b91c", "nanbeige", "qwen35"},
	} {
		if !reviewedHistoryTemplate(tc.digest, tc.arch) || reviewedHistoryTemplate(tc.digest, tc.other) ||
			reviewedHistoryTemplate(tc.digest[:63], tc.arch) {
			t.Fatal("wrong family or partial fingerprint admitted")
		}
	}
}

func TestUnknownTemplateKeepsEarliestNonMonotonicFit(t *testing.T) {
	messages := longTruncationHistory()
	runner := &mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
		if len(req.Messages) == len(messages)-2 {
			return "fits", nil
		}
		return strings.Repeat("too large ", 100), nil
	}}
	for _, arch := range []string{"", "qwen4exp", "muse-glimmer"} {
		m := &Model{metadata: ggufMetadata{KV: map[string]any{"general.architecture": arch, "tokenizer.chat_template": "custom non-monotonic template"}}}
		got, _, err := truncateNativeChatMessages(t.Context(), m, runner, &api.Options{Runner: api.Runner{NumCtx: 4}}, &llm.ChatRequest{Messages: messages}, true, "", nil)
		if err != nil || !reflect.DeepEqual(got, promptMessagesFrom(messages, 3)) {
			t.Fatalf("%s must retain earliest fit in arbitrary template: err=%v length=%d", arch, err, len(got))
		}
	}
}

func TestMonotonicPromptLimitRejectsUnreviewedInputs(t *testing.T) {
	m := &Model{Config: testConfigWithRenderer("qwen3.5")}
	messages := longTruncationHistory()
	if monotonicPromptLimit(m, messages, false, promptTruncationStarts(messages)) < 0 {
		t.Fatal("expected reviewed renderer")
	}
	for _, message := range []api.Message{{Role: "system"}, {Role: "developer"}, {Role: "user", Images: []api.ImageData{[]byte("image")}}} {
		changed := slices.Clone(messages)
		changed[10] = message
		if monotonicPromptLimit(m, changed, false, promptTruncationStarts(changed)) >= 0 {
			t.Fatalf("unsafe fast path for %#v", message)
		}
	}
	if monotonicPromptLimit(m, messages, true, promptTruncationStarts(messages)) >= 0 {
		t.Fatal("renderer name must not authorize an arbitrary native template")
	}
}

func TestFittingPromptStartStopsDuringBinarySearch(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	calls := 0
	messages := longTruncationHistory()
	_, err := fittingPromptStart(ctx, messages, 20, func([]bool) int { return len(messages) - 1 }, func(i int) (int, error) {
		calls++
		if calls == 2 {
			cancel()
		}
		return len(messages) - i, nil
	})
	if !errors.Is(err, context.Canceled) || calls != 2 {
		t.Fatalf("calls=%d err=%v", calls, err)
	}
}

func BenchmarkPromptTruncation(b *testing.B) {
	messages := longTruncationHistory()
	for _, fast := range []bool{false, true} {
		b.Run(fmt.Sprintf("fast=%t", fast), func(b *testing.B) {
			limit := -1
			if fast {
				limit = len(messages) - 1
			}
			b.ReportAllocs()
			for b.Loop() {
				history := promptHistory{messages: messages}
				var scratch []api.Message
				_, err := fittingPromptStart(b.Context(), messages, 20, func([]bool) int { return limit }, func(i int) (int, error) {
					// Mirror the word tokenizer used by the HTTP runner test fixture.
					scratch = history.selectInto(scratch, i)
					return len(strings.Fields(nativeChatQualityPrompt(llm.ChatRequest{Messages: scratch}))), nil
				})
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

type countingHistoryRunner struct{ mockRunner }

func BenchmarkPromptSizingCodingHistory(b *testing.B) {
	messages := longTruncationHistory()
	for i := 2; i < len(messages); i += 2 {
		messages[i].Content = strings.Repeat("return value\n", 12+i%19)
	}
	for _, budget := range []int{22000, 4000} {
		b.Run(fmt.Sprintf("budget=%d", budget), func(b *testing.B) {
			calls := 0
			b.ReportAllocs()
			for b.Loop() {
				history := promptHistory{messages: messages}
				var scratch []api.Message
				_, err := fittingPromptStart(b.Context(), messages, budget, func([]bool) int { return len(messages) - 1 }, func(i int) (int, error) {
					calls++
					scratch = history.selectInto(scratch, i)
					return len(strings.Fields(nativeChatQualityPrompt(llm.ChatRequest{Messages: scratch}))), nil
				})
				if err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(calls)/float64(b.N), "counts/op")
		})
	}
}

func (countingHistoryRunner) ApplyChatTemplateWithTokenCount(_ context.Context, req llm.ChatRequest) (string, int, error) {
	return "", len(req.Messages), nil
}

type retainingHistoryRunner struct {
	countingHistoryRunner
	snapshots []llm.PreparedChat
}

func (r *retainingHistoryRunner) PrepareChatSnapshot(_ context.Context, req llm.ChatRequest, _ string, budget int) (int, llm.PreparedChat, error) {
	count := len(req.Messages)
	if count > budget {
		return count, nil, nil
	}
	want := slices.Clone(req.Messages)
	submit := func(context.Context, func(llm.ChatResponse)) error {
		if !reflect.DeepEqual(req.Messages, want) {
			return errors.New("accepted history changed after another sizing probe")
		}
		return nil
	}
	r.snapshots = append(r.snapshots, submit)
	return count, submit, nil
}

func TestNativeHistorySnapshotsSurviveBinarySizing(t *testing.T) {
	source, err := os.ReadFile("testdata/qwen35_chat_template.jinja")
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{metadata: ggufMetadata{KV: map[string]any{"tokenizer.chat_template": string(source), "general.architecture": "qwen35"}}}
	r := &retainingHistoryRunner{}
	req := llm.ChatRequest{Messages: longTruncationHistory()}
	opts := &api.Options{Runner: api.Runner{NumCtx: 600}}
	got, submit, err := truncateNativeChatMessages(t.Context(), m, r, opts, &req, true, "test", nil)
	if err != nil || len(got) != 600 || submit == nil || len(r.snapshots) < 2 {
		t.Fatalf("selected %d messages, snapshots %d, error %v", len(got), len(r.snapshots), err)
	}
	for _, snapshot := range r.snapshots {
		if err := snapshot(t.Context(), nil); err != nil {
			t.Fatal(err)
		}
	}
}

func BenchmarkNativeHistorySelection(b *testing.B) {
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(previous) })
	messages := longTruncationHistory()
	for _, tc := range []struct {
		name   string
		budget int
	}{{"fits", len(messages)}, {"cut-most", 16}} {
		b.Run(tc.name, func(b *testing.B) {
			req := llm.ChatRequest{Messages: messages}
			opts := &api.Options{Runner: api.Runner{NumCtx: tc.budget}}
			runner := &countingHistoryRunner{}
			b.ReportAllocs()
			for b.Loop() {
				got, _, err := truncateNativeChatMessages(b.Context(), nil, runner, opts, &req, true, "", nil)
				if err != nil || len(got) != tc.budget {
					b.Fatalf("selected %d messages: %v", len(got), err)
				}
			}
		})
	}
}

func TestFittingHistorySkipsTruncationPlanning(t *testing.T) {
	messages := longTruncationHistory()
	calls := 0
	start, err := fittingPromptStart(t.Context(), messages, 100, func([]bool) int {
		t.Fatal("evaluated truncation policy for a fitting prompt")
		return -1
	}, func(index int) (int, error) {
		calls++
		if index != 0 {
			t.Fatalf("counted suffix %d", index)
		}
		return 100, nil
	})
	if err != nil || start != 0 || calls != 1 {
		t.Fatalf("start=%d calls=%d err=%v", start, calls, err)
	}
}

func TestNativeQwenInstructionCompatibility(t *testing.T) {
	history := []api.Message{{Role: "system", Content: "first"}, {Role: "user", Content: "question"}, {Role: "developer", Content: "second"}, {Role: "assistant", Content: "answer"}}
	const guard = "{{ raise_exception('System message must be at the beginning.') }}"
	for _, tc := range []struct {
		arch, source string
		fold         bool
	}{
		{"qwen35", guard, true}, {"qwen35", guard + " {{ developer }}", false}, {"qwen35", "other template", false}, {"other", guard, false},
	} {
		m := &Model{metadata: ggufMetadata{KV: map[string]any{"general.architecture": tc.arch, "tokenizer.chat_template": tc.source}}}
		req, _, err := prepareNativeChatRequest(t.Context(), m, nil, nil, llm.ChatRequest{Messages: history}, false, &nativePromptRender{})
		if err != nil {
			t.Fatal(err)
		}
		want := history
		if tc.fold {
			want = []api.Message{{Role: "system", Content: "first\n\nsecond"}, history[1], history[3]}
		}
		if !reflect.DeepEqual(req.Messages, want) || history[0].Content != "first" {
			t.Fatalf("%s: got %+v want %+v", tc.arch, req.Messages, want)
		}
	}
}
