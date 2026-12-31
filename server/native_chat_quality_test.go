package server

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

type nativeChatCountingRunner struct {
	mockRunner
	tokenizeCalls int
}

func (r *nativeChatCountingRunner) Tokenize(ctx context.Context, prompt string) ([]int, error) {
	r.tokenizeCalls++
	return r.mockRunner.Tokenize(ctx, prompt)
}

func nativeChatQualityPrompt(req llm.ChatRequest) string {
	var prompt strings.Builder
	for _, message := range req.Messages {
		prompt.WriteString(message.Role + " " + message.Content + " ")
	}
	return prompt.String()
}

func TestNativeChatTruncationKeepsParallelToolsWithOwner(t *testing.T) {
	for _, withIDs := range []bool{false, true} {
		t.Run(map[bool]string{false: "legacy without IDs", true: "parallel results in reverse order"}[withIDs], func(t *testing.T) {
			messages := []api.Message{
				{Role: "system", Content: "instructions"},
				{Role: "user", Content: "old"},
				{Role: "assistant", Content: "plan", ToolCalls: []api.ToolCall{{ID: "a"}, {ID: "b"}}},
				{Role: "tool", Content: "second"},
				{Role: "tool", Content: "first"},
				{Role: "user", Content: "latest"},
			}
			if withIDs {
				messages[3].ToolCallID, messages[4].ToolCallID = "b", "a"
			}
			calls := 0
			runner := &nativeChatCountingRunner{mockRunner: mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
				calls++
				owner := false
				for _, message := range req.Messages {
					owner = owner || len(message.ToolCalls) > 0
					if message.Role == "tool" && !owner {
						t.Error("template received an orphan tool result")
					}
				}
				return nativeChatQualityPrompt(req), nil
			}}}
			got, _, err := truncateNativeChatMessages(context.Background(), nil, runner, &api.Options{Runner: api.Runner{NumCtx: 6}}, &llm.ChatRequest{Messages: messages}, true, "", nil)
			if err != nil {
				t.Fatal(err)
			}
			want := []api.Message{messages[0], messages[5]}
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("truncated history=%#v, want system and latest user", got)
			}
			if calls != 3 || runner.tokenizeCalls != 3 {
				t.Fatalf("render/tokenize calls=%d/%d; want three distinct valid candidates", calls, runner.tokenizeCalls)
			}
		})
	}
}

func TestNativeChatOversizedLastToolGroupRetainsItsOwner(t *testing.T) {
	messages := []api.Message{
		{Role: "system", Content: "instructions"},
		{Role: "user", Content: "old"},
		{Role: "assistant", Content: "plan", ToolCalls: []api.ToolCall{{ID: "a"}, {ID: "b"}}},
		{Role: "tool", ToolCallID: "b", Content: "second"},
		{Role: "tool", ToolCallID: "a", Content: "first"},
	}
	runner := &mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
		return nativeChatQualityPrompt(req), nil
	}}
	got, _, err := truncateNativeChatMessages(context.Background(), nil, runner, &api.Options{Runner: api.Runner{NumCtx: 2}}, &llm.ChatRequest{Messages: messages}, true, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := append([]api.Message{messages[0]}, messages[2:]...); !reflect.DeepEqual(got, want) {
		t.Fatalf("oversized group must keep its assistant owner and both results: %#v", got)
	}
}

func TestNativeChatCountingIsLocalToOnePreparation(t *testing.T) {
	messages := []api.Message{{Role: "system"}, {Role: "user", Content: "old"}, {Role: "assistant"}, {Role: "user", Content: "latest"}}
	renders := 0
	runner := &nativeChatCountingRunner{mockRunner: mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
		renders++
		// A legal template may ignore old turns. Count its actual output once.
		return "always the same prompt", nil
	}}}
	for range 2 {
		_, _, err := truncateNativeChatMessages(context.Background(), nil, runner, &api.Options{Runner: api.Runner{NumCtx: 1}}, &llm.ChatRequest{Messages: messages}, true, "", nil)
		if err != nil {
			t.Fatal(err)
		}
	}
	if renders != 6 || runner.tokenizeCalls != 2 {
		t.Fatalf("renders/tokenizes=%d/%d; expected 3/1 per request, without cross-request prompt retention", renders, runner.tokenizeCalls)
	}
}

type nativeChatCombinedCounter struct {
	mockRunner
	countCalls int
}

type nativeChatSizer struct {
	nativeChatCombinedCounter
	probes, media int
}

func (r *nativeChatSizer) ChatTemplateTokenCount(_ context.Context, req llm.ChatRequest) (int, error) {
	r.probes++
	return len(req.Messages) * 3, nil
}

func (r *nativeChatSizer) ChatMediaTokenCount(_ context.Context, req llm.ChatRequest) (int, error) {
	r.media++
	return len(req.Messages[len(req.Messages)-1].Images) * 4, nil
}

func TestNativeChatSizerStillCountsMedia(t *testing.T) {
	r := &nativeChatSizer{}
	req := &llm.ChatRequest{Messages: []api.Message{{Role: "user", Content: "older"}, {Role: "user", Content: "latest", Images: []api.ImageData{{1}}}}}
	msgs, _, err := truncateNativeChatMessages(t.Context(), nil, r, &api.Options{Runner: api.Runner{NumCtx: 7}}, req, true, "", nil)
	if err != nil || len(msgs) != 1 || msgs[0].Content != "latest" || r.probes == 0 || r.probes != r.media || r.countCalls != 0 {
		t.Fatalf("retained=%v probes=%d media=%d full renders=%d err=%v", msgs, r.probes, r.media, r.countCalls, err)
	}
}

func (r *nativeChatCombinedCounter) ApplyChatTemplateWithTokenCount(_ context.Context, req llm.ChatRequest) (string, int, error) {
	r.countCalls++
	return "native exact prompt", 7, nil
}

func TestNativeChatUsesOptionalCombinedCount(t *testing.T) {
	runner := &nativeChatCombinedCounter{mockRunner: mockRunner{TemplateFn: func(context.Context, llm.ChatRequest) (string, error) {
		t.Error("combined count must not call the separate template method")
		return "", nil
	}}}
	messages := []api.Message{{Role: "system", Content: "instructions"}, {Role: "user", Content: "hello"}}
	got, _, err := truncateNativeChatMessages(context.Background(), nil, runner, &api.Options{Runner: api.Runner{NumCtx: 7}}, &llm.ChatRequest{Messages: messages}, true, "", nil)
	if err != nil || !reflect.DeepEqual(got, messages) || runner.countCalls != 1 {
		t.Fatalf("got=%#v err=%v calls=%d; want one combined count and unchanged history", got, err, runner.countCalls)
	}
}

func TestNativeChatTruncationStopsOnCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	runner := &mockRunner{TemplateFn: func(context.Context, llm.ChatRequest) (string, error) {
		t.Error("canceled preparation must not render")
		return "", nil
	}}
	_, _, err := truncateNativeChatMessages(ctx, nil, runner, &api.Options{Runner: api.Runner{NumCtx: 2}}, &llm.ChatRequest{Messages: []api.Message{{Role: "user"}, {Role: "assistant"}}}, true, "", nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("error=%v; want context cancellation", err)
	}
}

type nativeChatPreparer struct {
	nativeChatCombinedCounter
	key          string
	prepared     []api.Message
	prepareCalls int
}

func (r *nativeChatPreparer) PrepareChatSnapshot(_ context.Context, req llm.ChatRequest, key string, budget int) (int, llm.PreparedChat, error) {
	r.prepareCalls++
	if r.key != "" && r.key != key {
		return 0, nil, errors.New("rewrote preparation key during truncation")
	}
	r.key = key
	count := len(strings.Fields(nativeChatQualityPrompt(req)))
	if count > budget {
		return count, nil, nil
	}
	r.prepared = req.Messages
	return count, func(context.Context, func(llm.ChatResponse)) error { return nil }, nil
}

func TestSingleMessageStrictBudgetReusesNativePreparation(t *testing.T) {
	runner := &nativeChatPreparer{}
	msgs := []api.Message{{Role: "user", Content: "large first prompt"}}
	opts := &api.Options{Runner: api.Runner{NumCtx: 128}}
	ctx := context.WithValue(t.Context(), strictBudgetKey{}, 64)
	_, submit, err := prepareNativeChatRequest(ctx, nil, runner, opts, llm.ChatRequest{Messages: msgs}, false, nil)
	if err != nil || runner.prepareCalls != 1 || runner.countCalls != 0 || submit == nil {
		t.Fatalf("preparations=%d extra counts=%d submit=%t err=%v", runner.prepareCalls, runner.countCalls, submit != nil, err)
	}
}

func TestNativeChatStrictPreparationUsesSingleSnapshot(t *testing.T) {
	msgs := []api.Message{{Role: "user", Content: "old instructions go here"}, {Role: "assistant", Content: "done"}, {Role: "user", Content: "continue"}}
	for _, tc := range []struct{ window, budget int }{{1024, 2}, {1024, 100}, {0, 2}, {0, 100}} {
		opts := &api.Options{Runner: api.Runner{NumCtx: tc.window}}
		runner := &nativeChatPreparer{}
		ctx := context.WithValue(t.Context(), strictBudgetKey{}, tc.budget)
		req, submit, err := prepareNativeChatRequest(ctx, nil, runner, opts, llm.ChatRequest{Messages: msgs}, false, nil)
		overflow := tc.budget == 2
		if runner.prepareCalls != 1 || (err != nil) != overflow || (submit == nil) != overflow || (err == nil && !reflect.DeepEqual(req.Messages, msgs)) {
			t.Fatalf("window=%d budget=%d calls=%d err=%v", tc.window, tc.budget, runner.prepareCalls, err)
		}
	}
}

func TestNativeChatKeepsOnlyWinningPreparedCandidate(t *testing.T) {
	runner := &nativeChatPreparer{}
	messages := []api.Message{
		{Role: "system", Content: "instructions"},
		{Role: "user", Content: "old question with too many words"},
		{Role: "assistant", Content: "old answer"},
		{Role: "user", Content: "latest"},
	}
	opts := &api.Options{Runner: api.Runner{NumCtx: 4}}
	req, submit, err := prepareNativeChatRequest(t.Context(), nil, runner, opts, llm.ChatRequest{Messages: messages}, true, nil)
	if err != nil {
		t.Fatal(err)
	}
	if runner.prepareCalls < 2 || submit == nil || runner.key == "" ||
		!reflect.DeepEqual(req.Messages, runner.prepared) || !reflect.DeepEqual(req.Messages, []api.Message{messages[0], messages[3]}) {
		t.Fatalf("prepared candidate and selected history diverged: calls=%d prepared=%#v selected=%#v",
			runner.prepareCalls, runner.prepared, req.Messages)
	}
}
