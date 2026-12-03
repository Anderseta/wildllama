package middleware

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/openai"
)

func TestCompletionLegacyProbabilities(t *testing.T) {
	tokens := []api.Logprob{
		{TokenLogprob: api.TokenLogprob{Token: "ação", Logprob: -.25}},
		{TokenLogprob: api.TokenLogprob{Token: "!", Logprob: -.5}, TopLogprobs: []api.TokenLogprob{{Token: "?", Logprob: -2}}},
	}
	for _, tc := range []struct {
		name   string
		stream bool
	}{{"json", false}, {"stream", true}} {
		t.Run(tc.name, func(t *testing.T) {
			router := gin.New()
			router.POST("/v1/completions", CompletionsMiddleware(), func(c *gin.Context) {
				var req api.GenerateRequest
				if err := c.ShouldBindJSON(&req); err != nil {
					t.Fatal(err)
				}
				if !req.Logprobs || req.TopLogprobs != 1 || req.Options["top_p"] != float64(0) {
					t.Errorf("converted request: %+v", req)
				}
				r := api.GenerateResponse{Model: "local", CreatedAt: time.Unix(10, 0).UTC(), Response: "ação!", Done: true, DoneReason: "stop", Logprobs: tokens, Metrics: api.Metrics{EvalCount: 2}}
				w := c.Writer.(*CompleteWriter)
				if tc.stream {
					err := w.WriteModelResponse(api.GenerateResponse{Model: r.Model, CreatedAt: r.CreatedAt, Response: "ação", Logprobs: tokens[:1]})
					if err != nil {
						t.Fatal(err)
					}
					r.CreatedAt = time.Unix(20, 0).UTC()
					r.Response, r.Logprobs = "!", tokens[1:]
				}
				if err := w.WriteModelResponse(r); err != nil {
					t.Fatal(err)
				}
			})
			body := fmt.Sprintf(`{"model":"local","prompt":"x","logprobs":1,"top_p":0,"stream":%t,"stream_options":{"include_usage":true}}`, tc.stream)
			rec := httptest.NewRecorder()
			router.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(body)))
			rows := []string{rec.Body.String()}
			if tc.stream {
				rows = sseDataFrames(rec.Body.String())
				if len(rows) != 4 || rows[3] != "[DONE]" {
					t.Fatalf("bad termination: %v", rows)
				}
				rows = rows[:3]
			}
			var got []string
			for _, row := range rows {
				var frame struct {
					Created int64
					Choices []struct {
						Logprobs *struct {
							Tokens []string
							Scores []float64            `json:"token_logprobs"`
							Top    []map[string]float64 `json:"top_logprobs"`
							Offset []int                `json:"text_offset"`
						}
					}
					Usage *openai.Usage
				}
				if err := json.Unmarshal([]byte(row), &frame); err != nil {
					t.Fatal(err)
				}
				if frame.Created != 10 {
					t.Errorf("created=%d, want 10", frame.Created)
				}
				if len(frame.Choices) == 0 {
					if frame.Usage == nil || frame.Usage.CompletionTokens != 2 {
						t.Fatal("missing terminal usage")
					}
					continue
				}
				if tc.stream && frame.Usage != nil {
					t.Error("premature usage")
				}
				probs := frame.Choices[0].Logprobs
				if probs == nil {
					t.Fatalf("missing probabilities in %s", row)
				}
				n := len(probs.Tokens)
				if n != len(probs.Scores) || n != len(probs.Offset) || n != len(probs.Top) {
					t.Fatalf("unaligned probabilities: %+v", probs)
				}
				for j, token := range probs.Tokens {
					i := len(got)
					if i >= len(tokens) || probs.Scores[j] != tokens[i].Logprob || probs.Offset[j] != []int{0, 4}[i] || probs.Top[j][token] != tokens[i].Logprob {
						t.Fatalf("invalid probabilities %+v", probs)
					}
					if token == "!" && probs.Top[j]["?"] != -2 {
						t.Fatal("dropped alternative")
					}
					got = append(got, token)
				}
			}
			if strings.Join(got, "") != "ação!" {
				t.Fatalf("tokens %v", got)
			}
		})
	}
}

func TestLegacyLogprobCountZero(t *testing.T) {
	for _, n := range []int{-1, 0} {
		req, err := openai.FromCompleteRequest(openai.CompletionRequest{Logprobs: &n})
		if n < 0 && err == nil || n == 0 && (err != nil || !req.Logprobs || req.TopLogprobs != 0) {
			t.Fatalf("logprobs %d: %+v, %v", n, req, err)
		}
	}
}

func TestResponsesSearchRoundsKeepClientItemsInOrder(t *testing.T) {
	var req openai.ResponsesRequest
	err := json.Unmarshal([]byte(`{"model":"local","tools":[{"type":"web_search"},{"type":"namespace","name":"orders","tools":[{"type":"function","name":"lookup"}]},{"type":"tool_search","execution":"client"}]}`), &req)
	if err != nil {
		t.Fatal(err)
	}
	leg := func(n int, tool string) api.ChatResponse {
		return api.ChatResponse{Done: true, Message: api.Message{
			Thinking: fmt.Sprintf("thought %d", n), Content: fmt.Sprintf("search %d", n),
			ToolCalls: []api.ToolCall{
				{ID: fmt.Sprintf("server_%d", n), Function: api.ToolCallFunction{Name: "web_search", Arguments: testArgs(map[string]any{"query": "x"})}},
				{ID: fmt.Sprintf("client_%d", n), Function: api.ToolCallFunction{Name: tool, Arguments: testArgs(map[string]any{"query": "x"})}},
			},
		}}
	}
	rec := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(rec)
	base := BaseWriter{ResponseWriter: ctx.Writer}
	calls := 0
	w := WebSearchResponsesWriter{
		BaseWriter: base, req: req, chat: &api.ChatRequest{Model: req.Model},
		inner:  &ResponsesWriter{BaseWriter: base, request: req, model: req.Model, responseID: "resp_123", itemID: "msg_123"},
		search: func(context.Context, string) (*api.WebSearchResponse, error) { return &api.WebSearchResponse{}, nil },
		followUpChat: func(context.Context, []api.Message, api.Tools) (api.ChatResponse, error) {
			calls++
			if calls == 1 {
				return leg(2, "tool_search"), nil
			}
			return api.ChatResponse{Done: true, Message: api.Message{Content: "done"}}, nil
		},
	}
	body, err := json.Marshal(leg(1, "orders.lookup"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(body); err != nil {
		t.Fatal(err)
	}
	var res openai.ResponsesResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	want := []string{"reasoning", "message", "function_call", "web_search_call", "reasoning", "message", "tool_search_call", "web_search_call", "message"}
	if len(res.Output) != len(want) {
		t.Fatalf("unexpected number of search round items: %+v", res.Output)
	}
	seen := map[string]bool{}
	for i, item := range res.Output {
		if item.Type != want[i] || item.ID == "" || seen[item.ID] || item.Status != "completed" {
			t.Fatalf("item %d: %+v", i, item)
		}
		seen[item.ID] = true
	}
	first, second := res.Output[2], res.Output[6]
	if first.Namespace != "orders" || first.Name != "lookup" || first.CallID != "client_1" || second.Execution != "client" || second.CallID != "client_2" {
		t.Fatalf("client tool identities: %+v, %+v", first, second)
	}
}
