package llm

import (
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestNativeToolArgumentWireParity(t *testing.T) {
	check := func(args api.ToolCallFunctionArguments) {
		t.Helper()
		want, wantErr := args.MarshalJSON()
		calls, err := llamaServerChatToolCalls([]api.ToolCall{{Function: api.ToolCallFunction{Name: "write", Arguments: args}}})
		if wantErr != nil {
			if err == nil || len(calls) != 0 || !strings.Contains(err.Error(), wantErr.Error()) {
				t.Fatalf("argument error changed: got %v, want %v", err, wantErr)
			}
		} else if err != nil || len(calls) != 1 || calls[0].Function.Arguments != string(want) {
			t.Fatalf("arguments differ from ordered JSON %q: %v %v", want, calls, err)
		}
	}
	check(api.ToolCallFunctionArguments{})
	args := api.NewToolCallFunctionArguments()
	check(args)
	for i, value := range []any{
		"\x00\b\f\n\t\r\\\"<&>\u2028\u2029 ação 🙂\xff", int64(math.MinInt64), uint64(math.MaxUint64),
		json.Number("1.2300000000000000001e-200"), true, nil, math.Copysign(0, -1), 7, "ninth field",
	} {
		args.Set("field_"+strconv.Itoa(9-i), value)
		check(args)
	}
	for _, key := range []string{"", "a-b", "line\n", "a\b\f", "<tag>", "î", "\xff"} {
		args := api.NewToolCallFunctionArguments()
		args.Set(key, "ok")
		check(args)
	}
	for _, value := range []any{
		[]any{true, json.Number("123.40"), "<tag>"}, map[string]any{"b": 1, "a": 2},
		json.RawMessage(`{"x":true}`), make(chan int), math.NaN(), json.Number("01"),
	} {
		args := api.NewToolCallFunctionArguments()
		args.Set("first", "text")
		args.Set("other", value)
		check(args)
	}
}

func BenchmarkNativeToolReplay(b *testing.B) {
	for _, tc := range []struct {
		name  string
		value any
	}{
		{"flat", "inspect model.go"},
		{"mixed", "inspect model.go"},
		{"nested", []any{"model.go", "README.md"}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			runner := &llamaServerRunner{}
			var history ChatRequest
			if tc.name == "mixed" {
				history.Messages = append(history.Messages, api.Message{Role: "user", Content: "Read the screenshot", Images: []api.ImageData{{1, 2, 3, 4}}})
			}
			for i := range 128 {
				args := api.NewToolCallFunctionArguments()
				args.Set("input", tc.value)
				args.Set("line", i)
				id := "call-" + strconv.Itoa(i)
				call := api.ToolCall{ID: id, Function: api.ToolCallFunction{Name: "read", Arguments: args}}
				history.Messages = append(history.Messages, api.Message{Role: "assistant", ToolCalls: []api.ToolCall{call}}, api.Message{Role: "tool", ToolCallID: id, Content: "done"})
			}
			b.ReportAllocs()
			for b.Loop() {
				req, err := runner.llamaServerChatRequest(history, true)
				if err != nil {
					b.Fatal(err)
				}
				wire, err := encodeLlamaServerChatRequest(req)
				if err != nil || wire.Len() == 0 {
					b.Fatal("missing replay", err)
				}
			}
		})
	}
}

func BenchmarkNativeToolHistoryWire(b *testing.B) {
	runner := &llamaServerRunner{}
	args := api.NewToolCallFunctionArguments()
	args.Set("path", "model.go")
	args.Set("content", strings.Repeat("if a < b && c > 0 {\n    save(\"ação\")\n}\n", 160))
	args.Set("seed", int64(5232021495785965240))
	call := api.ToolCall{ID: "tool-1", Function: api.ToolCallFunction{Name: "write", Arguments: args}}
	props := api.NewToolPropertiesMap()
	props.Set("path", api.ToolProperty{Type: api.PropertyType{"string"}})
	props.Set("content", api.ToolProperty{Type: api.PropertyType{"string"}})
	tool := api.Tool{Type: "function", Function: api.ToolFunction{Name: "write", Parameters: api.ToolFunctionParameters{Type: "object", Properties: props}}}
	history := ChatRequest{Tools: []api.Tool{tool}}
	for range 24 {
		history.Messages = append(history.Messages, api.Message{Role: "assistant", ToolCalls: []api.ToolCall{call}}, api.Message{Role: "tool", ToolCallID: "tool-1", Content: "Saved"})
	}
	b.ReportAllocs()
	for b.Loop() {
		req, err := runner.llamaServerChatRequest(history, true)
		if err != nil {
			b.Fatal(err)
		}
		wire, err := encodeLlamaServerChatRequest(req)
		if err != nil || wire.Len() == 0 {
			b.Fatalf("encoding: %v", err)
		}
	}
}

func TestNativeToolHistoryWireEscapesAndOrder(t *testing.T) {
	args := api.NewToolCallFunctionArguments()
	args.Set("z\"<&\u2028", "<a href=\"x\">ação & 🙂</a>\n")
	args.Set("seed", int64(5232021495785965240))
	calls, err := llamaServerChatToolCalls([]api.ToolCall{{Function: api.ToolCallFunction{Name: "test", Arguments: args}}})
	if err != nil {
		t.Fatal(err)
	}
	const want = `{"z\"\u003c\u0026\u2028":"\u003ca href=\"x\"\u003eação \u0026 🙂\u003c/a\u003e\n","seed":5232021495785965240}`
	if got := calls[0].Function.Arguments; got != want {
		t.Fatalf("changed arguments: %s", got)
	}
	args.Set("unsupported", make(chan int))
	if _, err := json.Marshal(args); err == nil {
		t.Fatal("accepted unencodable arguments")
	}
}

func TestCompletionKeepsCallerOutputBudget(t *testing.T) {
	runner, _, _ := terminalTestRunner(t, "data: {\"stop\":true,\"stop_type\":\"eos\"}\n\n", nil)
	options := api.DefaultOptions()
	options.NumPredict = -1
	if err := runner.Completion(t.Context(), CompletionRequest{Options: &options}, func(CompletionResponse) {}); err != nil {
		t.Fatal(err)
	}
	if options.NumPredict != -1 {
		t.Fatalf("caller budget changed to %d", options.NumPredict)
	}
}
