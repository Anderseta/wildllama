package openai

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestResponsesToolNameAliases(t *testing.T) {
	tools := []ResponsesTool{
		{Type: "namespace", Name: "repo", Tools: []ResponsesTool{
			{Type: "namespace", Name: "nested"},
			{Name: "sub.read"}, {Name: "_find"}, {Name: "repo_save"}, {Name: ""},
		}},
		{Type: "namespace", Name: "repo.sub", Tools: []ResponsesTool{{Name: "read"}}},
		{Type: "namespace", Name: "_", Tools: []ResponsesTool{{Name: "__special"}}},
	}
	for _, tc := range []struct{ call, ns, member string }{
		{"repo.sub.read", "repo", "sub.read"}, // first declaration wins
		{"repo:_find", "repo", "_find"},
		{"repo._find", "repo", "_find"},
		{"repo_find", "repo", "_find"},
		{"repo_save", "repo", "repo_save"},
		{"repo:repo_save", "repo", "repo_save"},
		{"repo.nested", "", "repo.nested"},
		{"repo.", "repo", ""},
		{"", "repo", ""},
		{"__special", "_", "__special"},
		{"___special", "", "___special"},
		{"repos.sub.read", "", "repos.sub.read"},
	} {
		ns, member := responsesToolCallName(tools, tc.call)
		if ns != tc.ns || member != tc.member {
			t.Errorf("%q resolved to (%q, %q), want (%q, %q)", tc.call, ns, member, tc.ns, tc.member)
		}
	}
}

func TestResponsesSearchNamesAcrossChunks(t *testing.T) {
	output := ResponsesToolSearchOutput{Tools: []json.RawMessage{
		// Invalid declarations still fail full decoding even if the name is usable.
		json.RawMessage(`{"type":"namespace","name":"bad","tools":[{"name":"read","parameters":false}]}`),
		json.RawMessage(`{"type":"namespace","name":"files","tools":[{"name":"_find"},{"name":"read","parameters":{"type":"object"}}]}`),
	}}
	req := ResponsesRequest{
		Tools: []ResponsesTool{{Type: "namespace", Name: "files", Tools: []ResponsesTool{{Name: "files_find"}}}},
		Input: ResponsesInput{Items: []ResponsesInputItem{output}},
	}
	c := NewResponsesStreamConverter("r", "i", "m", req)
	for i, tc := range []struct{ input, namespace, name string }{
		{"files_find", "files", "files_find"}, // static declaration wins
		{"files.read", "files", "read"},
		{"bad.read", "", "bad.read"},
		{"files:_find", "files", "_find"},
	} {
		call := api.ToolCall{ID: fmt.Sprint(i), Function: api.ToolCallFunction{Name: tc.input}}
		events := c.EmitFunctionCallItems([]api.ToolCall{call})
		data := events[len(events)-1].Data.(map[string]any)
		item := data["item"].(map[string]any)
		namespace, _ := item["namespace"].(string)
		if item["name"] != tc.name || namespace != tc.namespace || data["output_index"] != i {
			t.Fatalf("call %d: %#v", i, data)
		}
	}
	c.Process(api.ChatResponse{Done: true})
	if c.availableTools != nil || len(c.request.Input.Items) != 0 || len(req.Input.Items) != 1 {
		t.Fatal("converter retained search data or changed the original request")
	}
}

func BenchmarkResponsesToolCatalog(b *testing.B) {
	for _, namespaces := range []int{1, 12} {
		b.Run(fmt.Sprint(namespaces), func(b *testing.B) {
			var request ResponsesRequest
			var chat api.ChatResponse
			for i := range namespaces {
				ns := ResponsesTool{Type: "namespace", Name: fmt.Sprintf("mcp__workspace__service_%02d", i)}
				for j := range 8 {
					ns.Tools = append(ns.Tools, ResponsesTool{Type: "function", Name: fmt.Sprintf("_lookup_item_%02d", j)})
				}
				request.Tools = append(request.Tools, ns)
			}
			for _, i := range []int{0, namespaces / 2, namespaces - 1} {
				tool := request.Tools[i]
				chat.Message.ToolCalls = append(chat.Message.ToolCalls, api.ToolCall{
					ID: fmt.Sprint(i), Function: api.ToolCallFunction{Name: tool.Name + tool.Tools[7].Name},
				})
			}
			b.ReportAllocs()
			for b.Loop() {
				response := ToResponse("model", "response", "item", chat, request)
				if response.Output[2].Namespace != request.Tools[namespaces-1].Name {
					b.Fatal("lost namespace")
				}
			}
		})
	}
}
