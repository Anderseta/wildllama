package openai

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func TestResponsesReplayNativeNames(t *testing.T) {
	// Compare with resolving every call, including ambiguous separators,
	// overlapping namespaces, aliased members and missing declarations.
	var catalog []ResponsesTool
	inputs := []ResponsesInputItem{}
	for _, ns := range []string{"fs", "fs.ext", "fs_", "fs:", "_", ":", ".", "x.y.z", "ação"} {
		tool := ResponsesTool{Type: "namespace", Name: ns}
		for _, member := range []string{"", "read", "_read", ".read", ":read", "fs_ext", "ext.read", ns + ".x", ns + "_x", "ação"} {
			tool.Tools = append(tool.Tools, ResponsesTool{Type: "function", Name: member})
			for _, sep := range []string{"", ".", ":", "_"} {
				inputs = append(inputs, ResponsesFunctionCall{Type: "function_call", Name: ns + sep + member})
			}
		}
		catalog = append(catalog, tool)
	}
	request := ResponsesRequest{Tools: catalog, Input: ResponsesInput{Items: inputs}}
	got, err := FromResponsesRequest(request)
	if err != nil || len(got.Messages) != 1 || len(got.Messages[0].ToolCalls) != len(inputs) {
		t.Fatal("incomplete replay", err)
	}
	for i, item := range inputs {
		name := item.(ResponsesFunctionCall).Name
		ns, member := responsesToolCallName(catalog, name)
		if want, actual := qualifyNamespaceToolName(ns, member), got.Messages[0].ToolCalls[i].Function.Name; want != actual {
			t.Fatalf("%q replayed as %q, want %q", name, actual, want)
		}
	}
}

func BenchmarkResponsesReplay(b *testing.B) {
	for _, size := range []int{0, 24} {
		var req ResponsesRequest
		for i := range size {
			ns := ResponsesTool{Type: "namespace", Name: fmt.Sprintf("srv%02d", i)}
			for j := range 6 {
				ns.Tools = append(ns.Tools, ResponsesTool{Type: "function", Name: fmt.Sprintf("read%d", j),
					Parameters: map[string]any{"type": "object", "properties": map[string]any{"path": map[string]any{"type": "string", "description": strings.Repeat("root/á ", 48)}}}})
			}
			raw, err := json.Marshal(ns)
			if err != nil {
				b.Fatal(err)
			}
			req.Input.Items = append(req.Input.Items, ResponsesToolSearchOutput{Type: "tool_search_output", Tools: []json.RawMessage{raw}})
		}
		for i := range 64 {
			req.Input.Items = append(req.Input.Items, ResponsesFunctionCall{Type: "function_call", Name: fmt.Sprintf("srv%02d.read%d", i%24, i%6), Arguments: `{"offset":10}`})
		}
		b.Run(fmt.Sprintf("namespaces=%d", size), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				chat, err := FromResponsesRequest(req)
				if err != nil || len(chat.Messages) != size+1 || chat.Messages[size].ToolCalls[63].Function.Name != "srv15.read3" {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestResponsesReplayDiscoveredNamesAndParallelGroups(t *testing.T) {
	items := []ResponsesInputItem{
		ResponsesInputMessage{Role: "assistant"},
		ResponsesToolSearchCall{Type: "tool_search_call", CallID: "search"},
		ResponsesToolSearchOutput{Type: "tool_search_output", CallID: "search", Tools: []json.RawMessage{json.RawMessage(`{"type":"namespace","name":"jobs","tools":[{"name":"_run","type":"function"}]}`)}},
	}
	for i := range 300 {
		items = append(items, ResponsesFunctionCall{Type: "function_call", Name: []string{"jobs._run", "jobs:_run", "jobs_run"}[i%3], CallID: fmt.Sprint(i)})
	}
	chat, err := FromResponsesRequest(ResponsesRequest{Input: ResponsesInput{Items: items}})
	if err != nil || len(chat.Messages) != 3 || len(chat.Messages[2].ToolCalls) != 300 {
		t.Fatalf("incomplete replay: %v", err)
	}
	for i, call := range chat.Messages[2].ToolCalls {
		if call.Function.Name != "jobs_run" || call.ID != fmt.Sprint(i) {
			t.Fatalf("wrong call %d: %+v", i, call)
		}
	}
}
