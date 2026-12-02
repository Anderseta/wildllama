package tools

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func BenchmarkStreamWithUnusedTools(b *testing.B) {
	pieces := []string{"Most ", "messages ", "do not ", "call a tool.", "\n"}
	b.ReportAllocs()
	for b.Loop() {
		parser := NewParserWithTag(nil, "<tool_call>")
		for i := range 512 {
			s := pieces[i%len(pieces)]
			if calls, text := parser.Add(s); len(calls) != 0 || text != s {
				b.Fatal("text changed")
			}
		}
	}
}

func BenchmarkStreamToolArguments(b *testing.B) {
	catalog := []api.Tool{{Function: api.ToolFunction{Name: "write_file"}}, {Function: api.ToolFunction{Name: "list_files"}}, {Function: api.ToolFunction{Name: "read_file"}}}
	for _, lines := range []int{1, 128, 512} {
		for _, tag := range []string{"<tool_call>", "[", "{"} {
			b.Run(fmt.Sprintf("%s/%d", tag, lines), func(b *testing.B) {
				text := strings.Repeat("return {msg: \"ação\", test: [true]}\n", lines)
				args, _ := json.Marshal(text)
				obj := `{"name":"write_file","arguments":{"text":` + string(args) + `}}`
				payload := obj
				switch tag {
				case "[":
					payload = "[" + obj + "]"
				case "<tool_call>":
					payload = tag + obj + "</tool_call>"
				}
				b.ReportAllocs()
				for b.Loop() {
					parser := NewParserWithTag(catalog, tag)
					calls := 0
					for i := 0; i < len(payload); i += 16 {
						got, _ := parser.Add(payload[i:min(i+16, len(payload))])
						for _, call := range got {
							arg, ok := call.Function.Arguments.Get("text")
							if !ok || arg != text {
								b.Fatal("argument changed")
							}
							calls++
						}
					}
					if calls != 1 {
						b.Fatalf("got %d calls", calls)
					}
				}
			})
		}
	}
}
