package api

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func BenchmarkToolWire(b *testing.B) {
	for _, mode := range []string{"path", "edit", "files", "schema"} {
		b.Run(mode, func(b *testing.B) {
			args := NewToolCallFunctionArguments()
			args.Set("path", "main.go")
			var payload json.Marshaler = args
			switch mode {
			case "edit":
				args.Set("content", strings.Repeat("if a < limit && b > 0 { return \"ação\" }\n", 4096))
				args.Set("offset", int64(9007199254740993))
			case "files":
				edits := make([]map[string]any, 64)
				for i := range edits {
					edits[i] = map[string]any{"path": fmt.Sprintf("f%d", i), "patch": strings.Repeat("a > b\n", 96)}
				}
				args.Set("edits", edits)
			case "schema":
				props := NewToolPropertiesMap()
				for i := range 20 {
					fields := NewToolPropertiesMap()
					fields.Set("path", ToolProperty{Type: PropertyType{"string"}, Description: "Source path"})
					fields.Set("line", ToolProperty{Type: PropertyType{"integer"}})
					props.Set(fmt.Sprintf("edit_%d", i), ToolProperty{Type: PropertyType{"object"}, Properties: fields, Required: []string{"path"}})
				}
				payload = props
			}
			example, err := payload.MarshalJSON()
			if err != nil || !json.Valid(example) {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if dst, err := payload.MarshalJSON(); err != nil || len(dst) != len(example) {
					b.Fatal(err)
				}
			}
		})
	}
}
