package api

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"reflect"
	"testing"
)

func TestMessageInlineImages(t *testing.T) {
	type plain Message
	image := base64.StdEncoding.EncodeToString(bytes.Repeat([]byte{0, 254, 255, 78, 19}, 1103))
	for _, raw := range []string{
		`{"role":"user","content":"Olá\n<image>\\\"","images":["` + image + `"]}`,
		`{"content":"abc\u003C\u0026","images":["","` + image + `","AA==","AAA="],"role":"user"}`,
		`{"role":"user","content":"","images":["` + image + `"]}`,
		`{"role":"user","content":"\ud83d\udc0d","images":["` + image + `"]}`,
		`{"role":"user","content":"text","images":["` + image + `"],"tool_name":"f"}`,
		`{"role":"user","content":"text","images":["` + image + `"],"images":["YQ=="]}`,
		`{"role":"user","content":"text","images":["` + image + `",null]}`,
		`{"role":"user","content":"text","images":["` + image + `","\/w=="]}`,
		`{"role":"user","content":"text","images":["` + image + `","bad!"]}`,
		`{"role":"user","content":"text","images":["` + image + `","AA=\n="]}`,
		`{"role":"user","content":"text","images":["` + image + `","AAAA` + "\r\n\r\n" + `"]}`,
		`{"content":"头","images":["` + image + `"],"role":"assistant"}`,
	} {
		var want plain
		expected := json.Unmarshal([]byte(raw), &want)
		var got Message
		wire := []byte(raw)
		err := got.UnmarshalJSON(wire)
		clear(wire)
		if (err != nil) != (expected != nil) || (err == nil && !reflect.DeepEqual(got, Message(want))) {
			t.Fatalf("image turn mismatch, ending %q: %v, expected %v", raw[len(raw)-27:], err, expected)
		}
	}
}

func BenchmarkChatImageBinding(b *testing.B) {
	image := base64.StdEncoding.EncodeToString(bytes.Repeat([]byte("media"), 65536))
	for _, tc := range []struct {
		name, wire string
		n          int
	}{
		{"native", `{"role":"user","content":"Explique\nesta imagem.","images":["` + image + `"]}`, 1},
		{"sorted", `{"content":"Compare.","images":["` + image + `","` + image + `"],"role":"user"}`, 2},
		{"extra", `{"role":"user","content":"Veja.","images":["` + image + `"],"tool_name":"f"}`, 1},
	} {
		b.Run(tc.name, func(b *testing.B) {
			data := []byte(`{"model":"vision","messages":[` + tc.wire + `]}`)
			b.ReportAllocs()
			for b.Loop() {
				var req ChatRequest
				if err := json.Unmarshal(data, &req); err != nil || len(req.Messages) != 1 || len(req.Messages[0].Images) != tc.n || len(req.Messages[0].Images[tc.n-1]) != 327680 {
					b.Fatal("image binding", err)
				}
			}
		})
	}
}
