package llm

import (
	"bytes"
	"encoding/base64"
	"testing"

	"github.com/ollama/ollama/api"
)

func webPFixture(t testing.TB) []byte {
	data, err := base64.StdEncoding.DecodeString("UklGRhwAAABXRUJQVlA4TA8AAAAvAAAAAAcQ/Y/+ByKi/wEA")
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestNativeMediaReuseWire(t *testing.T) {
	webp := webPFixture(t)
	req := ChatRequest{Messages: []api.Message{
		{Role: "assistant", Content: "history"},
		{Role: "user", Images: []api.ImageData{webp, []byte("ID3x"), {1, 2, 3}, bytes.Clone(webp)}},
	}}
	cached := req
	cached.EnableMediaReuse()
	wire := func(r ChatRequest, stream bool) []byte {
		body, err := (&llamaServerRunner{}).llamaServerChatRequest(r, stream)
		if err != nil {
			t.Fatal(err)
		}
		payload, err := encodeLlamaServerChatRequest(body)
		if err != nil {
			t.Fatal(err)
		}
		return payload.Bytes()
	}
	for i := range 4 {
		if i == 2 {
			cached.Messages = cached.Messages[1:]
			req.Messages = req.Messages[1:]
		}
		if !bytes.Equal(wire(req, i == 3), wire(cached, i == 3)) {
			t.Fatal("wire changed with media reuse")
		}
	}
	if !bytes.Equal(webp, webPFixture(t)) || req.mediaReuse != nil || len(cached.mediaReuse.images) != 1 {
		t.Fatal("unexpected attachment mutation or cache entry")
	}
	if got := cached.mediaReuse.size; got != len(webp)+cap(cached.mediaReuse.images[string(webp)]) {
		t.Fatalf("charged %d bytes", got)
	}
	// Updating bytes in place may not return a stale conversion.
	clear(webp[16:])
	if _, err := cached.mediaReuse.imageBytes(webp); err == nil || len(cached.mediaReuse.images) != 1 {
		t.Fatal("corrupt attachment reused or cached")
	}
}

func TestNativeMediaReuseLimits(t *testing.T) {
	src := webPFixture(t)
	for _, cache := range []*nativeMediaReuse{
		{size: maxNativeMediaReuse - len(src)},
		{images: map[string][]byte{"a": nil, "b": nil, "c": nil, "d": nil, "e": nil, "f": nil, "g": nil, "h": nil}},
	} {
		if png, err := cache.imageBytes(src); err != nil || len(png) == 0 {
			t.Fatal(err)
		}
		if _, ok := cache.images[string(src)]; ok {
			t.Fatal("exceeded reuse capacity")
		}
	}
}

func BenchmarkNativeWebPReuse(b *testing.B) {
	benchmarkWebPReuse(b, webPFixture(b))
}

func benchmarkWebPReuse(b *testing.B, image []byte) {
	msgs := []api.Message{{Role: "assistant", Content: "history"}, {Role: "user", Images: []api.ImageData{image}}}
	runner := &llamaServerRunner{}
	for _, mode := range []string{"original", "reuse"} {
		b.Run(mode, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				req := ChatRequest{Messages: msgs}
				if mode == "reuse" {
					req.EnableMediaReuse()
				}
				// Six sizing attempts and the final submission.
				for i := range 7 {
					body, err := runner.llamaServerChatRequest(req, i == 6)
					if err != nil {
						b.Fatal(err)
					}
					if _, err := encodeLlamaServerChatRequest(body); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}
