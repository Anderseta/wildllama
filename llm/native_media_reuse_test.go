package llm

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"testing"

	"github.com/ollama/ollama/api"
)

// Attach different RIFF padding to the same synthetic image so the
// content keys differ while the work per conversion stays constant.
func webPWithMetadata(t testing.TB, tag byte, size int) []byte {
	data := append(webPFixture(t), "JUNK"...)
	data = binary.LittleEndian.AppendUint32(data, uint32(size))
	data = append(data, bytes.Repeat([]byte{tag}, size)...)
	binary.LittleEndian.PutUint32(data[4:], uint32(len(data)-8))
	return data
}

func BenchmarkNativeMediaWindow(b *testing.B) {
	msgs := make([]api.Message, 10)
	for i := range msgs {
		msgs[i] = api.Message{Role: "user", Images: []api.ImageData{webPWithMetadata(b, byte(i), 64)}}
	}
	for _, tc := range []struct {
		name         string
		first, later int
	}{
		{"fits", 6, 6},
		{"scan", 10, 10},
		{"trimmed", 10, 2},
	} {
		b.Run(tc.name, func(b *testing.B) {
			runner := &llamaServerRunner{}
			var conversions int
			b.ReportAllocs()
			for b.Loop() {
				req := ChatRequest{Messages: msgs[:tc.first]}
				req.EnableMediaReuse()
				// Full history, repeated sizing and submission.
				for step := range 7 {
					if step > 0 {
						req.Messages = msgs[tc.first-tc.later : tc.first]
					}
					// Each candidate contains distinct images and none of
					// its admissions evicts a later item in that candidate.
					for _, msg := range req.Messages {
						if _, ok := req.mediaReuse.images[string(msg.Images[0])]; !ok {
							conversions++
						}
					}
					body, err := runner.llamaServerChatRequest(req, step == 6)
					if err != nil {
						b.Fatal(err)
					}
					if _, err := encodeLlamaServerChatRequest(body); err != nil {
						b.Fatal(err)
					}
				}
			}
			b.ReportMetric(float64(conversions)/float64(b.N), "conversions/op")
		})
	}
}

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

func TestNativeMediaReuseRetainsRecentHistory(t *testing.T) {
	cache := &nativeMediaReuse{}
	var images [10][]byte
	for i := range images {
		images[i] = webPWithMetadata(t, byte(i), 64)
	}
	check := func(data []byte) {
		t.Helper()
		want, err := llamaServerMediaBytes(data)
		if err != nil {
			t.Fatal(err)
		}
		got, err := cache.imageBytes(data)
		if err != nil || !bytes.Equal(got, want) {
			t.Fatalf("changed media bytes: %v", err)
		}
		size := 0
		for key, png := range cache.images {
			size += len(key) + cap(png)
		}
		if len(cache.images) > 8 || size > maxNativeMediaReuse || size != cache.size {
			t.Fatalf("entries=%d size=%d charged=%d", len(cache.images), size, cache.size)
		}
	}
	for range 2 {
		for _, data := range images {
			check(data)
		}
	}
	// Repeated scans wider than the cache should not evict every entry.
	for i, data := range images {
		if (cache.images[string(data)] != nil) != (i < 8) {
			t.Fatal("oversized scan displaced the working set")
		}
	}
	// Keep a pinned early turn and the two newest ones during sizing.
	for range 2 {
		for _, i := range []int{0, 8, 9} {
			check(bytes.Clone(images[i]))
			if cache.images[string(images[i])] == nil {
				t.Fatalf("repeated image %d is not cached", i)
			}
		}
	}
	if cache.images[string(images[1])] != nil || cache.images[string(images[2])] != nil {
		t.Fatal("retained stale history instead of recently used images")
	}
}

func TestNativeMediaReuseBytes(t *testing.T) {
	src := webPFixture(t)
	png, err := llamaServerMediaBytes(src)
	if err != nil {
		t.Fatal(err)
	}
	// The payload fits exactly, even if bytes.Buffer grew beyond its length.
	cache := &nativeMediaReuse{size: maxNativeMediaReuse - len(src) - len(png)}
	got, err := cache.imageBytes(src)
	if err != nil || !bytes.Equal(got, png) || cap(cache.images[string(src)]) != len(png) || cache.size != maxNativeMediaReuse {
		t.Fatalf("missed exact fit: %d bytes, %v", cache.size, err)
	}

	cache = &nativeMediaReuse{}
	old := webPWithMetadata(t, 1, maxNativeMediaReuse/2)
	next := webPWithMetadata(t, 2, maxNativeMediaReuse/2)
	tooBig := webPWithMetadata(t, 3, maxNativeMediaReuse-64)
	for _, image := range [][]byte{old, next, next, tooBig, tooBig} {
		if got, err := cache.imageBytes(image); err != nil || !bytes.Equal(got, png) {
			t.Fatal("wrong conversion under byte pressure", err)
		}
	}
	if len(cache.images) != 1 || cache.images[string(next)] == nil || cache.size != len(next)+cap(cache.images[string(next)]) {
		t.Fatal("incorrect admission or byte charge")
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
