package server

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func mediaWindowHistory(t testing.TB, rounds int) (*Model, []api.Message) {
	t.Helper()
	m, msgs := windowHistory(t, rounds, true, true)
	for _, i := range []int{1, 1 + rounds/2*3} {
		msgs[i].Images = []api.ImageData{[]byte("first"), []byte("second")}
	}
	return m, msgs
}

func TestNativeWindowPriorMediaMatchesLinear(t *testing.T) {
	m, msgs := mediaWindowHistory(t, 18)
	original := slices.Clone(msgs)
	slow := *m
	slow.metadata = ggufMetadata{KV: map[string]any{"general.architecture": "qwen35", "tokenizer.chat_template": "custom"}}
	opts := &api.Options{}
	media, err := estimateChatMedia(t.Context(), m, msgs, false, opts)
	if err != nil {
		t.Fatal(err)
	}
	r := &windowSizingRunner{model: m}
	req := &llm.ChatRequest{Messages: msgs}
	for i, legal := range promptTruncationStarts(msgs) {
		if !legal {
			continue
		}
		p, err := renderPrompt(m, promptMessagesFrom(msgs, i), nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, offset := range []int{-1, 0, 1} {
			opts.NumCtx = len(p) + media.at(i) + offset
			want, _, err := truncateNativeChatMessages(t.Context(), &slow, r, opts, req, true, "", nil)
			if err != nil {
				t.Fatal(err)
			}
			r.calls = 0
			got, _, err := truncateNativeChatMessages(t.Context(), m, r, opts, req, true, "", nil)
			if err != nil || !reflect.DeepEqual(got, want) {
				t.Fatalf("cut=%d budget=%d got=%d want=%d err=%v", i, opts.NumCtx, len(got), len(want), err)
			}
			if r.calls > 12 {
				t.Fatalf("costly search at %d: %d probes", i, r.calls)
			}
		}
	}
	if !reflect.DeepEqual(msgs, original) {
		t.Fatal("history modified")
	}
}

func TestNativeWindowEarlierMediaCustomCounter(t *testing.T) {
	m, msgs := windowHistory(t, 24, false, false)
	msgs[17].Images = []api.ImageData{[]byte("earlier")}
	r := &variableMediaCost{windowSizingRunner{model: m}}
	opts := &api.Options{Runner: api.Runner{NumCtx: 50000}}
	got, _, err := truncateNativeChatMessages(t.Context(), m, r, opts, &llm.ChatRequest{Messages: msgs}, true, "", nil)
	if err != nil || len(got) != 19 {
		t.Fatalf("expected earliest fit with variable media prices, got=%d err=%v", len(got), err)
	}
}

func TestPromptMediaWindowsPinnedQwen(t *testing.T) {
	for _, name := range []string{"qwen3.5", "qwen3.8", "qwen3-vl-instruct", "qwen3-vl-thinking"} {
		m, msgs := mediaWindowHistory(t, 18)
		m.Config = testConfigWithRenderer(name)
		msgs = slices.Insert(msgs, 1, api.Message{Role: "developer", Content: "Keep this."})
		opts := &api.Options{}
		media, err := estimateChatMedia(t.Context(), m, msgs, true, opts)
		if err != nil {
			t.Fatal(err)
		}
		for i, legal := range promptTruncationStarts(msgs) {
			if !legal || i < 3 {
				continue
			}
			selected := promptMessagesFrom(msgs, i)
			want, err := renderPrompt(m, selected, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			expectedMedia, err := promptMedia(m, selected)
			if err != nil {
				t.Fatal(err)
			}
			opts.NumCtx = len(want) + media.at(i)
			count := func(_ context.Context, p string) (int, error) { return len(p), nil }
			got, attachments, err := chatPrompt(t.Context(), m, count, opts, msgs, nil, nil, true)
			if err != nil || got != want || !reflect.DeepEqual(attachments, expectedMedia) {
				t.Fatalf("renderer=%s cut=%d changed prompt or media: %v", name, i, err)
			}
		}
	}
}

func TestPromptMediaWindowsStopOnCounterError(t *testing.T) {
	m, msgs := mediaWindowHistory(t, 18)
	opts := &api.Options{Runner: api.Runner{NumCtx: 100}}
	calls := 0
	stop := errors.New("stop")
	count := func(_ context.Context, p string) (int, error) {
		calls++
		switch calls {
		case 3:
			return 1, nil
		case 4:
			return 0, stop
		}
		return len(p), nil
	}
	m.ProjectorPaths = nil
	_, _, err := chatPrompt(t.Context(), m, count, opts, msgs, nil, nil, true)
	if !errors.Is(err, stop) || calls != 4 {
		t.Fatalf("calls=%d err=%v", calls, err)
	}
}

func BenchmarkPromptWindowReuse(b *testing.B) {
	for _, name := range []string{"media", "developer", "vl", "plain", "fits"} {
		b.Run(name, func(b *testing.B) {
			m, msgs := windowHistory(b, 64, true, false)
			switch name {
			case "media":
				m, msgs = mediaWindowHistory(b, 64)
			case "developer":
				msgs = slices.Insert(msgs, 1, api.Message{Role: "developer", Content: "Keep this."})
			case "vl":
				m.Config = testConfigWithRenderer("qwen3-vl-thinking")
			}
			cut := len(msgs) - 3*14 - 1
			if name == "fits" {
				cut = 0
			}
			want, err := renderPrompt(m, promptMessagesFrom(msgs, cut), nil, nil)
			if err != nil {
				b.Fatal(err)
			}
			opts := &api.Options{}
			media, err := estimateChatMedia(b.Context(), m, msgs, true, opts)
			if err != nil {
				b.Fatal(err)
			}
			opts.NumCtx = len(want) + media.at(cut)
			calls := 0
			count := func(_ context.Context, p string) (int, error) { calls++; return len(p), nil }
			var got string
			b.ReportAllocs()
			for b.Loop() {
				got, _, err = chatPrompt(b.Context(), m, count, opts, msgs, nil, nil, true)
				if err != nil {
					b.Fatal(err)
				}
			}
			if got != want {
				b.Fatal("wrong fit")
			}
			b.ReportMetric(float64(calls)/float64(b.N), "probes/op")
		})
	}
}
