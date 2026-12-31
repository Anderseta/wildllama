package server

import (
	"context"
	"errors"
	"log/slog"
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

func TestPromptMediaWindowEdges(t *testing.T) {
	// Counts fall within a window but can jump up when images are
	// renumbered. Equal counts must favor the earliest legal cut.
	counts := []int{90, 80, 70, 85, 70, 60, 80, 50, 50, 65, 30}
	msgs := make([]api.Message, len(counts))
	for i := range msgs {
		msgs[i] = api.Message{Role: "user", Content: "question"}
		if i%3 == 2 {
			msgs[i].Images = []api.ImageData{[]byte("picture")}
		}
	}
	m := &Model{Config: testConfigWithRenderer("qwen3.5")}
	for budget := 29; budget <= 90; budget++ {
		want := 0
		for want < len(counts)-1 && counts[want] > budget {
			want++
		}
		sizer := promptSizer{allowMediaWindows: true}
		got, err := sizer.fittingStart(t.Context(), msgs, budget, func(valid []bool) int {
			return sizer.monotonicLimit(m, msgs, false, valid)
		}, func(i int) (int, error) {
			if budget < counts[5] && (i == 3 || i == 4) {
				t.Fatalf("budget %d: rendered unnecessary cut %d", budget, i)
			}
			return counts[i], nil
		})
		if err != nil || got != want {
			t.Fatalf("budget %d: cut %d, want %d, err %v", budget, got, want, err)
		}
	}
}

func BenchmarkPromptMediaWindowEdges(b *testing.B) {
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(previous) })
	for _, tc := range []struct {
		name         string
		spacing, cut int
	}{{"every-turn", 1, 40}, {"every-third", 3, 40}, {"one-cut", 1, 2}, {"fits", 1, 0}} {
		b.Run(tc.name, func(b *testing.B) {
			m, msgs := windowHistory(b, 24, true, true)
			// Each round contains a user, a tool call and its result.
			for i := 1; i < len(msgs)-1; i += 3 * tc.spacing {
				msgs[i].Images = []api.ImageData{[]byte("picture")}
			}
			want, err := renderPrompt(m, promptMessagesFrom(msgs, tc.cut), nil, nil)
			if err != nil {
				b.Fatal(err)
			}
			opts := &api.Options{}
			media, err := estimateChatMedia(b.Context(), m, msgs, true, opts)
			if err != nil {
				b.Fatal(err)
			}
			opts.NumCtx = len(want) + media.at(tc.cut)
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
				b.Fatal("wrong retained history")
			}
			b.ReportMetric(float64(calls)/float64(b.N), "probes/op")
		})
	}
}

func imageToolHistory(t testing.TB) (*Model, []api.Message) {
	t.Helper()
	m, msgs := windowHistory(t, 24, true, true)
	m.projectorMetadata = projectorModel("qwen2vl", nil).projectorMetadata
	image := budgetPNG(t, 3584, 2)
	for i := range msgs {
		switch msgs[i].Role {
		case "user":
			msgs[i].Images = []api.ImageData{image}
		case "tool":
			msgs[i].Content = "ok"
		}
	}
	return m, msgs
}

func TestPromptMediaAdmission(t *testing.T) {
	m, msgs := imageToolHistory(t)
	media, err := estimateChatMedia(t.Context(), m, msgs, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	// A zero text count must allow an exact media-only fit, including
	// the tool group immediately after the last discarded picture.
	cut := len(msgs) - 6
	opts := &api.Options{Runner: api.Runner{NumCtx: media.at(cut)}}
	want := promptMessagesFrom(msgs, cut)
	rendered, err := renderPrompt(m, want, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	calls := 0
	count := func(context.Context, string) (int, error) { calls++; return 0, nil }
	got, images, err := chatPrompt(t.Context(), m, count, opts, msgs, nil, nil, true)
	if err != nil || got != rendered || len(images) != 2 || calls != 2 {
		t.Fatalf("exact media fit: calls=%d images=%d err=%v", calls, len(images), err)
	}
	// If even the newest picture is too large, still count the last
	// legal candidate and retain the pinned instructions.
	opts.NumCtx = media.at(len(msgs)-1) - 1
	r := &windowSizingRunner{model: m}
	selected, _, err := truncateNativeChatMessages(t.Context(), m, r, opts, &llm.ChatRequest{Messages: msgs}, true, "", nil)
	if err != nil || !reflect.DeepEqual(selected, promptMessagesFrom(msgs, len(msgs)-1)) || r.calls != 2 {
		t.Fatalf("oversized final image: calls=%d selected=%d err=%v", r.calls, len(selected), err)
	}
}

func BenchmarkPromptMediaAdmission(b *testing.B) {
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(previous) })
	m, msgs := imageToolHistory(b)
	media, err := estimateChatMedia(b.Context(), m, msgs, false, nil)
	if err != nil {
		b.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		cut  int
	}{{"recent", len(msgs) - 4}, {"half", 37}, {"fits", 0}} {
		b.Run(tc.name, func(b *testing.B) {
			want := promptMessagesFrom(msgs, tc.cut)
			p, err := renderPrompt(m, want, nil, nil)
			if err != nil {
				b.Fatal(err)
			}
			opts := &api.Options{Runner: api.Runner{NumCtx: len(p) + media.at(tc.cut)}}
			r := &windowSizingRunner{model: m}
			req := &llm.ChatRequest{Messages: msgs}
			var got []api.Message
			b.ReportAllocs()
			for b.Loop() {
				got, _, err = truncateNativeChatMessages(b.Context(), m, r, opts, req, true, "", nil)
				if err != nil {
					b.Fatal(err)
				}
			}
			if !reflect.DeepEqual(got, want) {
				b.Fatal("wrong retained history")
			}
			b.ReportMetric(float64(r.calls)/float64(b.N), "probes/op")
		})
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
