package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"io"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/require"
)

func projectorModel(kind string, values map[string]int) *Model {
	kv := map[string]any{"general.architecture": "clip", "clip.vision.projector_type": kind}
	for key, value := range values {
		encoded, _ := json.Marshal(value)
		kv["clip.vision."+key] = json.Number(encoded)
	}
	return &Model{ProjectorPaths: []string{"projector.gguf"}, projectorMetadata: []ggufMetadata{{KV: kv}}}
}

func TestProjectorImageBudgetUsesDimensionsAndModel(t *testing.T) {
	qwen := projectorModel("qwen2vl", map[string]int{"patch_size": 14, "spatial_merge_size": 2})
	small, large := projectorImageTokens(qwen, 224, 224, 0), projectorImageTokens(qwen, 2048, 2048, 0)
	if small != 66 || large != 4098 {
		t.Fatalf("Qwen budgets small=%d large=%d", small, large)
	}
	gemma := projectorModel("gemma3", map[string]int{"image_size": 896, "patch_size": 14})
	if value := projectorImageTokens(gemma, 2048, 2048, 0); value != 256 {
		t.Fatalf("Gemma budget = %d", value)
	}
	pixtral := projectorModel("pixtral", map[string]int{"patch_size": 16, "preproc_image_size": 1024})
	if value := projectorImageTokens(pixtral, 1024, 768, 0); value != 3122 {
		t.Fatalf("Pixtral budget = %d", value)
	}
	unknown := projectorModel("future", nil)
	if value := projectorImageTokens(unknown, 0, 0, 0); value < 4096 {
		t.Fatalf("unknown budget = %d", value)
	}
}

func TestProjectorEmbeddedVisionUsesInputBudgetAndNoShift(t *testing.T) {
	var pngData bytes.Buffer
	require.NoError(t, png.Encode(&pngData, image.NewRGBA(image.Rect(0, 0, 256, 256))))
	messages := []api.Message{{Role: "user", Images: []api.ImageData{pngData.Bytes()}}, {Role: "user", Content: "next"}}
	for _, tc := range []struct {
		arch string
		want int
	}{
		{"qwen35moe", 66}, {"qwen3vl", 1026}, {"gemma3", 256}, {"gemma4", 72}, {"unsupported", 0},
	} {
		t.Run(tc.arch, func(t *testing.T) {
			md := ggufMetadata{KV: map[string]any{
				"general.architecture":          tc.arch,
				tc.arch + ".vision.block_count": json.Number("1"),
				tc.arch + ".vision.image_size":  json.Number("1024"),
				tc.arch + ".vision.patch_size":  json.Number("16"),
			}}
			m := &Model{ModelPath: "inline.gguf", metadata: md}
			for _, legacy := range []bool{false, true} {
				budget, err := estimateChatMedia(t.Context(), m, messages, legacy, nil)
				require.NoError(t, err)
				require.Equal(t, tc.want, budget.at(0))
				require.Zero(t, budget.at(1))
			}
			require.Equal(t, tc.want == 0, launchContextShift(new(true), m))
			delete(md.KV, tc.arch+".vision.block_count")
			require.True(t, launchContextShift(nil, m))
			budget, err := estimateChatMedia(t.Context(), m, messages, false, nil)
			require.NoError(t, err)
			require.Zero(t, budget.at(0))
		})
	}
}

func TestProjectorOnlyActiveFileContributesModalitiesAndBudget(t *testing.T) {
	m := projectorModel("gemma3", map[string]int{"patch_size": 14, "image_size": 896})
	m.ProjectorPaths = append(m.ProjectorPaths, "inactive.gguf")
	m.projectorMetadata = append(m.projectorMetadata, ggufMetadata{KV: map[string]any{
		"general.architecture": "clip", "clip.has_audio_encoder": true, "clip.has_vision_encoder": false,
	}})
	require.NoError(t, m.CheckCapabilities(model.CapabilityVision))
	require.Error(t, m.CheckCapabilities(model.CapabilityAudio))
	m.projectorMetadata[0], m.projectorMetadata[1] = m.projectorMetadata[1], m.projectorMetadata[0]
	require.NoError(t, m.CheckCapabilities(model.CapabilityAudio))
	require.Error(t, m.CheckCapabilities(model.CapabilityVision))
	require.NotEqual(t, 256, projectorImageTokens(m, 224, 224, 0))
	delete(m.projectorMetadata[0].KV, "clip.has_vision_encoder")
	m.projectorMetadata[0].KV["clip.projector_type"] = "gemma3nv"
	require.NoError(t, m.CheckCapabilities(model.CapabilityVision))
	require.Error(t, m.CheckCapabilities(model.CapabilityAudio))
}

type mediaCounterRunner struct {
	llm.LlamaServer
	count int
	calls int
}

func (r *mediaCounterRunner) ChatMediaTokenCount(context.Context, llm.ChatRequest) (int, error) {
	r.calls++
	return r.count, nil
}

func TestNativeMediaBudgetPrefersBackendCounter(t *testing.T) {
	runner := &mediaCounterRunner{LlamaServer: &mockRunner{TemplateFn: func(context.Context, llm.ChatRequest) (string, error) { return "text", nil }}, count: 2100}
	req := llm.ChatRequest{Messages: []api.Message{{Role: "user", Content: "old"}, {Role: "user", Content: "current"}}}
	msgs, _, err := truncateNativeChatMessages(t.Context(), projectorModel("qwen2vl", nil), runner, &api.Options{Runner: api.Runner{NumCtx: 2000}}, &req, true, "", nil)
	if err != nil || len(msgs) != 1 || msgs[0].Content != "current" || runner.calls != 2 {
		t.Fatalf("retained=%v calls=%d err=%v", msgs, runner.calls, err)
	}
}

func TestNativeMediaRejectsNegativeTokenCount(t *testing.T) {
	runner := &mediaCounterRunner{LlamaServer: &mockRunner{TemplateFn: func(context.Context, llm.ChatRequest) (string, error) { return "text", nil }}, count: -1}
	req := llm.ChatRequest{Messages: []api.Message{{Role: "user", Content: "prior"}, {Role: "user", Content: "hello", Images: []api.ImageData{{1}}}}}
	if _, _, err := truncateNativeChatMessages(t.Context(), projectorModel("qwen2vl", nil), runner, &api.Options{Runner: api.Runner{NumCtx: 2000}}, &req, true, "", nil); err == nil || runner.calls != 1 {
		t.Fatalf("negative media count: calls=%d err=%v", runner.calls, err)
	}
}

func TestNativeMediaBudgetReadsImageHeadersAndHonorsCancellation(t *testing.T) {
	var buffer bytes.Buffer
	if err := png.Encode(&buffer, image.NewRGBA(image.Rect(0, 0, 224, 224))); err != nil {
		t.Fatal(err)
	}
	msgs := []api.Message{{Role: "developer", Images: []api.ImageData{buffer.Bytes()}}, {Role: "user", Images: []api.ImageData{buffer.Bytes()}}, {Role: "user", Content: "continue"}}
	m := projectorModel("qwen2vl", map[string]int{"patch_size": 14})
	for _, legacy := range []bool{true, false} {
		budget, err := estimateChatMedia(t.Context(), m, msgs, legacy, nil)
		if err != nil || budget.at(0) != 132 || budget.at(1) != 132 || budget.at(2) != 66 {
			t.Fatalf("legacy=%v budget=%+v err=%v", legacy, budget, err)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := estimateChatMedia(ctx, m, msgs, false, nil); err != context.Canceled {
		t.Fatal(err)
	}
}

func TestProjectorBudgetsWithLargeMetadata(t *testing.T) {
	maxInt := int(^uint(0) >> 1)
	m := projectorModel("internvl", map[string]int{"image_size": 224, "patch_size": 14, "preproc_max_tiles": maxInt})
	if got := projectorImageTokens(m, 0, 0, 0); got != 256*257+32 {
		t.Errorf("tile budget=%d", got)
	}
	m = projectorModel("qwen2vl", map[string]int{"image_max_pixels": maxInt})
	if got := projectorImageTokens(m, 224, 224, 0); got != 66 {
		t.Errorf("maximum pixel budget=%d", got)
	}
	m = projectorModel("qwen2vl", map[string]int{"patch_size": 1 << 30, "spatial_merge_size": 4, "image_max_pixels": 4096})
	if got := projectorImageTokens(m, 224, 224, 0); got < 10 || got > 4098 {
		t.Errorf("invalid patch budget=%d", got)
	}
}

func TestQwen4InstalledProjectorBudget(t *testing.T) {
	m := projectorModel("", map[string]int{"image_size": 768, "patch_size": 16, "spatial_merge_size": 2})
	delete(m.projectorMetadata[0].KV, "clip.vision.projector_type")
	m.projectorMetadata[0].KV["clip.projector_type"] = "qwen3vl_merger"
	for size, want := range map[int]int{256: 66, 512: 258, 1024: 1026, 2048: 4098, 3072: 4098} {
		if got := projectorImageTokens(m, size, size, 0); got != want {
			t.Errorf("%d: got %d want %d", size, got, want)
		}
	}
}

type exactMediaCounter struct {
	llm.LlamaServer
	calls int
}

func (c *exactMediaCounter) CountChatInput(context.Context, llm.ChatRequest) (int, bool, error) {
	c.calls++
	return 64, true, nil
}

type combinedMediaCounter struct {
	*nativeChatCombinedCounter
	calls, partialCalls int
	count               int
	ok                  bool
	err                 error
	cancel              context.CancelFunc
}

func (r *combinedMediaCounter) CountChatInput(context.Context, llm.ChatRequest) (int, bool, error) {
	r.calls++
	if r.cancel != nil {
		r.cancel()
	}
	return r.count, r.ok, r.err
}

func (c *combinedMediaCounter) ChatMediaTokenCount(context.Context, llm.ChatRequest) (int, error) {
	c.partialCalls++
	return 1, nil
}

func TestStrictMediaBudgetDoesNotDependOnProjectorEstimate(t *testing.T) {
	for _, model := range []*Model{nil, projectorModel("qwen3vl_merger", nil)} {
		runner := &combinedMediaCounter{nativeChatCombinedCounter: &nativeChatCombinedCounter{}, count: 64, ok: true}
		req := llm.ChatRequest{Messages: []api.Message{{Role: "user", Content: "describe", Images: []api.ImageData{{1}}}}}
		ctx := context.WithValue(t.Context(), strictBudgetKey{}, 63)
		_, _, err := truncateNativeChatMessages(ctx, model, runner, &api.Options{Runner: api.Runner{NumCtx: 512}}, &req, true, "", nil)
		if err == nil || runner.calls != 1 || runner.partialCalls != 0 || runner.countCalls != 0 {
			t.Errorf("full count calls=%d partial=%d err=%v", runner.calls, runner.partialCalls, err)
		}
	}
}

func TestStrictMediaBudgetCountsRenderedInputOnce(t *testing.T) {
	runner := &exactMediaCounter{LlamaServer: &mockRunner{}}
	req := llm.ChatRequest{Messages: []api.Message{{Role: "user", Content: "describe", Images: []api.ImageData{{1}}}}}
	ctx := context.WithValue(t.Context(), strictBudgetKey{}, 64)
	msgs, _, err := truncateNativeChatMessages(ctx, projectorModel("qwen3vl_merger", nil), runner, &api.Options{Runner: api.Runner{NumCtx: 512}}, &req, true, "", nil)
	if err != nil || len(msgs) != 1 || runner.calls != 1 {
		t.Fatalf("calls=%d len=%d err=%v", runner.calls, len(msgs), err)
	}
}

func TestStrictMediaBudgetFallbackAndCancellation(t *testing.T) {
	for _, name := range []string{"older", "invalid", "failed", "cancelled", "smaller-context", "already-cancelled"} {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.WithValue(t.Context(), strictBudgetKey{}, 8))
			defer cancel()
			text := &nativeChatCombinedCounter{}
			runner := &combinedMediaCounter{nativeChatCombinedCounter: text, ok: true}
			req := llm.ChatRequest{Messages: []api.Message{{Role: "user", Content: "describe", Images: []api.ImageData{{1}}}}}
			limit, wantCalls, wantFallback := 8, 1, 0
			upstream := errors.New("projector error")
			switch name {
			case "older":
				runner.ok, wantFallback = false, 1
			case "failed":
				runner.err = upstream
			case "cancelled":
				runner.count, runner.cancel = 8, cancel
			case "already-cancelled":
				cancel()
				wantCalls = 0
			case "smaller-context":
				runner.count, limit = 8, 7
			}
			got, _, err := truncateNativeChatMessages(ctx, nil, runner, &api.Options{Runner: api.Runner{NumCtx: limit}}, &req, true, "", nil)
			if runner.calls != wantCalls || runner.partialCalls != wantFallback || text.countCalls != wantFallback {
				t.Fatalf("counts full=%d text=%d media=%d", runner.calls, text.countCalls, runner.partialCalls)
			}
			switch name {
			case "older":
				if err != nil || len(got) != 1 || len(got[0].Images) != 1 {
					t.Fatalf("legacy fallback: %v, %v", got, err)
				}
			case "failed":
				if !errors.Is(err, upstream) {
					t.Fatal(err)
				}
			case "cancelled", "already-cancelled":
				if !errors.Is(err, context.Canceled) {
					t.Fatal(err)
				}
			case "smaller-context":
				var status api.StatusError
				if !errors.As(err, &status) || status.StatusCode != 400 {
					t.Fatal(err)
				}
			default:
				if err == nil {
					t.Fatal("accepted invalid native count")
				}
			}
		})
	}
}

func TestQwen4VisionGridMatchesNativeResize(t *testing.T) {
	m := projectorModel("qwen3vl_merger", map[string]int{"patch_size": 16, "spatial_merge_size": 2})
	for _, tc := range []struct{ w, h, minimum, want int }{
		{256, 256, 1024, 1026}, {256, 256, 0, 66}, {272, 304, 0, 82},
		{320, 160, 1024, 46*23 + 2}, {4096, 2048, 0, 90*45 + 2}, {32, 32, 0, 11},
	} {
		if n := projectorImageTokens(m, tc.w, tc.h, tc.minimum); n != tc.want {
			t.Errorf("%+v got %d", tc, n)
		}
	}
	m.metadata.KV = map[string]any{"general.architecture": "qwen4exp"}
	var imageBytes bytes.Buffer
	if err := png.Encode(&imageBytes, image.NewRGBA(image.Rect(0, 0, 256, 256))); err != nil {
		t.Fatal(err)
	}
	opts := &api.Options{}
	opts.RunnerEnv = map[string]string{"WILDLLAMA_QWEN4_VISION_DETAIL": "1"}
	budget, err := estimateChatMedia(t.Context(), m, []api.Message{{Role: "user", Images: []api.ImageData{imageBytes.Bytes()}}}, false, opts)
	if err != nil || budget.at(0) != 1026 {
		t.Fatal(budget, err)
	}
}

func budgetPNG(t testing.TB, width int, shade byte) api.ImageData {
	t.Helper()
	var buf bytes.Buffer
	img := image.NewRGBA(image.Rect(0, 0, width, 128))
	img.SetRGBA(1, 2, color.RGBA{R: shade, A: 255})
	require.NoError(t, png.Encode(&buf, img))
	return buf.Bytes()
}

func TestChatMediaBudgetMixedGeometry(t *testing.T) {
	first := budgetPNG(t, 224, 1)
	second := budgetPNG(t, 224, 2)
	require.NotEqual(t, first, second)
	bad := bytes.Clone(first)
	bad[32] ^= 1 // Break the IHDR checksum without changing dimensions.
	var photo bytes.Buffer
	require.NoError(t, jpeg.Encode(&photo, image.NewRGBA(image.Rect(0, 0, 347, 271)), nil))
	input := []api.Message{
		{Role: "user", Images: []api.ImageData{first, second}},
		{Role: "developer", Images: []api.ImageData{bad, first[:32]}},
		{Role: "user", Images: []api.ImageData{photo.Bytes(), photo.Bytes(), budgetPNG(t, 321, 7)}},
		{Role: "user", Images: []api.ImageData{first, nil, second}},
	}
	for _, kind := range []string{"qwen2vl", "gemma3", "gemma3n", "gemma4v", "pixtral", "internvl", "future"} {
		m := projectorModel(kind, map[string]int{"image_size": 224})
		budget, err := estimateChatMedia(t.Context(), m, input, false, nil)
		require.NoError(t, err)
		for start := range input {
			want := 0
			for i, msg := range input {
				if i < start && msg.Role != "developer" {
					continue
				}
				for _, data := range msg.Images {
					cfg, _, err := image.DecodeConfig(io.LimitReader(bytes.NewReader(data), 128<<10))
					if err != nil {
						cfg = image.Config{}
					}
					want += projectorImageTokens(m, cfg.Width, cfg.Height, 0)
				}
			}
			require.Equal(t, want, budget.at(start), "kind=%s start=%d", kind, start)
		}
	}
}

func BenchmarkChatMediaGeometry(b *testing.B) {
	for _, tc := range []struct {
		name, kind string
		count      int
		vary       bool
	}{
		{"single", "qwen2vl", 1, false},
		{"screenshots", "qwen2vl", 24, false},
		{"mixed", "qwen2vl", 24, true},
		{"fixed", "gemma3", 24, true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			m := projectorModel(tc.kind, map[string]int{"patch_size": 14, "image_size": 896})
			input := make([]api.Message, tc.count)
			for i := range input {
				width := 224
				if tc.vary {
					width += i * 11
				}
				input[i] = api.Message{Role: "user", Images: []api.ImageData{budgetPNG(b, width, byte(i))}}
			}
			b.ReportAllocs()
			for b.Loop() {
				budget, err := estimateChatMedia(b.Context(), m, input, false, nil)
				if err != nil || budget.at(0) <= 0 {
					b.Fatalf("budget %v err %v", budget, err)
				}
			}
		})
	}
}
