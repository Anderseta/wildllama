package server

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

const loraTestWeight = "blk.0.attn_output.weight"

func loraMetadata(t testing.TB, kv gguftest.KV, tensors []*gguftest.Tensor) *gguf.Metadata {
	t.Helper()
	f, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if err := errors.Join(gguftest.Write(f, kv, tensors), f.Close()); err != nil {
		t.Fatal(err)
	}
	m, err := gguf.ReadFileMetadata(f.Name(), 1)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestLoRAMultipleTargets(t *testing.T) {
	const arch = "muse-glimmer"
	kv, adapter := loraTestAdapter(arch)
	const second = "blk.2.ffn_up.weight"
	adapter = append(adapter,
		loraTestTensor(second+".lora_b", gguf.TensorTypeF16, 4, 8, 1),
		loraTestTensor(second+".lora_a", gguf.TensorTypeF16, 16, 4, 1, 1))
	a := loraMetadata(t, kv, adapter)
	for _, tc := range []struct {
		name  string
		shape []uint64
		valid bool
	}{
		{"both", []uint64{16, 8, 1, 1}, true},
		{"missing", nil, false},
		{"expert bank", []uint64{16, 8, 2}, false},
		{"vector", []uint64{16}, false},
		{"mismatch", []uint64{16, 4}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base := []*gguftest.Tensor{loraTestTensor(loraTestWeight, gguf.TensorTypeF32, 256, 8)}
			if tc.shape != nil {
				base = append(base, loraTestTensor(second, gguf.TensorTypeF32, tc.shape...))
			}
			m := loraMetadata(t, gguftest.KV{"general.architecture": arch}, base)
			if err := validateGGUFLoRA(m, a); (err == nil) != tc.valid || (err != nil && !strings.Contains(err.Error(), second)) {
				t.Fatalf("valid=%t: %v", tc.valid, err)
			}
		})
	}
}

func BenchmarkLoRAProjectionCheck(b *testing.B) {
	const arch = "muse-glimmer"
	const n = 1024
	var weights []*gguftest.Tensor
	for i := range n {
		weights = append(weights, loraTestTensor(fmt.Sprintf("blk.%d.attn_output.weight", i), gguf.TensorTypeF16, 4, 8))
	}
	base := loraMetadata(b, gguftest.KV{"general.architecture": arch}, weights)
	for _, size := range []int{1, 32, 256} {
		b.Run(fmt.Sprint(size), func(b *testing.B) {
			kv, _ := loraTestAdapter(arch)
			var tensors []*gguftest.Tensor
			for i := range size {
				name := weights[n-1-i*n/size].Name
				tensors = append(tensors, loraTestTensor(name+".lora_a", gguf.TensorTypeF16, 4, 2), loraTestTensor(name+".lora_b", gguf.TensorTypeF16, 2, 8))
			}
			adapter := loraMetadata(b, kv, tensors)
			b.ReportAllocs()
			for b.Loop() {
				if err := validateGGUFLoRA(base, adapter); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func loraTestTensor(name string, typ gguf.TensorType, shape ...uint64) *gguftest.Tensor {
	t := &gguftest.Tensor{Name: name, Type: typ, Shape: shape}
	t.WriterTo = bytes.NewReader(make([]byte, t.Size()))
	return t
}

func loraTestAdapter(arch string) (gguftest.KV, []*gguftest.Tensor) {
	return gguftest.KV{
		"general.architecture": arch,
		"general.type":         "adapter",
		"adapter.type":         "lora",
		"adapter.lora.alpha":   float32(0),
	}, []*gguftest.Tensor{
		loraTestTensor(loraTestWeight+".lora_a", gguf.TensorTypeF32, 256, 2),
		loraTestTensor(loraTestWeight+".lora_b", gguf.TensorTypeF32, 2, 8),
	}
}

// An error response can reach the caller just before the create worker
// releases the destination. Wait for it before reusing the same name.
func waitForLoRAWriter(t *testing.T, name string) {
	t.Helper()
	release, err := acquirePullTarget(t.Context(), model.ParseName(name), nil)
	if err != nil {
		t.Fatal(err)
	}
	release()
}

func TestCreateLocalGGUFLoRA(t *testing.T) {
	gin.SetMode(gin.TestMode)
	for _, tc := range []struct {
		arch string
		typ  gguf.TensorType
	}{
		{"muse-glimmer", gguf.TensorTypeTQ1_G},
		{"muse-glimmer", gguf.TensorTypeF16},
		{"other", gguf.TensorTypeTQ1_G},
	} {
		t.Run(tc.arch+"/"+tc.typ.String(), func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			var s Server
			_, base := createBinFile(t, gguftest.KV{"general.architecture": tc.arch}, []*gguftest.Tensor{
				loraTestTensor(loraTestWeight, tc.typ, 256, 8, 1, 1),
			})
			kv, tensors := loraTestAdapter(tc.arch)
			_, adapter := createBinFile(t, kv, tensors)
			const name = "local-lora"
			check := func(r api.CreateRequest, want string) {
				t.Helper()
				r.Model, r.Stream = name, &stream
				w := createRequest(t, s.CreateHandler, r)
				if w.Code != http.StatusOK {
					t.Fatalf("create returned %d: %s", w.Code, w.Body.String())
				}
				m, err := GetModel(name)
				if err != nil {
					t.Fatal(err)
				}
				basePath, _ := manifest.BlobsPath(base)
				wantPath, _ := manifest.BlobsPath(want)
				if m.ModelPath != basePath || !slices.Equal(m.AdapterPaths, []string{wantPath}) {
					t.Fatalf("unexpected model %q or adapters %v", m.ModelPath, m.AdapterPaths)
				}
			}
			check(api.CreateRequest{
				Files:    map[string]string{"base.gguf": base},
				Adapters: map[string]string{"adapter.gguf": adapter},
			}, adapter)
			check(api.CreateRequest{From: name, Parameters: map[string]any{"num_ctx": 4096}}, adapter)

			// An incompatible replacement must leave the existing profile intact.
			w := createRequest(t, s.CreateHandler, api.CreateRequest{
				Model: name, From: name, Adapters: map[string]string{"wrong.gguf": base}, Stream: &stream,
			})
			if w.Code != http.StatusBadRequest {
				t.Fatalf("create returned %d: %s", w.Code, w.Body.String())
			}
			waitForLoRAWriter(t, name)
			check(api.CreateRequest{From: name}, adapter)

			kv, tensors = loraTestAdapter(tc.arch)
			kv["adapter.lora.alpha"] = float32(2)
			_, replacement := createBinFile(t, kv, tensors)
			check(api.CreateRequest{From: name, Adapters: map[string]string{"new.gguf": replacement}}, replacement)
		})
	}
}

func TestCreateLoRAFromDownloadedAlias(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var s Server
	const arch = "muse-glimmer"
	_, base := createBinFile(t, gguftest.KV{"general.architecture": arch}, []*gguftest.Tensor{
		loraTestTensor(loraTestWeight, gguf.TensorTypeF16, 256, 8),
	})
	kv, tensors := loraTestAdapter(arch)
	_, adapter := createBinFile(t, kv, tensors)
	local := model.ParseName("owner/muse:q4")
	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: local.DisplayShortest(), Files: map[string]string{"model.gguf": base}, Stream: &stream,
	})
	if w.Code != http.StatusOK {
		t.Fatal(w.Body.String())
	}
	origin := manifest.ModelOriginRecord{Source: "huggingface.co/owner/muse:q4"}
	if err := manifest.SetModelOrigin(local, origin); err != nil {
		t.Fatal(err)
	}
	req := api.CreateRequest{
		Model: local.DisplayShortest(), From: "hf.co/owner/muse:q4",
		Adapters: map[string]string{"local.gguf": adapter}, Stream: &stream,
	}
	w = createRequest(t, s.CreateHandler, req)
	if w.Code != http.StatusOK {
		t.Fatalf("apply to downloaded model: %d %s", w.Code, w.Body.String())
	}
	if manifest.ModelOrigin(local) != origin.Source {
		t.Fatal("lost the original download source on an in-place edit")
	}
	req.From = "other.example/owner/muse:q4"
	w = createRequest(t, s.CreateHandler, req)
	if w.Code != http.StatusConflict {
		t.Fatalf("unrelated registry: %d %s", w.Code, w.Body.String())
	}
	m, err := GetModel(local.DisplayShortest())
	want, _ := manifest.BlobsPath(adapter)
	if err != nil || !slices.Equal(m.AdapterPaths, []string{want}) {
		t.Fatalf("expected the attached LoRA to survive the conflict: %v", err)
	}
}

func TestCreateRejectsIncompatibleGGUFLoRA(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var s Server
	const arch = "muse-glimmer"
	_, base := createBinFile(t, gguftest.KV{"general.architecture": arch}, []*gguftest.Tensor{
		loraTestTensor(loraTestWeight, gguf.TensorTypeTQ1_G, 256, 8, 1, 1),
	})
	badRequest := func(t *testing.T, r api.CreateRequest) {
		t.Helper()
		r.Model, r.Stream = "invalid-lora", &stream
		w := createRequest(t, s.CreateHandler, r)
		if w.Code != http.StatusBadRequest {
			t.Fatalf("expected HTTP 400, got %d: %s", w.Code, w.Body.String())
		}
		waitForLoRAWriter(t, r.Model)
	}
	for _, key := range []string{"architecture", "kind", "type", "alpha type", "nonfinite alpha", "aLoRA", "missing B", "rank", "width", "height", "expert", "target", "quantized", "non-LoRA tensor", "empty"} {
		t.Run(key, func(t *testing.T) {
			kv, tensors := loraTestAdapter(arch)
			a, b := tensors[0].Name, tensors[1].Name
			switch key {
			case "architecture":
				kv["general.architecture"] = "other"
			case "kind":
				kv["general.type"] = "model"
			case "type":
				kv["adapter.type"] = "other"
			case "alpha type":
				kv["adapter.lora.alpha"] = uint32(1)
			case "nonfinite alpha":
				kv["adapter.lora.alpha"] = float32(math.NaN())
			case "aLoRA":
				kv["adapter.alora.invocation_tokens"] = []uint32{1, 2}
			case "missing B":
				tensors = tensors[:1]
			case "rank":
				tensors[1] = loraTestTensor(b, gguf.TensorTypeF32, 3, 8)
			case "width":
				tensors[0] = loraTestTensor(a, gguf.TensorTypeF32, 128, 2)
			case "height":
				tensors[1] = loraTestTensor(b, gguf.TensorTypeF32, 2, 4)
			case "expert":
				tensors[1] = loraTestTensor(b, gguf.TensorTypeF32, 2, 8, 2)
			case "target":
				for _, tensor := range tensors {
					tensor.Name = strings.Replace(tensor.Name, "blk.0.", "blk.1.", 1)
				}
			case "quantized":
				tensors[0] = loraTestTensor(a, gguf.TensorTypeQ8_0, 256, 2)
			case "non-LoRA tensor":
				tensors[1].Name = loraTestWeight
			case "empty":
				tensors = nil
			}
			_, digest := createBinFile(t, kv, tensors)
			badRequest(t, api.CreateRequest{
				Files:    map[string]string{"model.gguf": base},
				Adapters: map[string]string{"adapter.gguf": digest},
			})
		})
	}
	kv, tensors := loraTestAdapter(arch)
	_, digest := createBinFile(t, kv, tensors)
	_, mislabeled := createBinFile(t, gguftest.KV{
		"general.architecture": "other", "general.file_type": uint32(gguf.FileTypeTQ1_G),
	}, []*gguftest.Tensor{loraTestTensor(loraTestWeight, gguf.TensorTypeF16, 256, 8)})
	kv, tensors = loraTestAdapter("other")
	_, other := createBinFile(t, kv, tensors)
	files := map[string]string{"model.gguf": base}
	adapters := map[string]string{"adapter.gguf": digest}
	for name, r := range map[string]api.CreateRequest{
		"remote":             {From: "base", RemoteHost: "https://example.com", Adapters: adapters},
		"missing local base": {From: "missing-model", Adapters: adapters},
		"missing blob":       {Files: files, Adapters: map[string]string{"a.gguf": "sha256:" + strings.Repeat("a", 64)}},
		"invalid digest":     {Files: files, Adapters: map[string]string{"a.gguf": "bad"}},
		"wrong extension":    {Files: files, Adapters: map[string]string{"a.safetensors": digest}},
		"multiple":           {Files: files, Adapters: map[string]string{"a.gguf": digest, "b.gguf": digest}},
		"as base":            {Files: adapters, Adapters: adapters},
		"as draft":           {Files: files, DraftFiles: adapters},
		"mislabeled base":    {Files: map[string]string{"base.gguf": mislabeled}, Adapters: map[string]string{"adapter.gguf": other}},
	} {
		t.Run(name, func(t *testing.T) { badRequest(t, r) })
	}
	checkManifestFiles(t)
}
