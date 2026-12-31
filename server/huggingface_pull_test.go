package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func huggingFaceTestFile(name string) huggingFaceFile {
	file := huggingFaceFile{Filename: name, Size: 100}
	file.LFS.SHA256 = strings.Repeat("a", 64)
	file.LFS.Size = file.Size
	return file
}

func TestHuggingFaceProjectorNameBoundaries(t *testing.T) {
	for _, filename := range []string{
		"mmproj-F16.gguf", "MMProjModel.gguf", "sub/model.mmproj-Q8_0.gguf",
		"model_MMProJ_f16.GGUF", "model-F16-mmproj.gguf", "model mmproj F16.gguf",
		"sub/model-mmproj-F16-00001-of-00002.gguf",
	} {
		if !isHuggingFaceProjector(filename) {
			t.Errorf("projector not recognized: %q", filename)
		}
	}
	for _, filename := range []string{
		"model-Q8_0.gguf", "mmproj-assets/model-Q8_0.gguf", "model-notmmproj-Q8_0.gguf",
		"model-mmprojection-Q8_0.gguf", "model-ammproj-Q8_0.gguf",
	} {
		if isHuggingFaceProjector(filename) {
			t.Errorf("ordinary model mistaken for projector: %q", filename)
		}
	}
}

func TestHuggingFaceDraftHeadIsNotASecondModelQuant(t *testing.T) {
	main := "Qwen4-With-MTP-Q4_K_M.gguf"
	files := []huggingFaceFile{
		huggingFaceTestFile(main),
		huggingFaceTestFile("mtp-Qwen4-Q4_K_M.gguf"),
		huggingFaceTestFile("mtp.gguf"),
		huggingFaceTestFile("mtp_Qwen4-Q4_K_M.gguf"),
		huggingFaceTestFile("DFlash2.Q4_K_M.gguf"),
		huggingFaceTestFile("Qwen4-LoRA-00001-of-00002.gguf"),
		huggingFaceTestFile("Qwen4-LoRA-00002-of-00002.gguf"),
		huggingFaceTestFile("MTP/Qwen4-Q4_K_M.gguf"),
		huggingFaceTestFile("heads/DFlash2/Qwen4-Q4_K_M.gguf"),
		huggingFaceTestFile("mmproj-Qwen4-BF16.gguf"),
	}
	catalog := huggingFaceVariants("org/model", huggingFaceRepository{Files: files})
	if len(catalog.Variants) != 1 || catalog.Variants[0].Filename != main || len(catalog.Projectors) != 1 {
		t.Fatalf("unexpected catalog: %+v", catalog)
	}
	for _, tag := range []string{"latest", "q4_k_m"} {
		none := "none"
		got, err := selectHuggingFaceGGUF(files, tag, huggingFaceSelection{Projector: &none})
		if err != nil || len(got) != 1 || got[0].Filename != main {
			t.Fatalf("tag %q: got %v, error %v", tag, got, err)
		}
	}
}

func TestHuggingFaceMergedLoRAVariants(t *testing.T) {
	for _, name := range []string{"Qwen4-Merged-LoRA-Q4_K_M.gguf", "Muse_with_LoRA_F16.gguf", "Qwen4-LoRA-merged-Q8_0.gguf"} {
		file := huggingFaceTestFile(name)
		got, err := selectHuggingFaceGGUF([]huggingFaceFile{file}, "latest")
		if err != nil || len(got) != 1 || got[0].Filename != name {
			t.Errorf("select merged %q: %v %v", name, got, err)
		}
	}
}

func TestHuggingFaceSidecarsAndNamedImports(t *testing.T) {
	base := huggingFaceTestFile("Muse-Glimmer-LoRA-merged-Q4_K_M.gguf")
	draft := huggingFaceTestFile("DFlash2_Muse_Glimmer_v1.5_Q4_0.gguf")
	files := []huggingFaceFile{base, draft}
	for _, name := range []string{"DSpark-Qwen4-Q4_K_M.gguf", "heads/EAGLE3/Model-Q4_K_M.gguf", "Eagle3.Q8_0.gguf",
		"heads/Eagle-3/Model-Q4_K_M.gguf", "Eagle_3-Qwen4-Q4_K_M.gguf", "heads/DFlash-2/Model-Q8_0.gguf",
		"Qwen4-LoRA-Training-LoRA-Q8_0.gguf",
		"Muse_Glimmer_LoRA.gguf", "adapter_model.gguf", "lora_f16.gguf", "DFlash2-Muse-Glimmer-LoRA.gguf",
		"Muse-Glimmer-LoRA-Q4_K_M-00001-of-00002.gguf", "Muse-Glimmer-LoRA-Q4_K_M-00002-of-00002.gguf"} {
		files = append(files, huggingFaceTestFile(name))
	}
	catalog := huggingFaceVariants("org/model", huggingFaceRepository{Files: files})
	if len(catalog.Variants) != 1 || catalog.Variants[0].Filename != base.Filename ||
		len(catalog.Drafts) != 1 || catalog.Drafts[0].Filename != draft.Filename || catalog.UnsupportedFiles != len(files)-2 {
		t.Errorf("unexpected catalog of %d models, %d drafts and %d unsupported files", len(catalog.Variants), len(catalog.Drafts), catalog.UnsupportedFiles)
	}
	for _, pair := range []struct {
		choice huggingFaceSelection
		want   string
	}{
		{huggingFaceSelection{}, base.Filename},
		{huggingFaceSelection{File: files[2].Filename}, files[2].Filename},
	} {
		got, err := selectHuggingFaceGGUF(files, "latest", pair.choice)
		if err != nil || len(got) != 1 || got[0].Filename != pair.want {
			t.Errorf("select %q: %v %v", pair.want, got, err)
		}
	}
	got, err := selectHuggingFaceGGUF(files, "Q4_K_M", huggingFaceSelection{Draft: draft.Filename})
	if err != nil || len(got) != 2 || got[1].Filename != draft.Filename {
		t.Errorf("assistant: %v %v", got, err)
	}
}

func TestHuggingFaceSelectablePathsAgreeWithCatalog(t *testing.T) {
	base := huggingFaceTestFile("model-Q4_K_M.gguf")
	dup := huggingFaceTestFile("dflash-Muse-Glimmer-1.5.gguf")
	files := []huggingFaceFile{base, dup, dup, huggingFaceTestFile("mmproj-#1.gguf"), huggingFaceTestFile("bad?name.gguf"), huggingFaceTestFile("unrelated:remote.gguf")}
	catalog := huggingFaceVariants("org/model", huggingFaceRepository{Files: files})
	if len(catalog.Variants) != 1 || len(catalog.Projectors) != 0 || len(catalog.Drafts) != 0 || catalog.UnsupportedFiles != len(files)-1 {
		t.Errorf("invalid or duplicate entries offered in %+v", catalog)
	}
	got, err := selectHuggingFaceGGUF(files, "latest", huggingFaceSelection{File: base.Filename})
	if err != nil || len(got) != 1 || got[0] != base {
		t.Errorf("valid selection blocked: %v %v", got, err)
	}
	if _, err := selectHuggingFaceGGUF(files, "latest", huggingFaceSelection{Draft: dup.Filename}); err == nil {
		t.Fatal("duplicate assistant accepted")
	}
}

func TestHuggingFaceFilenameTagSelectsOnlyTheNamedFile(t *testing.T) {
	for _, name := range []string{"model-Q4_K_M.gguf", "model-Q4_K_M-00001-of-00001.gguf"} {
		want := huggingFaceTestFile(name)
		other := huggingFaceTestFile("other-" + name)
		got, err := selectHuggingFaceGGUF([]huggingFaceFile{want, other}, strings.ToUpper(name))
		if err != nil || len(got) != 1 || got[0].Filename != name {
			t.Errorf("exact filename %q: got %v, error %v", name, got, err)
		}
		if _, err := selectHuggingFaceGGUF([]huggingFaceFile{other}, name); err == nil {
			t.Errorf("missing %q silently selected %q", name, other.Filename)
		}
	}
}

func TestHuggingFaceIndependentShardSetsWithSameStem(t *testing.T) {
	// A publisher may repack a quantization into fewer files without
	// retiring an earlier distribution. The filename pins the shard count.
	const prefix = "Q4_K_M/model"
	files := []huggingFaceFile{
		huggingFaceTestFile(prefix + "-00001-of-00002.gguf"),
		huggingFaceTestFile(prefix + "-00002-of-00002.gguf"),
		huggingFaceTestFile(prefix + "-00001-of-00003.gguf"),
		huggingFaceTestFile(prefix + "-00002-of-00003.gguf"),
	}
	catalog := huggingFaceVariants("owner/model", huggingFaceRepository{Files: files})
	if len(catalog.Variants) != 2 || !catalog.Variants[0].Complete || catalog.Variants[1].Complete ||
		catalog.Variants[0].Quantization != "Q4_K_M" || catalog.Variants[0].Size != 200 {
		t.Fatalf("different layouts merged: %+v", catalog)
	}
	got, err := selectHuggingFaceGGUF(files, "latest", huggingFaceSelection{File: files[1].Filename})
	if err != nil || !slices.Equal(got, files[:2]) {
		t.Fatalf("explicit shard resolved to %v, %v", got, err)
	}
	if _, err := selectHuggingFaceGGUF(files, "latest", huggingFaceSelection{File: files[2].Filename}); !errors.Is(err, errInvalidSplitGGUF) {
		t.Fatalf("incomplete set: %v", err)
	}
	files = append(files, huggingFaceTestFile(prefix+"-00003-of-00003.gguf"))
	if _, err := selectHuggingFaceGGUF(files, "q4_k_m"); err == nil || !strings.Contains(err.Error(), "multiple") {
		t.Fatalf("ambiguous layouts: %v", err)
	}
}

func TestHuggingFaceMuseGlimmerAssistant(t *testing.T) {
	const main = "Muse-Glimmer-1.5-30B-Uncensored-IQ3_S.gguf"
	const head = "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
	const proj = "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
	files := []huggingFaceFile{huggingFaceTestFile(main), huggingFaceTestFile("Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf"),
		huggingFaceTestFile("dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"), huggingFaceTestFile(proj), huggingFaceTestFile(head)}
	catalog := huggingFaceVariants("org/model", huggingFaceRepository{Files: files})
	if len(catalog.Variants) != 1 || len(catalog.Drafts) != 2 || catalog.Drafts[0].Filename != head || len(catalog.Projectors) != 1 || catalog.UnsupportedFiles != 1 {
		t.Fatalf("bad catalogue: %+v", catalog)
	}
	choice := huggingFaceSelection{File: main, Draft: head}
	got, err := selectHuggingFaceGGUF(files, "iq3_s", choice)
	if err != nil || len(got) != 3 || got[0].Filename != main || got[1].Filename != proj || got[2].Filename != head {
		t.Fatalf("wrong set %v %v", got, err)
	}
	for _, bad := range []string{main, proj, "../" + head, "dflash-Muse-Glimmer-missing.gguf"} {
		choice.Draft = bad
		if _, err := selectHuggingFaceGGUF(files, "iq3_s", choice); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
	if got, err := selectHuggingFaceGGUF(files, "latest"); err != nil || len(got) != 2 {
		t.Fatalf("unexpected implicit draft: %v %v", got, err)
	}
}

func TestHuggingFaceSelectShardsAndVision(t *testing.T) {
	files := []huggingFaceFile{
		huggingFaceTestFile("model-IQ3_S-00002-of-00002.gguf"),
		huggingFaceTestFile("mmproj-model-BF16.gguf"),
		huggingFaceTestFile("model-Q4_K_M.gguf"),
		huggingFaceTestFile("model-IQ3_S-00001-of-00002.gguf"),
	}
	for _, tag := range []string{"IQ3_S", "iq3_s", "model-IQ3_S-00001-of-00002.gguf"} {
		selected, err := selectHuggingFaceGGUF(files, tag)
		if err != nil {
			t.Fatal(err)
		}
		var names []string
		for _, file := range selected {
			names = append(names, file.Filename)
		}
		want := []string{"model-IQ3_S-00001-of-00002.gguf", "model-IQ3_S-00002-of-00002.gguf", "mmproj-model-BF16.gguf"}
		if !slices.Equal(names, want) {
			t.Fatalf("selected %q, want %q", names, want)
		}
	}
}

func TestHuggingFaceSelectExactQuantization(t *testing.T) {
	files := []huggingFaceFile{
		huggingFaceTestFile("Muse-IQ3_S.gguf"),
		huggingFaceTestFile("Muse-IQ3_S_RCO.gguf"),
		huggingFaceTestFile("Muse-Q4_K_M.gguf"),
		huggingFaceTestFile("Muse-Q4_K_MAX.gguf"),
		huggingFaceTestFile("Q4_K_M/Muse-Q8_0.gguf"),
	}
	for tag, index := range map[string]int{"iq3_s": 0, "IQ3_S_RCO": 1, "latest": 2, "Q4_K_M": 2, "Q8_0": 4} {
		got, err := selectHuggingFaceGGUF(files, tag)
		if err != nil || len(got) != 1 || got[0].Filename != files[index].Filename {
			t.Errorf("tag %q: selected %+v, error %v", tag, got, err)
		}
	}
	if _, err := selectHuggingFaceGGUF(files[1:2], "IQ3_S"); err == nil {
		t.Fatal("selected IQ3_S_RCO in place of IQ3_S")
	}
	shards := []huggingFaceFile{
		huggingFaceTestFile("Q4_K_M/muse-00001-of-00002.gguf"),
		huggingFaceTestFile("Q4_K_M/muse-00002-of-00002.gguf"),
	}
	catalog := huggingFaceVariants("org/model", huggingFaceRepository{Files: shards})
	if len(catalog.Variants) != 1 || catalog.Variants[0].Quantization != "Q4_K_M" || !catalog.Variants[0].Complete {
		t.Fatalf("missing quantization on sharded model: %+v", catalog.Variants)
	}
	got, err := selectHuggingFaceGGUF(shards, "q4_k_m")
	if err != nil || !slices.Equal(got, shards) {
		t.Fatalf("did not select shards by their directory: %v, %v", got, err)
	}
}

func TestHuggingFaceSelectFloatQuantizationFromDirectory(t *testing.T) {
	for _, quant := range []string{"BF16", "F16", "FP16", "F32"} {
		main := huggingFaceTestFile(quant + "/model.gguf")
		files := []huggingFaceFile{main, huggingFaceTestFile(quant + "/model-Q4_K_M.gguf")}
		got, err := selectHuggingFaceGGUF(files, strings.ToLower(quant))
		if err != nil || len(got) != 1 || got[0].Filename != main.Filename {
			t.Errorf("tag %q: selected %+v, error %v", quant, got, err)
		}
	}
}

func TestHuggingFaceShortQuantTagUsesCatalogLabel(t *testing.T) {
	// An explicit weight label overrides the directory for short aliases too.
	for _, filename := range []string{"Q4/model.gguf", "Q4_K_M/model.gguf", "model-Q4_0.gguf"} {
		main := huggingFaceTestFile(filename)
		files := []huggingFaceFile{main, huggingFaceTestFile("Q4_K_M/model-Q8_0.gguf")}
		got, err := selectHuggingFaceGGUF(files, "q4")
		if err != nil || len(got) != 1 || got[0].Filename != main.Filename {
			t.Errorf("expected %q, selected %+v, error %v", filename, got, err)
		}
	}
}

func TestHuggingFaceRejectsMissingShardsUnsafePathsAndAmbiguousQuant(t *testing.T) {
	for name, files := range map[string][]huggingFaceFile{
		"missing":       {huggingFaceTestFile("model-IQ3_S-00001-of-00002.gguf")},
		"duplicate":     {huggingFaceTestFile("model-IQ3_S-00001-of-00002.gguf"), huggingFaceTestFile("model-IQ3_S-00001-of-00002.gguf")},
		"traversal":     {huggingFaceTestFile("../model-IQ3_S.gguf")},
		"windows path":  {huggingFaceTestFile(`folder\model-IQ3_S.gguf`)},
		"ambiguous":     {huggingFaceTestFile("first-IQ3_S.gguf"), huggingFaceTestFile("second-IQ3_S.gguf")},
		"unknown quant": {huggingFaceTestFile("model-Q4_K_M.gguf")},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := selectHuggingFaceGGUF(files, "IQ3_S"); err == nil {
				t.Fatal("invalid or ambiguous files accepted")
			}
		})
	}
	file := huggingFaceTestFile("model-IQ3_S.gguf")
	file.LFS.SHA256 = "invalid"
	if _, err := selectHuggingFaceGGUF([]huggingFaceFile{file}, "IQ3_S"); err == nil {
		t.Fatal("unverified file accepted")
	}
}

func TestHuggingFacePullRequiresRevisionBeforeFirstTransfer(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	mockHuggingFaceHTTP(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/models/org/model" {
			t.Fatalf("unexpected download without revision: %s", r.URL)
		}
		_ = json.NewEncoder(w).Encode(huggingFaceRepository{Files: []huggingFaceFile{huggingFaceTestFile("model-Q4_K_M.gguf")}})
	})
	err := pullHuggingFaceGGUF(t.Context(), model.ParseName("huggingface.co/org/model:q4_k_m"), "", &registryOptions{}, func(p api.ProgressResponse) {
		if p.DownloadSelection != nil || p.FileIndex != 0 {
			t.Fatal("published a selection without a revision")
		}
	})
	if err == nil || !strings.Contains(err.Error(), "revision") {
		t.Fatalf("missing revision: %v", err)
	}
}

func TestHuggingFaceMixedExpertQuantIsNotThePlainVariant(t *testing.T) {
	for _, quant := range []string{"MXFP4", "NVFP4"} {
		mixed := huggingFaceTestFile(quant + "/model-" + quant + "_MOE.gguf")
		plain := huggingFaceTestFile("model-" + quant + ".gguf")
		if _, err := selectHuggingFaceGGUF([]huggingFaceFile{mixed}, quant); err == nil {
			t.Fatalf("%s silently switched to a mixed model", quant)
		}
		files, err := selectHuggingFaceGGUF([]huggingFaceFile{mixed, plain}, strings.ToLower(quant))
		if err != nil || len(files) != 1 || files[0].Filename != plain.Filename {
			t.Fatalf("%s: %v, %v", quant, files, err)
		}
	}
}

func TestHuggingFaceUpdateReusesComponentsUnlessExplicitlyReplaced(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("huggingface.co/org/muse:iq3_s-12345678")
	projector, none := "mmproj-BF16.gguf", "none"
	initial := model.HuggingFaceSelection{
		File: "Muse-Glimmer-IQ3_S.gguf", Projector: &projector,
		Draft: "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", Revision: strings.Repeat("b", 40),
	}
	if err := manifest.SetModelOrigin(name.LocalName(), manifest.ModelOriginRecord{Source: name.DisplayShortest(), HuggingFace: &initial}); err != nil {
		t.Fatal(err)
	}
	replacement := "updated-IQ3_S.gguf"
	revision := strings.Repeat("c", 40)
	files := []huggingFaceFile{huggingFaceTestFile(replacement), huggingFaceTestFile(projector), huggingFaceTestFile(initial.Draft), huggingFaceTestFile(initial.File)}
	mockHuggingFaceHTTP(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/models/org/muse" {
			t.Fatalf("unexpected download or pinned lookup: %v", r.URL)
		}
		_ = json.NewEncoder(w).Encode(huggingFaceRepository{SHA: revision, Files: files})
	})
	resolve := func(modelName string, opts huggingFaceSelection) (*model.HuggingFaceSelection, error) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		var got *model.HuggingFaceSelection
		err := PullModel(ctx, modelName, "llamacpp", &registryOptions{HuggingFace: opts}, func(p api.ProgressResponse) {
			if p.DownloadSelection != nil {
				got = p.DownloadSelection
				cancel()
			}
		})
		return got, err
	}
	got, err := resolve(name.LocalName().DisplayShortest(), huggingFaceSelection{})
	if !errors.Is(err, context.Canceled) || got == nil || got.File != initial.File || got.Draft != initial.Draft || valueOrEmpty(got.Projector) != projector || got.Revision != revision {
		t.Fatalf("update lost the selection: %+v, %v", got, err)
	}
	got, err = resolve(name.String(), huggingFaceSelection{File: replacement, Projector: &none})
	if !errors.Is(err, context.Canceled) || got == nil || got.File != replacement || got.Draft != "" || valueOrEmpty(got.Projector) != none {
		t.Fatalf("could not change selection: %+v, %v", got, err)
	}
	files = files[:3]
	got, err = resolve(name.String(), huggingFaceSelection{})
	if err == nil || got != nil || errors.Is(err, context.Canceled) {
		t.Fatalf("missing original silently substituted: %+v, %v", got, err)
	}
	if saved := manifest.ReadModelOrigin(name).HuggingFace; saved == nil || saved.File != initial.File || saved.Revision != initial.Revision {
		t.Fatalf("origin changed: %+v", saved)
	}
}

func TestHuggingFacePullRegistersBothShardsWithoutMergingAndReusesBlobs(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var files []huggingFaceFile
	data := make(map[string][]byte)
	for index, tensor := range []string{"blk.0.attn_q.weight", "blk.1.attn_q.weight"} {
		digest := createSplitGGUFShard(t, uint32(index), 2, 2, tensor)
		blob, err := manifest.BlobsPath(digest)
		if err != nil {
			t.Fatal(err)
		}
		content, err := os.ReadFile(blob)
		if err != nil {
			t.Fatal(err)
		}
		filename := []string{"subfolder/model-IQ3_S-00001-of-00002.gguf", "subfolder/model-IQ3_S-00002-of-00002.gguf"}[index]
		file := huggingFaceTestFile(filename)
		file.Size = int64(len(content))
		file.LFS.Size = file.Size
		file.LFS.SHA256 = strings.TrimPrefix(digest, "sha256:")
		files = append(files, file)
		data[digest] = content
		if err := os.Remove(blob); err != nil {
			t.Fatal(err)
		}
	}
	var bodies atomic.Int32
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		digest := r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:]
		content, ok := data[digest]
		if !ok {
			http.NotFound(w, r)
			return
		}
		if r.Method == http.MethodGet {
			bodies.Add(1)
		}
		http.ServeContent(w, r, "model.gguf", time.Unix(1, 0), bytes.NewReader(content))
	}))
	defer cdn.Close()
	var pinnedRequests atomic.Int32
	var updated atomic.Bool
	newRevision := strings.Repeat("c", 40)
	revision := strings.Repeat("b", 40)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/models/") {
			if r.URL.Query().Get("blobs") != "true" {
				t.Error("SHA-256 metadata not requested")
			}
			if strings.Contains(r.URL.Path, "/revision/") {
				if !strings.HasSuffix(r.URL.Path, "/revision/"+revision) {
					t.Error("wrong pinned revision requested")
				}
				pinnedRequests.Add(1)
			}
			if updated.Load() {
				more := slices.Clone(files)
				more = append(more, huggingFaceTestFile("other-IQ3_S.gguf"), huggingFaceTestFile("mmproj-BF16.gguf"))
				_ = json.NewEncoder(w).Encode(map[string]any{"sha": newRevision, "siblings": more})
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"sha": revision, "siblings": files})
			return
		}
		if strings.Contains(r.URL.Path, "/manifests/") {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": "This repository only contains sharded GGUF files."})
			return
		}
		digest := r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:]
		if _, ok := data[digest]; ok {
			http.Redirect(w, r, cdn.URL+"/data/"+digest, http.StatusTemporaryRedirect)
			return
		}
		http.NotFound(w, r)
	}))
	defer server.Close()
	testMakeRequestDialContext = func(ctx context.Context, network, address string) (net.Conn, error) {
		if strings.HasPrefix(address, "huggingface.co:") {
			address = server.Listener.Addr().String()
		}
		return (&net.Dialer{}).DialContext(ctx, network, address)
	}
	t.Cleanup(func() { testMakeRequestDialContext = nil })
	name := model.ParseName("http://huggingface.co/owner/" + strings.Repeat("a", 96) + ":IQ3_S")
	cancelled, cancel := context.WithCancel(t.Context())
	none := "none"
	err := PullModel(cancelled, name.String(), "llamacpp", &registryOptions{Insecure: true, HuggingFace: huggingFaceSelection{File: files[0].Filename, Projector: &none}}, func(response api.ProgressResponse) {
		if response.FileIndex == 2 && strings.HasPrefix(response.Status, "downloading Hugging Face file") {
			cancel()
		}
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("download did not stop between shards: %v", err)
	}
	firstBlob, _ := manifest.BlobsPath("sha256:" + files[0].LFS.SHA256)
	secondBlob, _ := manifest.BlobsPath("sha256:" + files[1].LFS.SHA256)
	secondData := data["sha256:"+files[1].LFS.SHA256]
	half := len(secondData) / 2
	if err := os.WriteFile(secondBlob+"-partial", secondData[:half], 0644); err != nil {
		t.Fatal(err)
	}
	part, err := json.Marshal(jsonBlobDownloadPart{N: 0, Size: int64(len(secondData)), Completed: int64(half)})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(secondBlob+"-partial-0", part, 0644); err != nil {
		t.Fatal(err)
	}
	orphan, _ := manifest.BlobsPath("sha256:" + strings.Repeat("f", 64))
	if err := os.WriteFile(orphan, []byte("unused"), 0644); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-48 * time.Hour)
	for _, path := range []string{firstBlob, secondBlob + "-partial", secondBlob + "-partial-0", orphan} {
		if err := os.Chtimes(path, old, old); err != nil {
			t.Fatal(err)
		}
	}
	if err := PruneLayers(); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{firstBlob, secondBlob + "-partial", secondBlob + "-partial-0"} {
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("startup prune discarded resumable download: %s: %v", path, err)
		}
	}
	if _, err := os.Stat(orphan); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("normal orphan was not pruned: %v", err)
	}
	for attempt := range 2 {
		options := &registryOptions{Insecure: true}
		if attempt == 1 {
			none := "none"
			options.HuggingFace = huggingFaceSelection{File: files[0].Filename, Projector: &none, Revision: revision}
		}
		var last int64
		seenSecond := false
		progress := func(response api.ProgressResponse) {
			if response.OverallTotal == 0 {
				return
			}
			if response.OverallTotal != files[0].Size+files[1].Size {
				t.Errorf("wrong overall total: %+v", response)
			}
			if response.OverallCompleted < last || response.OverallCompleted > response.OverallTotal {
				t.Errorf("aggregate progress regressed: %+v, previous %d", response, last)
			}
			last = response.OverallCompleted
			if response.FileIndex == 2 && response.FileCount == 2 {
				seenSecond = true
			}
		}
		if err := PullModel(t.Context(), name.String(), "llamacpp", options, progress); err != nil {
			t.Fatal(err)
		}
		if !seenSecond || last != files[0].Size+files[1].Size {
			t.Fatal("incomplete aggregate progress")
		}
		if pins, err := manifest.DownloadPinnedBlobs(); err != nil || len(pins) != 0 {
			t.Fatalf("completed model retained download checkpoint: %+v %v", pins, err)
		}
	}
	if pinnedRequests.Load() != 1 {
		t.Fatal("exact selection did not pin the catalog revision")
	}
	if bodies.Load() != 2 {
		t.Fatalf("blob GETs=%d, want 2 with cache reuse", bodies.Load())
	}
	created, err := manifest.ParseNamedManifest(name.LocalName())
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, layer := range created.Layers {
		if layer.MediaType != "application/vnd.ollama.image.model" {
			continue
		}
		count++
		blob, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			t.Fatal(err)
		}
		content, err := os.ReadFile(blob)
		if err != nil || !bytes.Equal(content, data[layer.Digest]) {
			t.Fatal("GGUF bytes changed during import", err)
		}
	}
	if count != 2 {
		t.Fatalf("model has %d shards, want 2", count)
	}
	// A later release adds an identically quantized model and a projector.
	// An update must not switch variants, add vision or pin the old release.
	updated.Store(true)
	for _, request := range []string{name.LocalName().String(), name.String()} {
		options := &registryOptions{Insecure: true}
		var selection map[string]any
		err := PullModel(t.Context(), request, "llamacpp", options, func(progress api.ProgressResponse) {
			data, _ := json.Marshal(progress)
			var event struct {
				Selection map[string]any `json:"download_selection"`
			}
			if json.Unmarshal(data, &event) == nil && event.Selection != nil {
				selection = event.Selection
			}
		})
		if err != nil {
			t.Fatalf("updating %s lost the selected GGUF: %v", request, err)
		}
		if selection["hf_file"] != files[0].Filename || selection["hf_projector"] != "none" || selection["hf_revision"] != newRevision {
			t.Fatalf("incorrect resume selection: %+v", selection)
		}
		if options.HuggingFace.explicit() || bodies.Load() != 2 || pinnedRequests.Load() != 1 {
			t.Fatal("update changed caller options, downloaded again, or reused an old revision")
		}
	}
}
