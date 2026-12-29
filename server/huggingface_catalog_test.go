package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func TestHuggingFaceCatalogGroupsCompleteVariantsWithoutProjectorOrOtherQuants(t *testing.T) {
	files := []huggingFaceFile{
		huggingFaceTestFile("IQ3_S/model-IQ3_S-00002-of-00002.gguf"),
		huggingFaceTestFile("IQ3_S/model-IQ3_S-00001-of-00002.gguf"),
		huggingFaceTestFile("other-Q4_K_M.gguf"),
		huggingFaceTestFile("broken-Q8_0-00001-of-00002.gguf"),
		huggingFaceTestFile("mmproj-BF16.gguf"),
		huggingFaceTestFile("mmproj-F16.gguf"),
		{Filename: "model.safetensors"},
	}
	catalog := huggingFaceVariants("owner/model", huggingFaceRepository{SHA: strings.Repeat("a", 40), Files: files})
	if len(catalog.Variants) != 3 || len(catalog.Projectors) != 2 || catalog.UnsupportedFiles != 1 {
		t.Fatalf("unexpected catalog: %+v", catalog)
	}
	if first := catalog.Variants[0]; first.Filename != files[1].Filename || first.Shards != 2 || first.Size != 200 || !first.Complete || first.Quantization != "IQ3_S" {
		t.Fatalf("unexpected split variant: %+v", first)
	}
	if incomplete := catalog.Variants[1]; incomplete.Complete || incomplete.Error == "" {
		t.Fatalf("missing shard was listed as complete: %+v", incomplete)
	}
	projector := "mmproj-F16.gguf"
	selected, err := selectHuggingFaceGGUF(files, "same-tag", huggingFaceSelection{File: files[1].Filename, Projector: &projector})
	if err != nil {
		t.Fatal(err)
	}
	if len(selected) != 3 || selected[2].Filename != projector {
		t.Fatalf("wrong exact selection: %+v", selected)
	}
	none := "none"
	selected, err = selectHuggingFaceGGUF(files, "same-tag", huggingFaceSelection{File: files[1].Filename, Projector: &none})
	if err != nil || len(selected) != 2 {
		t.Fatalf("explicit text-only selection: %+v, %v", selected, err)
	}
}

func TestHuggingFaceExactSelectionRejectsUnverifiedFilesAndUnsafeSelectors(t *testing.T) {
	files := []huggingFaceFile{huggingFaceTestFile("sub/model-Q4_K_M.gguf"), huggingFaceTestFile("mmproj-F16.gguf")}
	for _, selection := range []huggingFaceSelection{
		{File: "../model.gguf"}, {File: "sub\\model.gguf"}, {File: "config.json"},
		{File: strings.Repeat("x", 1020) + ".gguf"}, {File: "none"}, {File: "bad\nname.gguf"},
		{File: "missing.gguf"}, {File: files[0].Filename, Revision: "main"},
		{File: files[0].Filename, Projector: func() *string { value := "missing-projector.gguf"; return &value }()},
	} {
		if _, err := selectHuggingFaceGGUF(files, "latest", selection); err == nil {
			t.Errorf("invalid selector accepted: %+v", selection)
		}
	}
	files[0].LFS.SHA256 = "invalid"
	if _, err := selectHuggingFaceGGUF(files, "latest", huggingFaceSelection{File: files[0].Filename}); err == nil {
		t.Fatal("invalid digest accepted")
	}
}

func TestHuggingFaceCatalogProjectorValidationAndLFSSizeFallback(t *testing.T) {
	file := huggingFaceTestFile("model-Q4_K_M.gguf")
	file.Size = 0
	projector := huggingFaceTestFile("mmproj-BF16.gguf")
	projector.LFS.SHA256 = "invalid"
	catalog := huggingFaceVariants("owner/model", huggingFaceRepository{Files: []huggingFaceFile{file, projector}})
	if len(catalog.Variants) != 1 || !catalog.Variants[0].Complete || catalog.Variants[0].Size != file.LFS.Size {
		t.Fatalf("valid LFS size omitted: %+v", catalog)
	}
	if len(catalog.Projectors) != 1 || catalog.Projectors[0].Complete == nil || *catalog.Projectors[0].Complete || catalog.Projectors[0].Error == "" {
		t.Fatalf("unverified projector marked available: %+v", catalog.Projectors)
	}
	file.Size = 50
	catalog = huggingFaceVariants("owner/model", huggingFaceRepository{Files: []huggingFaceFile{file}})
	if catalog.Variants[0].Complete {
		t.Fatal("mismatched size was normalized instead of rejected")
	}
}

func TestHuggingFaceProjectorsAfterModelNameStaySeparateFromWeights(t *testing.T) {
	const base = "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic"
	weights := base + ".Q8_0.gguf"
	projector := base + ".mmproj-Q8_0.gguf"
	files := []huggingFaceFile{
		huggingFaceTestFile(weights),
		huggingFaceTestFile(projector),
		huggingFaceTestFile(base + ".mmproj-f16.gguf"),
	}
	catalog := huggingFaceVariants("owner/model", huggingFaceRepository{Files: files})
	if len(catalog.Variants) != 1 || catalog.Variants[0].Filename != weights || len(catalog.Projectors) != 2 {
		t.Fatalf("projectors mixed with weight variants: %+v", catalog)
	}
	for _, item := range catalog.Projectors {
		if item.Complete == nil || !*item.Complete || item.Size != 100 {
			t.Fatalf("valid projector unavailable: %+v", item)
		}
	}
	selected, err := selectHuggingFaceGGUF(files, "Q8_0", huggingFaceSelection{Projector: &projector})
	if err != nil || len(selected) != 2 || selected[0].Filename != weights || selected[1].Filename != projector {
		t.Fatalf("Q8 weights/projector selection: %+v, %v", selected, err)
	}
	none := "none"
	selected, err = selectHuggingFaceGGUF(files, "Q8_0", huggingFaceSelection{Projector: &none})
	if err != nil || len(selected) != 1 || selected[0].Filename != weights {
		t.Fatalf("text-only selection: %+v, %v", selected, err)
	}
	if _, err := selectHuggingFaceGGUF(files, "Q8_0"); err == nil || !strings.Contains(err.Error(), "multiple Hugging Face vision projectors") {
		t.Fatalf("ambiguous projector silently selected: %v", err)
	}
	if _, err := selectHuggingFaceGGUF(files, "", huggingFaceSelection{File: projector, Projector: &none}); err == nil {
		t.Fatal("a projector was accepted as the text model")
	}
}

type huggingFaceRoundTrip func(*http.Request) (*http.Response, error)

func (fn huggingFaceRoundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return fn(r) }

func mockHuggingFaceHTTP(t *testing.T, fn func(http.ResponseWriter, *http.Request)) {
	t.Helper()
	previous := http.DefaultTransport
	previousCache := huggingFaceMetadata
	huggingFaceMetadata = newHuggingFaceMetadataCache()
	http.DefaultTransport = huggingFaceRoundTrip(func(r *http.Request) (*http.Response, error) {
		recorder := httptest.NewRecorder()
		fn(recorder, r)
		return recorder.Result(), nil
	})
	t.Cleanup(func() { http.DefaultTransport = previous; huggingFaceMetadata = previousCache })
}

func TestHuggingFaceCatalogEndpointsBoundQueriesAndPreserveRevision(t *testing.T) {
	gin.SetMode(gin.TestMode)
	sha := strings.Repeat("b", 40)
	requests := 0
	mockHuggingFaceHTTP(t, func(w http.ResponseWriter, r *http.Request) {
		requests++
		if r.URL.Host != "huggingface.co" || r.URL.Scheme != "https" {
			t.Fatalf("unexpected metadata host: %v", r.URL)
		}
		if r.URL.Path == "/api/models" {
			if r.URL.Query().Get("search") != "Qwen GGUF" || r.URL.Query().Has("filter") || r.URL.Query().Get("limit") != "40" {
				t.Fatalf("unbounded/wrong search: %v", r.URL)
			}
			_, _ = io.WriteString(w, `[{"id":"owner/model","downloads":123,"likes":4,"private":false,"gated":"manual"}]`)
			return
		}
		if r.URL.Path != "/api/models/owner/model" || r.URL.Query().Get("blobs") != "true" {
			t.Fatalf("wrong metadata URL: %v", r.URL)
		}
		_ = json.NewEncoder(w).Encode(huggingFaceRepository{SHA: sha, Files: []huggingFaceFile{huggingFaceTestFile("model-Q4_K_M.gguf")}})
	})
	s := &Server{}
	router := gin.New()
	router.GET("/search", s.HuggingFaceSearchHandler)
	router.GET("/files", s.HuggingFaceFilesHandler)
	for _, route := range []string{"/search?q=Qwen+GGUF", "/files?repository=owner/model"} {
		recorder := httptest.NewRecorder()
		router.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, route, nil))
		if recorder.Code != 200 {
			t.Fatalf("catalog endpoint failed: %d %s", recorder.Code, recorder.Body)
		}
		if strings.HasPrefix(route, "/files") && !strings.Contains(recorder.Body.String(), sha) {
			t.Fatal("revision omitted")
		}
		if strings.HasPrefix(route, "/search") && !strings.Contains(recorder.Body.String(), `"gated":true`) {
			t.Fatal("gated flag omitted")
		}
	}
	for _, route := range []string{"/search?q=x", "/search?q=" + strings.Repeat("x", 201), "/files?repository=../private", "/files?repository=https://evil.invalid/model"} {
		recorder := httptest.NewRecorder()
		router.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, route, nil))
		if recorder.Code != 400 {
			t.Fatalf("unsafe query accepted: %s", route)
		}
	}
	if requests != 2 {
		t.Fatalf("invalid queries reached network: %d requests", requests)
	}
}

func TestHuggingFaceExactFP8SearchAndOfficialGGUFCatalogue(t *testing.T) {
	const source = "Nanbeige/Nanbeige4.3-3B-FP8"
	const base = "Nanbeige/Nanbeige4.3-3B"
	const gguf = base + "-GGUF"
	gin.SetMode(gin.TestMode)
	mockHuggingFaceHTTP(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models":
			if r.URL.Query().Get("search") == source {
				if r.URL.Query().Has("filter") {
					t.Errorf("FP8 search still filters by format: %s", r.URL)
				}
				_, _ = io.WriteString(w, `[{"id":"`+gguf+`","downloads":100,"tags":["gguf"]},{"id":"`+source+`","downloads":5,"tags":["safetensors","fp8"]}]`)
				return
			}
			query := r.URL.Query()
			if query.Get("author") != "Nanbeige" || strings.Join(query["filter"], ",") != "gguf,base_model:quantized:"+base {
				t.Errorf("wrong official GGUF lookup: %s", r.URL)
			}
			_, _ = io.WriteString(w, `[{"id":"thirdparty/copy","tags":["gguf"]},{"id":"`+gguf+`","tags":["gguf"]}]`)
		case "/api/models/" + source:
			_, _ = io.WriteString(w, `{"siblings":[{"rfilename":"model.safetensors"}],"config":{"quantization_config":{"quant_method":"fp8"}},"cardData":{"base_model":"`+base+`"}}`)
		case "/api/models/" + gguf:
			_ = json.NewEncoder(w).Encode(huggingFaceRepository{
				SHA: strings.Repeat("a", 40), Files: []huggingFaceFile{huggingFaceTestFile("Nanbeige4.3-3B-Q8_0.gguf")},
			})
		default:
			t.Errorf("unexpected request: %s", r.URL)
			w.WriteHeader(http.StatusNotFound)
		}
	})
	s := &Server{}
	router := gin.New()
	router.GET("/search", s.HuggingFaceSearchHandler)
	router.GET("/files", s.HuggingFaceFilesHandler)
	get := func(route string, result any) {
		t.Helper()
		recorder := httptest.NewRecorder()
		router.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, route, nil))
		if err := json.Unmarshal(recorder.Body.Bytes(), result); recorder.Code != http.StatusOK || err != nil {
			t.Fatalf("%s => %d %s (%v)", route, recorder.Code, recorder.Body, err)
		}
	}
	var search struct {
		Models []struct {
			ID      string
			Formats []string
		}
	}
	get("/search?q="+url.QueryEscape(source), &search)
	if len(search.Models) != 2 || search.Models[0].ID != source || strings.Join(search.Models[0].Formats, ",") != "safetensors" {
		t.Fatalf("exact FP8 model missing: %+v", search)
	}
	var catalog huggingFaceCatalog
	get("/files?repository="+url.QueryEscape(source), &catalog)
	if !catalog.Safetensors || catalog.QuantMethod != "fp8" || catalog.RelatedGGUF != gguf || len(catalog.Variants) != 0 {
		t.Fatalf("unexpected FP8 catalogue: %+v", catalog)
	}
	var alternative huggingFaceCatalog
	get("/files?repository="+url.QueryEscape(gguf), &alternative)
	if len(alternative.Variants) != 1 || !alternative.Variants[0].Complete || alternative.Variants[0].Quantization != "Q8_0" {
		t.Fatalf("official GGUF was not offered for installation: %+v", alternative)
	}
	if err := pullHuggingFaceGGUF(t.Context(), model.ParseName("huggingface.co/"+source), "", &registryOptions{}, func(api.ProgressResponse) {}); err == nil ||
		!strings.Contains(err.Error(), "publishes Safetensors weights") {
		t.Fatalf("direct FP8 pull didn't return a format error: %v", err)
	}
}

func TestHuggingFaceCatalogDoesNotCacheIncompleteMetadata(t *testing.T) {
	for _, tc := range []struct{ route, bad, good string }{
		{"/search?q=muse", "null", "[]"},
		{"/files?repository=owner/model", `{"error":"unavailable"}`, `{"siblings":[]}`},
		{"/files?repository=owner/model", `{"siblings":[{"rfilename":"model.gguf"}]}`, `{"siblings":[]}`},
	} {
		t.Run(tc.bad, func(t *testing.T) {
			requests := 0
			mockHuggingFaceHTTP(t, func(w http.ResponseWriter, r *http.Request) {
				requests++
				if requests == 1 {
					_, _ = io.WriteString(w, tc.bad)
				} else {
					_, _ = io.WriteString(w, tc.good)
				}
			})
			s := &Server{}
			router := gin.New()
			router.GET("/search", s.HuggingFaceSearchHandler)
			router.GET("/files", s.HuggingFaceFilesHandler)
			for _, want := range []int{502, 200, 200} {
				rec := httptest.NewRecorder()
				router.ServeHTTP(rec, httptest.NewRequest("GET", tc.route, nil))
				if rec.Code != want {
					t.Errorf("expected %d, got %d: %s", want, rec.Code, rec.Body)
				}
			}
			if requests != 2 {
				t.Errorf("wanted retry then cache hit, got %d metadata requests", requests)
			}
		})
	}
}

func TestHuggingFaceMetadataRequiresCompleteResponses(t *testing.T) {
	for _, status := range []int{http.StatusAccepted, http.StatusPartialContent} {
		mockHuggingFaceHTTP(t, func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(status)
			_, _ = io.WriteString(w, "[]")
		})
		if _, err := searchHuggingFaceModels(t.Context(), nil); err == nil {
			t.Errorf("accepted incomplete search response with status %d", status)
		}
	}
}

func TestHuggingFaceQuantizationFollowsWeightFile(t *testing.T) {
	for name, want := range map[string]string{
		"Nano-MXFP4_MOE.gguf":                "MXFP4_MOE",
		"Q4_K_M/Nano-NVFP4.gguf":             "NVFP4",
		"Q4_K_M/Nano-MXFP4_MOE.gguf":         "MXFP4_MOE",
		"MXFP4_MOE/Nano-00001-of-00002.gguf": "MXFP4_MOE",
		"Loyal-Puli-1.5-30B-TQ1_G.gguf":      "TQ1_G",
		"TQ1_G/Muse-TQ1_0.gguf":              "TQ1_0",
		"TQ1_G/Muse.gguf":                    "TQ1_G",
		"Muse-TQ2_G.gguf":                    "",
	} {
		if got := huggingFaceQuantLabel(name); got != want {
			t.Errorf("%s: got %q, want %q", name, got, want)
		}
	}
}

func TestHuggingFaceMetadataPinsCommitAndRejectsOversizedResponses(t *testing.T) {
	sha := strings.Repeat("c", 40)
	name := model.ParseName("huggingface.co/owner/model")
	mockHuggingFaceHTTP(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/models/owner/model/revision/"+sha {
			t.Fatalf("selection not pinned: %v", r.URL)
		}
		_ = json.NewEncoder(w).Encode(huggingFaceRepository{SHA: sha})
	})
	if _, err := readHuggingFaceRepository(t.Context(), name, &registryOptions{HuggingFace: huggingFaceSelection{Revision: sha}}); err != nil {
		t.Fatal(err)
	}
	http.DefaultTransport = huggingFaceRoundTrip(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"sha":"` + strings.Repeat("d", 40) + `","siblings":[]}`))}, nil
	})
	if _, err := readHuggingFaceRepository(t.Context(), name, &registryOptions{HuggingFace: huggingFaceSelection{Revision: sha}}); err == nil || !strings.Contains(err.Error(), "revision changed") {
		t.Fatalf("different revision was accepted: %v", err)
	}
	http.DefaultTransport = huggingFaceRoundTrip(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"siblings":[]}`))}, nil
	})
	if _, err := readHuggingFaceRepository(t.Context(), name, &registryOptions{HuggingFace: huggingFaceSelection{Revision: sha}}); err == nil {
		t.Fatal("pinned request accepted an unconfirmed revision")
	}
	http.DefaultTransport = huggingFaceRoundTrip(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(strings.Repeat(" ", (8<<20)+1)))}, nil
	})
	if _, err := readHuggingFaceRepository(t.Context(), name, &registryOptions{}); err == nil || !strings.Contains(err.Error(), "too large") {
		t.Fatalf("unbounded response accepted: %v", err)
	}
}

func TestHuggingFaceCatalogRejectsBrokenPartsBeforeDownload(t *testing.T) {
	a := huggingFaceTestFile("model-Q4_K_M-00001-of-00002.gguf")
	a.Size, a.LFS.Size = math.MaxInt64, math.MaxInt64
	dup := huggingFaceTestFile("model-Q4_K_M.gguf")
	for name, files := range map[string][]huggingFaceFile{
		"zero index":       {huggingFaceTestFile("model-Q4_K_M-00000-of-00002.gguf")},
		"zero count":       {huggingFaceTestFile("model-Q4_K_M-00001-of-00000.gguf")},
		"duplicate single": {dup, dup},
		"size overflow":    {a, huggingFaceTestFile("model-Q4_K_M-00002-of-00002.gguf")},
	} {
		t.Run(name, func(t *testing.T) {
			catalog := huggingFaceVariants("org/model", huggingFaceRepository{Files: files})
			if len(catalog.Variants) != 1 || catalog.Variants[0].Complete || catalog.Variants[0].Error == "" || catalog.Variants[0].Size < 0 {
				t.Fatalf("ambiguous or impossible GGUF offered for download: %+v", catalog.Variants)
			}
			if _, err := selectHuggingFaceGGUF(files, "latest"); err == nil {
				t.Fatal("direct download accepted invalid metadata")
			}
		})
	}
}

func TestHuggingFaceCatalogRejectsDuplicateProjector(t *testing.T) {
	projector := huggingFaceTestFile("mmproj-BF16.gguf")
	files := []huggingFaceFile{huggingFaceTestFile("model-Q4_K_M.gguf"), projector, projector}
	catalog := huggingFaceVariants("org/model", huggingFaceRepository{Files: files})
	if len(catalog.Projectors) != 1 || catalog.Projectors[0].Complete == nil || *catalog.Projectors[0].Complete {
		t.Fatalf("duplicate projector offered for download: %+v", catalog.Projectors)
	}
	if _, err := selectHuggingFaceGGUF(files, "latest"); err == nil {
		t.Fatal("selected duplicate projector")
	}
	none := "none"
	if got, err := selectHuggingFaceGGUF(files, "latest", huggingFaceSelection{Projector: &none}); err != nil || len(got) != 1 {
		t.Fatalf("text-only download unavailable: %+v, %v", got, err)
	}
}

func TestHuggingFacePullHandlerRejectsSelectionForRegistryBeforeNetwork(t *testing.T) {
	gin.SetMode(gin.TestMode)
	s := &Server{}
	router := gin.New()
	router.POST("/pull", s.PullHandler)
	for _, req := range []api.PullRequest{
		{Model: "qwen:latest", HuggingFaceFile: "model.gguf"},
		{Model: "huggingface.co/owner/model:Q4_K_M", HuggingFaceFile: "../model.gguf"},
	} {
		body, _ := json.Marshal(req)
		recorder := httptest.NewRecorder()
		request := httptest.NewRequest(http.MethodPost, "/pull", bytes.NewReader(body))
		request.Header.Set("Content-Type", "application/json")
		router.ServeHTTP(recorder, request)
		if recorder.Code != 400 {
			t.Fatalf("invalid selection accepted: %d %s", recorder.Code, recorder.Body)
		}
	}
}

func TestHuggingFaceCatalogCancellationReachesMetadataRequest(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	mockHuggingFaceHTTP(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Context().Err() != context.Canceled {
			t.Fatal("cancellation was discarded")
		}
		w.WriteHeader(503)
	})
	target, _ := url.Parse("https://huggingface.co/api/models")
	if err := readHuggingFaceJSON(ctx, target, &registryOptions{}, new(any)); err == nil {
		t.Fatal("cancelled request succeeded")
	}
}

func TestHuggingFaceFilesEndpointPinsRevisionAndCachesEachRevisionSeparately(t *testing.T) {
	gin.SetMode(gin.TestMode)
	sha := strings.Repeat("a", 40)
	requests := map[string]int{}
	mockHuggingFaceHTTP(t, func(w http.ResponseWriter, r *http.Request) {
		requests[r.URL.Path]++
		value := strings.Repeat("b", 40)
		if strings.HasSuffix(r.URL.Path, "/revision/"+sha) {
			value = sha
		}
		_ = json.NewEncoder(w).Encode(huggingFaceRepository{SHA: value, Files: []huggingFaceFile{huggingFaceTestFile("model-Q4_K_M.gguf")}})
	})
	router := gin.New()
	s := &Server{}
	router.GET("/files", s.HuggingFaceFilesHandler)
	for _, revision := range []string{sha, sha, "", ""} {
		recorder := httptest.NewRecorder()
		router.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/files?repository=owner/model&revision="+revision, nil))
		if recorder.Code != 200 || revision != "" && !strings.Contains(recorder.Body.String(), sha) {
			t.Fatalf("pinned catalog failed: %d %s", recorder.Code, recorder.Body)
		}
	}
	if requests["/api/models/owner/model/revision/"+sha] != 1 || requests["/api/models/owner/model"] != 1 {
		t.Fatalf("metadata repeated or revisions shared: %+v", requests)
	}
	recorder := httptest.NewRecorder()
	router.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/files?repository=owner/model&revision=main", nil))
	if recorder.Code != 400 {
		t.Fatal("moving branch accepted as pinned commit")
	}
}
