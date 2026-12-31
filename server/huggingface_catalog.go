package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"path"
	"regexp"
	"slices"
	"strings"
	"time"
	"unicode/utf16"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/types/model"
)

type huggingFaceSelection model.HuggingFaceSelection

func (s huggingFaceSelection) explicit() bool {
	return s.File != "" || s.Projector != nil || s.Draft != "" || s.Revision != ""
}

var huggingFaceRevision = regexp.MustCompile(`^[0-9a-fA-F]{40,64}$`)
var huggingFaceRepositoryID = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$`)

const huggingFaceQuantPattern = `IQ[1-4]_[A-Z0-9_]+|Q[0-9](?:_[A-Z0-9_]+)?|TQ[12]_0|TQ1_G|BF16|FP16|F16|F32|(?:MX|NV)FP4(?:_MOE)?`

var huggingFaceQuantization = regexp.MustCompile(`(?i)(?:^|[-_.])(` + huggingFaceQuantPattern + `)(?:[-.]|$)`)

// Use the same label for listing and resolving a tag. Some repositories
// put the quantization in the directory only. An explicit filename wins.
func huggingFaceQuantLabel(key string) string {
	for _, name := range []string{path.Base(key), path.Base(path.Dir(key))} {
		if matches := huggingFaceQuantization.FindStringSubmatch(name); len(matches) > 1 {
			return strings.ToUpper(matches[1])
		}
	}
	return ""
}

func isHuggingFaceName(name model.Name) bool {
	return strings.EqualFold(name.Host, "huggingface.co") || strings.EqualFold(name.Host, "hf.co")
}

// Match the desktop client's UTF-16 limit so every listed path can also
// be persisted in the origin sidecar and resumed.
func validHuggingFaceGGUFPath(filename string) bool {
	units := 0
	for _, r := range filename {
		units += utf16.RuneLen(r)
		if units > 1024 || r < 32 || r == 127 || r == '?' || r == '#' {
			return false
		}
	}
	return strings.EqualFold(path.Ext(filename), ".gguf") && validateCreateFilePath(filename) == nil
}

func (s huggingFaceSelection) validate() error {
	projector := valueOrEmpty(s.Projector)
	if projector == "none" {
		projector = ""
	}
	for _, filename := range []string{s.File, projector, s.Draft} {
		if filename == "" {
			continue
		}
		if !validHuggingFaceGGUFPath(filename) {
			return fmt.Errorf("invalid Hugging Face GGUF selection: %q", filename)
		}
	}
	if s.Revision != "" && !huggingFaceRevision.MatchString(s.Revision) {
		return errors.New("Hugging Face revision must be a commit SHA")
	}
	return nil
}

func valueOrEmpty(value *string) string {
	if value != nil {
		return *value
	}
	return ""
}

type huggingFaceRepository struct {
	SHA    string            `json:"sha"`
	Files  []huggingFaceFile `json:"siblings"`
	Config struct {
		Quantization struct {
			Method string `json:"quant_method"`
		} `json:"quantization_config"`
	} `json:"config"`
	CardData struct {
		BaseModel json.RawMessage `json:"base_model"`
	} `json:"cardData"`
}

func isHuggingFaceSafetensors(filename string) bool {
	return strings.HasSuffix(strings.ToLower(filename), ".safetensors") &&
		!strings.Contains(filename, "\\") && validateCreateFilePath(filename) == nil
}

func readHuggingFaceJSON(ctx context.Context, target *url.URL, options *registryOptions, value any) error {
	response, err := makeRequestWithRetry(ctx, http.MethodGet, target, nil, nil, options)
	if err != nil {
		return fmt.Errorf("Hugging Face: %w", err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("incomplete Hugging Face metadata response: HTTP %d", response.StatusCode)
	}
	data, err := streamio.ReadPrefix(response.Body, (8<<20)+1)
	if err != nil {
		return err
	}
	if len(data) > 8<<20 {
		return errors.New("Hugging Face file list is too large")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := json.Unmarshal(data, value); err != nil {
		return fmt.Errorf("invalid Hugging Face response: %w", err)
	}
	return nil
}

func readHuggingFaceRepository(ctx context.Context, name model.Name, options *registryOptions) (huggingFaceRepository, error) {
	var repository huggingFaceRepository
	if err := options.HuggingFace.validate(); err != nil {
		return repository, err
	}
	target := name.BaseURL().JoinPath("api/models", name.Namespace, name.Model)
	if revision := options.HuggingFace.Revision; revision != "" {
		target = target.JoinPath("revision", revision)
	}
	target.RawQuery = "blobs=true"
	err := readHuggingFaceJSON(ctx, target, options, &repository)
	if err == nil && options.HuggingFace.Revision != "" && !strings.EqualFold(repository.SHA, options.HuggingFace.Revision) {
		err = errors.New("Hugging Face repository revision changed; refresh available files")
	}
	if err == nil && repository.SHA != "" && !huggingFaceRevision.MatchString(repository.SHA) {
		err = errors.New("invalid Hugging Face repository revision")
	}
	return repository, err
}

type huggingFaceCatalogFile struct {
	Filename string                   `json:"filename"`
	Size     int64                    `json:"size"`
	Complete *bool                    `json:"complete,omitempty"`
	Error    string                   `json:"error,omitempty"`
	Shards   int                      `json:"shards,omitempty"`
	Files    []huggingFaceCatalogFile `json:"files,omitempty"`
}

type huggingFaceVariant struct {
	Filename     string                   `json:"filename"`
	Quantization string                   `json:"quantization"`
	Files        []huggingFaceCatalogFile `json:"files"`
	Size         int64                    `json:"size"`
	Shards       int                      `json:"shards"`
	Complete     bool                     `json:"complete"`
	Error        string                   `json:"error,omitempty"`
}

type huggingFaceCatalog struct {
	Repository       string                   `json:"repository"`
	Revision         string                   `json:"revision"`
	Variants         []huggingFaceVariant     `json:"variants"`
	Projectors       []huggingFaceCatalogFile `json:"projectors"`
	Drafts           []huggingFaceCatalogFile `json:"drafts,omitempty"`
	UnsupportedFiles int                      `json:"unsupported_files"`
	Safetensors      bool                     `json:"safetensors,omitempty"`
	QuantMethod      string                   `json:"quant_method,omitempty"`
	RelatedGGUF      string                   `json:"related_gguf,omitempty"`
}

func huggingFaceVariants(repository string, source huggingFaceRepository) huggingFaceCatalog {
	result := huggingFaceCatalog{Repository: repository, Revision: source.SHA, Variants: []huggingFaceVariant{}, Projectors: []huggingFaceCatalogFile{}}
	groups := map[huggingFaceGroupKey][]huggingFaceFile{}
	projectorGroups := map[huggingFaceGroupKey][]huggingFaceFile{}
	drafts := map[string]huggingFaceFile{}
	for _, file := range source.Files {
		file = normalizeHuggingFaceFile(file)
		if !strings.HasSuffix(strings.ToLower(file.Filename), ".gguf") {
			result.UnsupportedFiles++
			result.Safetensors = result.Safetensors || isHuggingFaceSafetensors(file.Filename)
			continue
		}
		if !validHuggingFaceGGUFPath(file.Filename) {
			result.UnsupportedFiles++
			continue
		}
		if isHuggingFaceProjector(file.Filename) {
			key := huggingFaceFileGroup(file.Filename)
			projectorGroups[key] = append(projectorGroups[key], file)
			continue
		}
		if isMuseAssistantFile(file.Filename) {
			// Selection rejects duplicate assistants even if only one had a valid digest.
			if _, seen := drafts[file.Filename]; seen {
				drafts[file.Filename] = huggingFaceFile{}
				result.UnsupportedFiles++
			} else {
				drafts[file.Filename] = file
			}
			continue
		}
		if isHuggingFaceDraftHead(file.Filename) || isHuggingFaceLoRA(file.Filename) {
			result.UnsupportedFiles++
			continue
		}
		key := huggingFaceFileGroup(file.Filename)
		groups[key] = append(groups[key], file)
	}
	for _, file := range drafts {
		if file.Filename == "" || validateHuggingFaceFile(file) != nil {
			result.UnsupportedFiles++
			continue
		}
		result.Drafts = append(result.Drafts, huggingFaceCatalogFile{Filename: file.Filename, Size: file.Size})
	}
	for _, files := range projectorGroups {
		slices.SortFunc(files, func(a, b huggingFaceFile) int { return strings.Compare(a.Filename, b.Filename) })
		err := validateHuggingFaceProjector(files)
		complete := err == nil
		projector := huggingFaceCatalogFile{Filename: files[0].Filename, Complete: &complete, Shards: len(files)}
		projector.Size, _ = huggingFaceDownloadSize(files)
		for _, file := range files {
			projector.Files = append(projector.Files, huggingFaceCatalogFile{Filename: file.Filename, Size: file.Size})
		}
		if err != nil {
			projector.Error = err.Error()
		}
		result.Projectors = append(result.Projectors, projector)
	}
	none := "none"
	for key, files := range groups {
		slices.SortFunc(files, func(a, b huggingFaceFile) int { return strings.Compare(a.Filename, b.Filename) })
		variant := huggingFaceVariant{Filename: files[0].Filename, Quantization: "GGUF", Shards: len(files), Files: []huggingFaceCatalogFile{}}
		if label := huggingFaceQuantLabel(key.name); label != "" {
			variant.Quantization = label
		}
		variant.Size, _ = huggingFaceDownloadSize(files)
		for _, file := range files {
			variant.Files = append(variant.Files, huggingFaceCatalogFile{Filename: file.Filename, Size: file.Size})
		}
		_, err := selectHuggingFaceGGUF(files, "", huggingFaceSelection{File: variant.Filename, Projector: &none})
		variant.Complete = err == nil
		if err != nil {
			variant.Error = err.Error()
		}
		result.Variants = append(result.Variants, variant)
	}
	slices.SortFunc(result.Variants, func(a, b huggingFaceVariant) int { return strings.Compare(a.Filename, b.Filename) })
	slices.SortFunc(result.Drafts, func(a, b huggingFaceCatalogFile) int { return strings.Compare(a.Filename, b.Filename) })
	slices.SortFunc(result.Projectors, func(a, b huggingFaceCatalogFile) int { return strings.Compare(a.Filename, b.Filename) })
	if result.Safetensors {
		result.QuantMethod = source.Config.Quantization.Method
	}
	return result
}

type huggingFaceSearchModel struct {
	ID        string          `json:"id"`
	Downloads int64           `json:"downloads"`
	Likes     int64           `json:"likes"`
	Private   bool            `json:"private"`
	Gated     json.RawMessage `json:"gated"`
	Tags      []string        `json:"tags"`
}

func searchHuggingFaceModels(ctx context.Context, params url.Values) ([]huggingFaceSearchModel, error) {
	target := &url.URL{Scheme: "https", Host: "huggingface.co", Path: "/api/models", RawQuery: params.Encode()}
	var models []huggingFaceSearchModel
	err := readHuggingFaceJSON(ctx, target, &registryOptions{}, &models)
	if err == nil && models == nil {
		return nil, errors.New("missing Hugging Face search results")
	}
	return models, err
}

func relatedHuggingFaceGGUF(ctx context.Context, repository string, rawBaseModel json.RawMessage) string {
	var baseModel string
	if json.Unmarshal(rawBaseModel, &baseModel) != nil {
		var baseModels []string
		if json.Unmarshal(rawBaseModel, &baseModels) != nil || len(baseModels) != 1 {
			return ""
		}
		baseModel = baseModels[0]
	}
	if !huggingFaceRepositoryID.MatchString(baseModel) || strings.Contains(baseModel, "..") {
		return ""
	}
	owner, _, _ := strings.Cut(baseModel, "/")
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	models, err := searchHuggingFaceModels(ctx, url.Values{
		"author": {owner}, "filter": {"gguf", "base_model:quantized:" + baseModel},
		"sort": {"downloads"}, "direction": {"-1"}, "limit": {"5"},
	})
	if err != nil {
		return ""
	}
	for _, item := range models {
		itemOwner, _, _ := strings.Cut(item.ID, "/")
		if strings.EqualFold(owner, itemOwner) && !strings.EqualFold(repository, item.ID) &&
			huggingFaceRepositoryID.MatchString(item.ID) && !strings.Contains(item.ID, "..") &&
			slices.Contains(item.Tags, "gguf") {
			return item.ID
		}
	}
	return ""
}

func huggingFaceCatalogError(c *gin.Context, err error) {
	status := http.StatusBadGateway
	if errors.Is(err, os.ErrNotExist) {
		status = http.StatusNotFound
	}
	if errors.Is(err, errUnauthorized) || strings.Contains(err.Error(), "403:") {
		status = http.StatusForbidden
	}
	if errors.Is(err, context.DeadlineExceeded) {
		status = http.StatusGatewayTimeout
	}
	if errors.Is(err, errHuggingFaceCatalogBusy) {
		status = http.StatusTooManyRequests
		c.Header("Retry-After", "1")
	}
	c.JSON(status, gin.H{"error": err.Error()})
}

func (s *Server) HuggingFaceFilesHandler(c *gin.Context) {
	repository := strings.TrimSpace(c.Query("repository"))
	revision := strings.TrimSpace(c.Query("revision"))
	if len(repository) > 256 || !huggingFaceRepositoryID.MatchString(repository) || strings.Contains(repository, "..") {
		c.JSON(http.StatusBadRequest, gin.H{"error": "use a Hugging Face repository in owner/model format"})
		return
	}
	if revision != "" && !huggingFaceRevision.MatchString(revision) {
		c.JSON(http.StatusBadRequest, gin.H{"error": "Hugging Face revision must be a commit SHA"})
		return
	}
	ctx, cancel := context.WithTimeout(c.Request.Context(), 20*time.Second)
	defer cancel()
	ttl := time.Minute
	if revision != "" {
		ttl = 10 * time.Minute
	}
	data, err := huggingFaceMetadata.get(ctx, "files:"+repository+"@"+revision, ttl, func(ctx context.Context) ([]byte, error) {
		source, err := readHuggingFaceRepository(ctx, model.ParseName("huggingface.co/"+repository), &registryOptions{HuggingFace: huggingFaceSelection{Revision: revision}})
		if err != nil {
			return nil, err
		}
		if source.Files == nil {
			return nil, errors.New("missing Hugging Face file list")
		}
		catalogue := huggingFaceVariants(repository, source)
		if source.SHA == "" && (len(catalogue.Variants) > 0 || len(catalogue.Projectors) > 0 || len(catalogue.Drafts) > 0) {
			return nil, errors.New("missing Hugging Face GGUF repository revision")
		}
		if catalogue.Safetensors && !slices.ContainsFunc(catalogue.Variants, func(variant huggingFaceVariant) bool {
			return variant.Complete
		}) {
			catalogue.RelatedGGUF = relatedHuggingFaceGGUF(ctx, repository, source.CardData.BaseModel)
		}
		return json.Marshal(catalogue)
	})
	if err != nil {
		huggingFaceCatalogError(c, err)
		return
	}
	c.Data(http.StatusOK, "application/json; charset=utf-8", data)
}

func (s *Server) HuggingFaceSearchHandler(c *gin.Context) {
	query := strings.TrimSpace(c.Query("q"))
	if len(query) < 2 || len(query) > 200 || strings.ContainsAny(query, "\x00\r\n") {
		c.JSON(http.StatusBadRequest, gin.H{"error": "Hugging Face search requires 2 to 200 characters"})
		return
	}
	ctx, cancel := context.WithTimeout(c.Request.Context(), 15*time.Second)
	defer cancel()
	data, err := huggingFaceMetadata.get(ctx, "search:"+query, 45*time.Second, func(ctx context.Context) ([]byte, error) {
		params := url.Values{"search": {query}, "sort": {"downloads"}, "direction": {"-1"}, "limit": {"40"}}
		source, err := searchHuggingFaceModels(ctx, params)
		if err != nil {
			return nil, err
		}
		// Exact repository IDs always precede approximate matches. For broad
		// queries keep directly installable formats easy to find.
		rank := func(item huggingFaceSearchModel) int {
			if strings.EqualFold(item.ID, query) {
				return 0
			}
			if slices.Contains(item.Tags, "gguf") {
				return 1
			}
			return 2
		}
		slices.SortStableFunc(source, func(a, b huggingFaceSearchModel) int { return rank(a) - rank(b) })
		models := make([]gin.H, 0, min(len(source), 20))
		for _, item := range source {
			if !huggingFaceRepositoryID.MatchString(item.ID) || strings.Contains(item.ID, "..") {
				continue
			}
			formats := make([]string, 0, 2)
			for _, format := range []string{"gguf", "safetensors"} {
				if slices.Contains(item.Tags, format) {
					formats = append(formats, format)
				}
			}
			gated := string(item.Gated)
			models = append(models, gin.H{"id": item.ID, "downloads": item.Downloads, "likes": item.Likes, "private": item.Private, "gated": gated != "" && gated != "false" && gated != "null", "formats": formats})
			if len(models) == 20 {
				break
			}
		}
		return json.Marshal(gin.H{"models": models, "source": "huggingface"})
	})
	if err != nil {
		huggingFaceCatalogError(c, err)
		return
	}
	c.Data(http.StatusOK, "application/json; charset=utf-8", data)
}
