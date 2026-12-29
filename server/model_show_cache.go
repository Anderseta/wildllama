package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	internalcloud "github.com/ollama/ollama/internal/cloud"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/version"
	"golang.org/x/sync/singleflight"
)

/*
The /api/show cache stores full api.ShowResponse values because callers use
more than capabilities: launch flows also need context length, embeddings
metadata, quantization details, remote metadata, and model-specific fields.
TODO(parthsareen): Consider removing show cache if /api/tags grows to cover
the remaining callers.

Local model entries are stored lazily by canonical model name, runner, and
verbose flag, with the manifest digest recorded in the entry. The manifest
digest is the freshness boundary: if the model content changes, the digest
changes, so the previous response is replaced instead of accumulating under an
old digest key.
Requests with System or Options overlays bypass the cache because those overlays
mutate the effective show response.

Cloud model entries are keyed by normalized cloud base model name and verbose.
They use stale-while-revalidate behavior: a warm read returns the cached
response immediately and starts a throttled background refresh for that model.
Cold cloud reads preserve existing proxy behavior. Local and cloud entries live
in separate maps, so a local "qwen3.5" and an explicit "qwen3.5:cloud" cannot
collide. The cloud suffix is request routing intent; api.ShowResponse does not
carry a model-name field to reconstruct on the way out.

The cache is process-local. Cloud startup hydration runs asynchronously from
cloud tags, while local show responses are populated on demand. No show
responses are written to or read from ~/.ollama/cache/show. That keeps cache
lifetime tied to the server process and avoids snapshot freshness and
invalidation cases for this iteration.
*/

const (
	modelShowCloudFetchTimeout         = 3 * time.Second
	modelShowCloudReadRefreshCooldown  = 5 * time.Second
	modelShowCloudHydrationConcurrency = 4
	modelShowCacheMaxEntries           = 128
	modelShowCacheMaxBytes             = 64 << 20
)

var errModelShowNoCloud = errors.New("cloud disabled")

// modelShowCache owns process-local show response caches for local and cloud
// models. Entries are immutable after publication. Readers that need to
// mutate a response receive an independent copy.
type modelShowCache struct {
	mu           sync.RWMutex
	localFlights singleflight.Group

	local                       map[modelShowLocalKey]modelShowLocalEntry
	cloud                       map[modelShowCloudKey]*api.ShowResponse
	cloudUsage                  map[modelShowCloudKey]modelShowCacheUsage
	bytes, maxBytes, maxEntries int
	clock                       uint64

	cloudRefreshing           map[modelShowCloudKey]bool
	cloudNextReadRefreshAfter map[modelShowCloudKey]time.Time

	once   sync.Once
	client *http.Client
	// Like GetModelInfo, the loader returns fresh, caller-owned mutable fields.
	getModelInfo func(api.ShowRequest) (*api.ShowResponse, error)
}

// modelShowLocalKey describes the local cache slot for a model response. The
// manifest digest is stored in the entry instead of the key so a pulled or
// recreated model replaces the previous response for each request variant.
//
// Manifest resolution happens before local cache lookup, so stale entries are
// not served. A shared byte/entry budget evicts old local and cloud responses.
type modelShowLocalKey struct {
	Model           string
	Runner          string
	Verbose         bool
	SpeculativeInfo bool
}

func localShowVariant(name, runner string, req api.ShowRequest) modelShowLocalKey {
	return modelShowLocalKey{
		Model: name, Runner: runner, Verbose: req.Verbose, SpeculativeInfo: req.SpeculativeInfo,
	}
}

type modelShowLocalEntry struct {
	Digest   string
	Response *api.ShowResponse
	modelShowCacheUsage
}

type modelShowCacheUsage struct {
	Bytes int
	Used  uint64
}

// modelShowCloudKey intentionally excludes any local digest because cloud
// models are refreshed through SWR and normalized by cloud base model name.
type modelShowCloudKey struct {
	Model   string
	Verbose bool
}

func newModelShowCache() *modelShowCache {
	return &modelShowCache{
		local:                     make(map[modelShowLocalKey]modelShowLocalEntry),
		cloud:                     make(map[modelShowCloudKey]*api.ShowResponse),
		cloudUsage:                make(map[modelShowCloudKey]modelShowCacheUsage),
		maxBytes:                  modelShowCacheMaxBytes,
		maxEntries:                modelShowCacheMaxEntries,
		cloudRefreshing:           make(map[modelShowCloudKey]bool),
		cloudNextReadRefreshAfter: make(map[modelShowCloudKey]time.Time),
		client:                    http.DefaultClient,
		getModelInfo:              GetModelInfo,
	}
}

// modelShowCacheable returns whether a request can use the shared show cache.
// System and Options overlays are request-specific response variants, so v1
// bypasses caching for those rather than expanding the key space.
func modelShowCacheable(req api.ShowRequest) bool {
	return req.System == "" && len(req.Options) == 0
}

// Start kicks off non-blocking startup hydration for cloud entries. Local show
// responses stay lazy because even non-verbose show must load GGUF metadata that
// is expensive for large model stores.
func (c *modelShowCache) Start(ctx context.Context) {
	c.once.Do(func() {
		slog.Debug("starting model show cache")
		go c.runStartup(ctx)
	})
}

// runStartup hydrates the cloud cache. It is only called in a goroutine from
// Start, so cloud requests cannot delay the listener from accepting traffic.
func (c *modelShowCache) runStartup(ctx context.Context) {
	if err := c.hydrateCloud(ctx); err != nil {
		switch {
		case errors.Is(err, context.Canceled):
		case errors.Is(err, errModelShowNoCloud):
			slog.Debug("skipping model show cloud cache hydration because cloud is disabled")
		default:
			slog.Warn("model show cloud cache hydration failed", "error", err)
		}
	}
}

// GetLocal returns a cached local show response when the current manifest
// digest matches. On a miss, it falls back to GetModelInfo, stores non-remote
// local responses, and returns an independently owned response to the caller.
func (c *modelShowCache) GetLocal(req api.ShowRequest) (*api.ShowResponse, error) {
	return c.GetLocalContext(context.Background(), req)
}

// GetLocalContext lets a disconnected request leave a shared metadata lookup
// without canceling the parse needed by another caller or the cache itself.
func (c *modelShowCache) GetLocalContext(ctx context.Context, req api.ShowRequest) (*api.ShowResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !modelShowCacheable(req) {
		return c.getModelInfo(req)
	}
	key, err := resolveShowLocalKey(req)
	if err != nil {
		return nil, err
	}
	return c.localResponse(ctx, req, key, cloneShowResponse)
}

// onShared runs only for cache-owned or coalesced results. A sole caller
// on a cache miss already owns its result.
func (c *modelShowCache) localResponse(ctx context.Context, req api.ShowRequest, key modelShowLocalKey, onShared func(*api.ShowResponse) *api.ShowResponse) (*api.ShowResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	digest, err := key.currentDigest()
	if err != nil {
		return nil, err
	}
	if resp, ok := c.localSnapshot(key, digest); ok {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		return onShared(resp), nil
	}

	load := func() (value any, err error) {
		// DoChan executes outside net/http's request recovery boundary. Keep
		// a bad metadata lookup scoped to this result instead of terminating
		// the server through singleflight's asynchronous panic propagation.
		defer func() {
			if cause := recover(); cause != nil {
				slog.Error("model show metadata lookup panicked", "model", key.Model, "cause", cause)
				value, err = nil, errors.New("model metadata lookup failed")
			}
		}()
		if response, ok := c.getLocal(key, digest); ok {
			return response, nil
		}
		req.Model = key.Model
		response, err := c.getModelInfo(req)
		if err != nil {
			return nil, err
		}
		// An older parse must not evict a newer manifest's cache entry.
		_, current, lookupError := modelShowLocalKeyForRequest(req)
		if response.RemoteHost == "" && lookupError == nil && current == digest {
			c.setLocal(key, digest, response)
		}
		return response, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	flightKey := key.Model + "\x00" + key.Runner + "\x00" + strconv.FormatBool(key.Verbose) + "\x00" + strconv.FormatBool(key.SpeculativeInfo) + "\x00" + digest
	var loaded singleflight.Result
	if ctx.Done() == nil {
		// Internal callers without cancellation need no extra worker/channel.
		loaded.Val, loaded.Err, loaded.Shared = c.localFlights.Do(flightKey, load)
	} else {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case loaded = <-c.localFlights.DoChan(flightKey, load):
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if loaded.Err != nil {
		return nil, loaded.Err
	}
	response := loaded.Val.(*api.ShowResponse)
	if loaded.Shared {
		return onShared(response), nil
	}
	// GetModelInfo creates a request-owned response; setLocal retains an
	// independent clone. A single waiter can own this result without a
	// second copy of its potentially large vocabulary or tensor arrays.
	return response, nil
}

// GetCloudSWR returns a cached cloud show response and triggers a throttled
// background refresh. The boolean is false on a cold miss so callers can
// preserve existing synchronous proxy behavior.
func (c *modelShowCache) GetCloudSWR(ctx context.Context, req api.ShowRequest) (*api.ShowResponse, bool) {
	return c.cloudResponse(ctx, req, cloneShowResponse)
}

func (c *modelShowCache) cloudResponse(ctx context.Context, req api.ShowRequest, onShared func(*api.ShowResponse) *api.ShowResponse) (*api.ShowResponse, bool) {
	// Startup hydration and revalidation only fetch ordinary, unmodified
	// metadata. Let the proxy request any additional fields from the source.
	if !modelShowCacheable(req) || req.SpeculativeInfo || (ctx != nil && ctx.Err() != nil) {
		return nil, false
	}
	key := modelShowCloudKeyForModel(req.Model, req.Verbose)
	resp, ok := c.cloudSnapshot(key)
	if !ok {
		return nil, false
	}

	c.triggerCloudRefreshOnRead(ctx, key)
	return onShared(resp), true
}

func (c *modelShowCache) getLocal(key modelShowLocalKey, digest string) (*api.ShowResponse, bool) {
	resp, ok := c.localSnapshot(key, digest)
	return cloneShowResponse(resp), ok
}

func (c *modelShowCache) localSnapshot(key modelShowLocalKey, digest string) (*api.ShowResponse, bool) {
	c.mu.Lock()
	entry, ok := c.local[key]
	if ok && entry.Digest == digest && entry.Response != nil {
		c.clock++
		entry.Used = c.clock
		c.local[key] = entry
	}
	c.mu.Unlock()
	if !ok || entry.Digest != digest || entry.Response == nil {
		return nil, false
	}
	return entry.Response, true
}

func (c *modelShowCache) setLocal(key modelShowLocalKey, digest string, resp *api.ShowResponse) {
	c.mu.RLock()
	limit := c.maxBytes
	c.mu.RUnlock()
	cost, fits := modelShowResponseBytes(resp, limit-len(key.Model)-len(key.Runner)-len(digest)-128)
	cost += len(key.Model) + len(key.Runner) + len(digest) + 128
	var response *api.ShowResponse
	if fits {
		response = cloneShowResponse(resp)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.removeLocalLocked(key)
	if !fits || response == nil || !c.reserveLocked(cost) {
		return
	}
	c.clock++
	c.local[key] = modelShowLocalEntry{
		Digest:              digest,
		Response:            response,
		modelShowCacheUsage: modelShowCacheUsage{Bytes: cost, Used: c.clock},
	}
	c.bytes += cost
}

func (c *modelShowCache) invalidateLocal(name model.Name) {
	c.mu.Lock()
	defer c.mu.Unlock()

	modelName := name.String()
	for key := range c.local {
		if key.Model == modelName {
			c.removeLocalLocked(key)
		}
	}
}

func (c *modelShowCache) getCloud(key modelShowCloudKey) (*api.ShowResponse, bool) {
	resp, ok := c.cloudSnapshot(key)
	return cloneShowResponse(resp), ok
}

func (c *modelShowCache) cloudSnapshot(key modelShowCloudKey) (*api.ShowResponse, bool) {
	c.mu.Lock()
	resp, ok := c.cloud[key]
	if ok && resp != nil {
		c.clock++
		usage := c.cloudUsage[key]
		usage.Used = c.clock
		c.cloudUsage[key] = usage
	}
	c.mu.Unlock()
	if !ok || resp == nil {
		return nil, false
	}
	return resp, true
}

// Startup and cold lookups must not overwrite an entry installed in flight.
func (c *modelShowCache) setCloud(key modelShowCloudKey, resp *api.ShowResponse) {
	c.replaceCloud(key, nil, resp)
}

func (c *modelShowCache) replaceCloud(key modelShowCloudKey, previous, resp *api.ShowResponse) {
	c.mu.RLock()
	limit := c.maxBytes
	c.mu.RUnlock()
	cost, fits := modelShowResponseBytes(resp, limit-len(key.Model)-128)
	if !fits || resp == nil {
		return
	}
	cost += len(key.Model) + 128
	response := cloneShowResponse(resp)
	c.mu.Lock()
	defer c.mu.Unlock()
	// Published responses are immutable. Pointer equality identifies exactly
	// the entry being refreshed, including if it was evicted and reinserted.
	if c.cloud[key] != previous || cost > c.maxBytes || c.maxEntries <= 0 {
		return
	}
	c.removeCloudLocked(key)
	if !c.reserveLocked(cost) {
		return
	}
	c.clock++
	c.cloud[key] = response
	c.cloudUsage[key] = modelShowCacheUsage{Bytes: cost, Used: c.clock}
	c.bytes += cost
}

func (c *modelShowCache) beginCloudReadRefresh(key modelShowCloudKey) bool {
	c.mu.Lock()
	defer c.mu.Unlock()

	now := time.Now()
	if c.cloudRefreshing[key] || now.Before(c.cloudNextReadRefreshAfter[key]) {
		return false
	}

	c.cloudRefreshing[key] = true
	return true
}

func (c *modelShowCache) endCloudReadRefresh(key modelShowCloudKey) {
	c.mu.Lock()
	delete(c.cloudRefreshing, key)
	if c.cloud[key] != nil {
		c.cloudNextReadRefreshAfter[key] = time.Now().Add(modelShowCloudReadRefreshCooldown)
	} else {
		delete(c.cloudNextReadRefreshAfter, key)
	}
	c.mu.Unlock()
}

// triggerCloudRefreshOnRead starts the revalidation side of SWR.
func (c *modelShowCache) triggerCloudRefreshOnRead(ctx context.Context, key modelShowCloudKey) {
	if !c.beginCloudReadRefresh(key) {
		return
	}
	ctx = cacheRefreshContext(ctx)

	slog.Debug("triggering model show cloud refresh on read", "model", key.Model, "verbose", key.Verbose)
	go func() {
		defer c.endCloudReadRefresh(key)

		if err := c.refreshCloud(ctx, key); err != nil {
			switch {
			case errors.Is(err, context.Canceled):
			case errors.Is(err, errModelShowNoCloud):
				slog.Debug("skipping model show cloud read refresh because cloud is disabled", "model", key.Model)
			default:
				slog.Warn("model show cloud read refresh failed", "model", key.Model, "error", err)
			}
		}
	}()
}

// refreshCloud fetches and stores one cloud show response. Refresh failures are
// returned without touching the existing cached entry, which preserves stale
// data for future reads.
func (c *modelShowCache) refreshCloud(ctx context.Context, key modelShowCloudKey) error {
	if disabled, _ := internalcloud.Status(); disabled {
		return errModelShowNoCloud
	}

	c.mu.RLock()
	previous := c.cloud[key]
	c.mu.RUnlock()
	if previous == nil {
		return nil
	}
	resp, err := c.fetchCloudShow(ctx, key.Model, key.Verbose)
	if err != nil {
		return err
	}

	c.replaceCloud(key, previous, resp)
	return nil
}

// hydrateCloud refreshes cloud show entries by listing cloud tags and fetching
// /api/show for each returned model with bounded concurrency. Per-model show
// failures are logged and skipped so one bad cloud entry does not prevent the
// rest of the cache from warming.
func (c *modelShowCache) hydrateCloud(ctx context.Context) error {
	if disabled, _ := internalcloud.Status(); disabled {
		return errModelShowNoCloud
	}

	models, err := c.fetchCloudTags(ctx)
	if err != nil {
		return err
	}

	jobs := make(chan string)
	var wg sync.WaitGroup

	worker := func() {
		defer wg.Done()
		for modelName := range jobs {
			if ctx.Err() != nil {
				continue
			}

			key := modelShowCloudKeyForModel(modelName, false)
			resp, err := c.fetchCloudShow(ctx, key.Model, key.Verbose)
			if err != nil {
				slog.Warn("failed to hydrate cloud model show cache", "model", key.Model, "error", err)
				continue
			}

			c.setCloud(key, resp)
		}
	}

	workers := min(modelShowCloudHydrationConcurrency, max(1, len(models)))
	for range workers {
		wg.Add(1)
		go worker()
	}

sendLoop:
	for _, modelName := range models {
		select {
		case <-ctx.Done():
			break sendLoop
		case jobs <- modelName:
		}
	}
	close(jobs)
	wg.Wait()

	if err := ctx.Err(); err != nil {
		return err
	}

	return nil
}

// fetchCloudTags returns de-duplicated cloud model names normalized to their
// show-cache key form. It accepts either ListModelResponse.Model or the legacy
// Name field because /api/tags responses may contain both.
func (c *modelShowCache) fetchCloudTags(ctx context.Context) ([]string, error) {
	var payload api.ListResponse
	if err := c.doCloudJSON(ctx, http.MethodGet, "/api/tags", nil, &payload); err != nil {
		return nil, err
	}

	seen := make(map[string]struct{}, len(payload.Models))
	models := make([]string, 0, len(payload.Models))
	for _, item := range payload.Models {
		name := strings.TrimSpace(item.Model)
		if name == "" {
			name = strings.TrimSpace(item.Name)
		}
		name = modelShowNormalizeCloudModel(name)
		if name == "" {
			continue
		}
		if _, ok := seen[name]; ok {
			continue
		}
		seen[name] = struct{}{}
		models = append(models, name)
	}

	return models, nil
}

func (c *modelShowCache) fetchCloudShow(ctx context.Context, modelName string, verbose bool) (*api.ShowResponse, error) {
	payload := api.ShowRequest{
		Model:   modelShowNormalizeCloudModel(modelName),
		Verbose: verbose,
	}

	var resp struct {
		*api.ShowResponse
		Error string `json:"error"`
	}
	if err := c.doCloudJSON(ctx, http.MethodPost, "/api/show", payload, &resp); err != nil {
		return nil, err
	}
	if resp.ShowResponse == nil || resp.Error != "" {
		return nil, errors.New("cloud show response missing valid model metadata")
	}
	if resp.ModelInfo == nil {
		resp.ModelInfo = map[string]any{}
	}
	return resp.ShowResponse, nil
}

// doCloudJSON is the cache's direct cloud client. It mirrors the cloud proxy's
// signing and client-version behavior but uses an internal timeout because
// hydration and refreshes must not hang indefinitely.
func (c *modelShowCache) doCloudJSON(ctx context.Context, method, path string, payload any, out any) error {
	reqCtx, cancel := context.WithTimeout(ctx, modelShowCloudFetchTimeout)
	defer cancel()

	baseURL, err := url.Parse(cloudProxyBaseURL)
	if err != nil {
		return err
	}
	targetURL := baseURL.ResolveReference(&url.URL{Path: path})

	var body io.Reader
	if payload != nil {
		data, err := json.Marshal(payload)
		if err != nil {
			return err
		}
		body = bytes.NewReader(data)
	}

	req, err := http.NewRequestWithContext(reqCtx, method, targetURL.String(), body)
	if err != nil {
		return err
	}
	req.Header.Set("Accept", "application/json")
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if clientVersion := strings.TrimSpace(version.Version); clientVersion != "" {
		req.Header.Set(cloudProxyClientVersionHeader, clientVersion)
	}

	if err := cloudProxySignRequest(req.Context(), req); err != nil {
		return err
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
		return modelShowStatusError(resp, data)
	}
	if len(resp.Header.Values("Content-Range")) != 0 {
		return errors.New("partial cloud model metadata")
	}
	// Bound the decoded body (including compressed responses) before
	// charging the separately computed in-memory cost to the shared cache.
	limited := &io.LimitedReader{R: resp.Body, N: modelShowCacheMaxBytes + 1}
	err = streamio.NewDecoder(limited).DecodeOne(reqCtx, out, "cloud model metadata")
	if limited.N == 0 {
		return errors.New("cloud model metadata exceeds cache budget")
	}
	return err
}

// modelShowStatusError preserves the important error shape from cloud
// responses, including AuthorizationError for 401s and StatusError otherwise.
func modelShowStatusError(resp *http.Response, body []byte) error {
	if resp.StatusCode == http.StatusUnauthorized {
		err := api.AuthorizationError{
			StatusCode: resp.StatusCode,
			Status:     resp.Status,
		}
		_ = json.Unmarshal(body, &err)
		if err.Status == "" {
			err.Status = resp.Status
		}
		return err
	}

	statusErr := api.StatusError{
		StatusCode: resp.StatusCode,
		Status:     resp.Status,
	}
	if err := json.Unmarshal(body, &statusErr); err != nil || statusErr.ErrorMessage == "" {
		statusErr.ErrorMessage = strings.TrimSpace(string(body))
	}
	return statusErr
}

// modelShowLocalKeyForRequest normalizes a local show request to the canonical
// on-disk model name and returns the current manifest digest used to validate
// the cached entry.
func modelShowLocalKeyForRequest(req api.ShowRequest) (modelShowLocalKey, string, error) {
	key, err := resolveShowLocalKey(req)
	if err != nil {
		return modelShowLocalKey{}, "", err
	}
	digest, err := key.currentDigest()
	if err != nil {
		return modelShowLocalKey{}, "", err
	}
	return key, digest, nil
}

func resolveShowLocalKey(req api.ShowRequest) (modelShowLocalKey, error) {
	runner, err := normalizeRunner(req.Runner)
	if err != nil {
		return modelShowLocalKey{}, err
	}

	name := model.ParseName(req.Model)
	if !name.IsValid() {
		return modelShowLocalKey{}, model.Unqualified(name)
	}
	name, err = getExistingName(name)
	if err != nil {
		return modelShowLocalKey{}, err
	}

	return localShowVariant(name.String(), runner, req), nil
}

// The HTTP handler has already verified the spelling and selected the runner.
// Reuse that name, but still verify the current manifest on each cache hit.
func (key modelShowLocalKey) currentDigest() (string, error) {
	mf, err := manifest.ParseNamedManifestForRunner(model.ParseName(key.Model), key.Runner)
	if err != nil {
		return "", err
	}
	return mf.LocalRevision()
}

func modelShowCloudKeyForModel(modelName string, verbose bool) modelShowCloudKey {
	return modelShowCloudKey{
		Model:   modelShowNormalizeCloudModel(modelName),
		Verbose: verbose,
	}
}

// modelShowNormalizeCloudModel strips explicit cloud source syntax, including
// legacy "-cloud" tags, so :cloud and -cloud forms share a cache entry.
func modelShowNormalizeCloudModel(modelName string) string {
	modelName = strings.TrimSpace(modelName)
	if modelName == "" {
		return ""
	}
	if base, stripped := modelref.StripCloudSourceTag(modelName); stripped {
		return strings.TrimSpace(base)
	}
	return modelName
}

// cloneShowResponse deep-copies mutable fields of api.ShowResponse before
// storing or returning cached entries. The response contains maps and slices,
// and some handlers mutate ModelInfo before writing JSON.
func cloneShowResponse(in *api.ShowResponse) *api.ShowResponse {
	if in == nil {
		return nil
	}

	out := *in
	out.Thinking = in.Thinking.Clone()
	out.ModelOptions = cloneAnyMap(in.ModelOptions)
	if in.SpeculativeInfo != nil {
		info := *in.SpeculativeInfo
		info.TargetDigests = slices.Clone(info.TargetDigests)
		info.DraftDigests = slices.Clone(info.DraftDigests)
		out.SpeculativeInfo = &info
	}
	out.Details.Families = slices.Clone(in.Details.Families)
	out.Messages = cloneMessages(in.Messages)
	out.Capabilities = slices.Clone(in.Capabilities)
	out.Voices = slices.Clone(in.Voices)
	out.Manifests = slices.Clone(in.Manifests)
	out.ModelInfo = cloneAnyMap(in.ModelInfo)
	out.ProjectorInfo = cloneAnyMap(in.ProjectorInfo)
	out.Tensors = cloneTensors(in.Tensors)
	return &out
}

func cloneMessages(in []api.Message) []api.Message {
	if in == nil {
		return nil
	}
	out := make([]api.Message, len(in))
	for i, msg := range in {
		out[i] = msg
		if msg.Images != nil {
			out[i].Images = make([]api.ImageData, len(msg.Images))
			for j, image := range msg.Images {
				out[i].Images[j] = slices.Clone(image)
			}
		}
		out[i].ToolCalls = slices.Clone(msg.ToolCalls)
		for j := range out[i].ToolCalls {
			var args api.ToolCallFunctionArguments
			for key, value := range msg.ToolCalls[j].Function.Arguments.All() {
				args.Set(key, cloneAny(value))
			}
			out[i].ToolCalls[j].Function.Arguments = args
		}
	}
	return out
}

func cloneTensors(in []api.Tensor) []api.Tensor {
	if in == nil {
		return nil
	}
	out := make([]api.Tensor, len(in))
	for i, tensor := range in {
		out[i] = tensor
		out[i].Shape = slices.Clone(tensor.Shape)
	}
	return out
}

func cloneAnyMap(in map[string]any) map[string]any {
	if in == nil {
		return nil
	}
	out := make(map[string]any, len(in))
	for k, v := range in {
		out[k] = cloneAny(v)
	}
	return out
}

func cloneAny(v any) any {
	switch v := v.(type) {
	case map[string]any:
		return cloneAnyMap(v)
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			out[i] = cloneAny(item)
		}
		return out
	case []string:
		return slices.Clone(v)
	case []bool:
		return slices.Clone(v)
	case []int:
		return slices.Clone(v)
	case []int8:
		return slices.Clone(v)
	case []int16:
		return slices.Clone(v)
	case []int32:
		return slices.Clone(v)
	case []int64:
		return slices.Clone(v)
	case []uint:
		return slices.Clone(v)
	case []uint8:
		return slices.Clone(v)
	case []uint16:
		return slices.Clone(v)
	case []uint32:
		return slices.Clone(v)
	case []uint64:
		return slices.Clone(v)
	case []float32:
		return slices.Clone(v)
	case []float64:
		return slices.Clone(v)
	default:
		return v
	}
}
