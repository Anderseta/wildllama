package server

import (
	"bytes"
	"cmp"
	"context"
	crand "crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"io"
	"io/fs"
	"log/slog"
	"maps"
	"math"
	"math/rand"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"os/signal"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/gin-contrib/cors"
	"github.com/gin-gonic/gin"
	"golang.org/x/image/webp"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/auth"
	"github.com/ollama/ollama/decision"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/imagegen"
	internalcloud "github.com/ollama/ollama/internal/cloud"
	"github.com/ollama/ollama/internal/proxy"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/template"
	thinkingparser "github.com/ollama/ollama/thinking"
	"github.com/ollama/ollama/tools"
	"github.com/ollama/ollama/types/errtypes"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/version"
)

const signinURLStr = "https://ollama.com/connect?name=%s&key=%s"

const (
	cloudErrRemoteInferenceUnavailable    = "remote model is unavailable"
	cloudErrRemoteModelDetailsUnavailable = "remote model details are unavailable"
	cloudErrWebSearchUnavailable          = "web search is unavailable"
	cloudErrWebFetchUnavailable           = "web fetch is unavailable"
	cloudErrBalanceUnavailable            = "balance is unavailable"
	cloudErrUsageUnavailable              = "usage is unavailable"
	copilotChatUserAgentPrefix            = "GitHubCopilotChat/"
)

func writeModelRefParseError(c *gin.Context, err error, fallbackStatus int, fallbackMessage string) {
	switch {
	case errors.Is(err, errConflictingModelSource):
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
	case errors.Is(err, model.ErrUnqualifiedName):
		c.JSON(http.StatusBadRequest, gin.H{"error": errtypes.InvalidModelNameErrMsg})
	default:
		c.JSON(fallbackStatus, gin.H{"error": fallbackMessage})
	}
}

func shouldUseHarmony(model *Model) bool {
	if slices.Contains([]string{"gptoss", "gpt-oss"}, model.Config.ModelFamily) {
		// heuristic to check whether the template expects to be parsed via harmony:
		// search for harmony tags that are nearly always used
		if model.Template.Contains("<|start|>") && model.Template.Contains("<|end|>") {
			return true
		}
	}

	return false
}

func parserNameForModel(m *Model) string {
	if m.Config.Parser != "" {
		return m.Config.Parser
	}
	if shouldUseHarmony(m) {
		return "harmony"
	}
	return ""
}

func experimentEnabled(name string) bool {
	return slices.Contains(strings.Split(os.Getenv("OLLAMA_EXPERIMENT"), ","), name)
}

var useClient2 = experimentEnabled("client2")

var mode string = gin.DebugMode

type Server struct {
	addr          net.Addr
	sched         *Scheduler
	defaultNumCtx int
	requestLogger *inferenceRequestLogger
	modelCaches   *modelCaches
	admissionOnce sync.Once
	admission     *inferenceAdmission
	imagesOnce    sync.Once
	images        *imageService
	identityOnce  sync.Once
	versionReply  versionResponse
	versionJSON   []byte
}

func init() {
	switch mode {
	case gin.DebugMode:
	case gin.ReleaseMode:
	case gin.TestMode:
	default:
		mode = gin.DebugMode
	}

	gin.SetMode(mode)

	// Tell renderers to use [img] tags
	renderers.RenderImgTags = true
}

var errRequired = errors.New("is required")

func (s *Server) modelOptions(model *Model, requestOpts map[string]any) (api.Options, error) {
	return s.modelOptionsWithEmbeddingBatchDefault(model, requestOpts, shouldApplyEmbeddingBatchDefault(model, requestOpts))
}

func (s *Server) modelOptionsWithEmbeddingBatchDefault(model *Model, requestOpts map[string]any, applyEmbeddingBatchDefault bool) (api.Options, error) {
	opts := api.DefaultOptions()
	if opts.NumCtx == 0 {
		opts.NumCtx = s.defaultNumCtx
	}

	// api.Options stores defaulted values, so lower layers cannot distinguish
	// an unset draft_num_predict from the default. Track that while we still
	// have the raw model/request option maps.
	draftNumPredictSet := hasOption(requestOpts, "draft_num_predict")
	if model != nil {
		draftNumPredictSet = draftNumPredictSet || hasOption(model.Options, "draft_num_predict")
		if err := opts.FromMap(model.GenerationDefaults); err != nil {
			return api.Options{}, err
		}
		if err := opts.FromMap(model.Options); err != nil {
			return api.Options{}, err
		}
	}

	warnDeprecatedOptions(requestOpts)
	if err := opts.FromMap(requestOpts); err != nil {
		return api.Options{}, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: err.Error()}
	}

	if applyEmbeddingBatchDefault {
		opts.NumBatch = llm.DefaultEmbeddingNumBatch
		// Whole-prompt runners require a batch that fits in one microbatch.
		// Respect an explicitly smaller ceiling even when the batch is automatic.
		if opts.NumUbatch > 0 {
			opts.NumBatch = min(opts.NumBatch, opts.NumUbatch)
		}
	}

	if model != nil && model.DraftPath == "" && !draftNumPredictSet && (opts.SpeculativeType == "" || opts.SpeculativeType == "none") {
		opts.DraftNumPredict = 0
	}

	return opts, nil
}

func shouldApplyEmbeddingBatchDefault(m *Model, requestOpts map[string]any) bool {
	return embeddingBatchDefaultFor(m, requestOpts, nil)
}

func embeddingBatchDefaultFor(m *Model, requestOpts map[string]any, available []model.Capability) bool {
	if m == nil || hasOption(m.Options, "num_batch") || hasOption(requestOpts, "num_batch") {
		return false
	}
	if slices.Contains(m.Config.Capabilities, string(model.CapabilityEmbedding)) {
		return true
	}
	if m.ModelPath == "" {
		return false
	}
	if available == nil {
		available = m.Capabilities()
	}
	return slices.Contains(available, model.CapabilityEmbedding)
}

func hasOption(opts map[string]any, name string) bool {
	// Match FromMap for numeric options. JSON null inherits the default or
	// model value, whereas an explicit zero is still a user choice.
	return opts[name] != nil
}

// deprecatedOptions may still be set per request, and reach the runner, but
// cannot be saved as model parameters.
var deprecatedOptions = []string{"typical_p"}

func warnDeprecatedOptions(opts map[string]any) {
	for _, name := range deprecatedOptions {
		if opts[name] != nil {
			slog.Warn("deprecated option provided", "option", name)
		}
	}
}

func usesAutomaticNumCtx(model *Model, requestOpts map[string]any) bool {
	return !hasOption(requestOpts, "num_ctx") &&
		(model == nil || !hasOption(model.Options, "num_ctx")) &&
		envconfig.ContextLength() == 0
}

func usesAutomaticNumBatch(model *Model, requestOpts map[string]any) bool {
	return !hasOption(requestOpts, "num_batch") && (model == nil || !hasOption(model.Options, "num_batch"))
}

func normalizeRunner(runner string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(runner)) {
	case "":
		return "", nil
	case manifest.RunnerMLX, "mlxrunner":
		return manifest.RunnerMLX, nil
	case manifest.RunnerGGML:
		return manifest.RunnerGGML, nil
	case manifest.RunnerLlamaCPP, "llama.cpp", "llama-cpp", "llama_cpp":
		return manifest.RunnerLlamaCPP, nil
	default:
		return "", fmt.Errorf("unknown runner %q", runner)
	}
}

// scheduleRunner schedules a runner after validating inputs such as capabilities and model options.
// It returns the allocated runner, model instance, and consolidated options if successful and error otherwise.
func (s *Server) scheduleRunner(ctx context.Context, name, selectedRunner string, caps []model.Capability, requestOpts map[string]any, keepAlive *api.Duration, shift *bool) (llm.LlamaServer, *Model, *api.Options, error) {
	if name == "" {
		return nil, nil, nil, fmt.Errorf("model %w", errRequired)
	}

	model, err := s.getExistingModelForRunner(name, selectedRunner)
	if err != nil {
		return nil, nil, nil, err
	}
	return s.scheduleRunnerForModel(ctx, model, caps, requestOpts, keepAlive, shift)
}

// scheduleRunnerForModel retains the request's resolved model, including its selected
// manifest-list child, without repeating model lookup and metadata loading.
func (s *Server) scheduleRunnerForModel(ctx context.Context, m *Model, caps []model.Capability, requestOpts map[string]any, keepAlive *api.Duration, shift *bool) (llm.LlamaServer, *Model, *api.Options, error) {
	return s.scheduleWithCapabilities(ctx, m, nil, caps, requestOpts, keepAlive, shift)
}

// Chat and generation inspect the selected template before scheduling. Use
// that same result within this request, never across runner or tag changes.
func (s *Server) scheduleWithCapabilities(ctx context.Context, m *Model, available, caps []model.Capability, requestOpts map[string]any, keepAlive *api.Duration, shift *bool) (llm.LlamaServer, *Model, *api.Options, error) {
	// TODO: enable compatibility migration
	// selectedName := model.ParseName(m.Name)
	// if !manifest.IsDigestReferenceName(selectedName) {
	// 	runner := m.Runner
	// 	if runner == "" && m.isGGUF() {
	// 		runner = manifest.RunnerGGML
	// 	}
	// 	if runner == manifest.RunnerGGML {
	// 		compatmigrate.StartLocalCompatibilityMigration(selectedName)
	// 	}
	// }

	if m.hasFamily("mllama") && len(m.ProjectorPaths) > 0 {
		return nil, nil, nil, fmt.Errorf("'llama3.2-vision' is no longer compatible with your version of Ollama and has been replaced by a newer version. To re-download, run 'ollama pull llama3.2-vision'")
	}

	if available == nil {
		available = m.Capabilities()
	}
	if len(caps) != 0 {
		if err := m.checkCapabilities(available, caps); err != nil {
			return nil, nil, nil, fmt.Errorf("%s %w", m.Name, err)
		}
	}

	numCtxAuto := usesAutomaticNumCtx(m, requestOpts)
	embeddingBatchDefault := embeddingBatchDefaultFor(m, requestOpts, available)
	numBatchAuto := usesAutomaticNumBatch(m, requestOpts) && !embeddingBatchDefault
	opts, err := s.modelOptionsWithEmbeddingBatchDefault(m, requestOpts, embeddingBatchDefault)
	if err != nil {
		return nil, nil, nil, err
	}
	m, err = resolveProfileDrafter(m, opts)
	if err != nil {
		return nil, nil, nil, err
	}

	return s.acquireInferenceRunner(ctx, m, available, opts, keepAlive, numCtxAuto, numBatchAuto, shift)
}

func (s *Server) acquireInferenceRunner(ctx context.Context, m *Model, available []model.Capability, opts api.Options, keepAlive *api.Duration, numCtxAuto, numBatchAuto bool, shift *bool) (llm.LlamaServer, *Model, *api.Options, error) {
	runnerCh, errCh := s.sched.getRunnerForModel(ctx, m, available, opts, keepAlive, numCtxAuto, numBatchAuto, shift, false)
	var runner *runnerRef
	select {
	case runner = <-runnerCh:
	case err := <-errCh:
		return nil, nil, nil, err
	case <-ctx.Done():
		// Cancelled queued requests can be discarded without a runner or error.
		return nil, nil, nil, ctx.Err()
	case <-s.sched.stopping:
		return nil, nil, nil, context.Canceled
	}

	return runner.llama, m, &opts, nil
}

func signinURL() (string, error) {
	pubKey, err := auth.GetPublicKey()
	if err != nil {
		return "", err
	}

	encKey := base64.RawURLEncoding.EncodeToString([]byte(pubKey))
	h, _ := os.Hostname()
	return fmt.Sprintf(signinURLStr, url.PathEscape(h), encKey), nil
}

func (s *Server) GenerateHandler(c *gin.Context) {
	checkpointStart := time.Now()
	var req api.GenerateRequest
	body := struct {
		*api.GenerateRequest
		Think json.RawMessage `json:"think"`
	}{GenerateRequest: &req}
	if !bindInferenceJSON(c, &body) || !validInferenceImages(c, req.Images) {
		return
	}
	if err := middleware.RestoreCompletionPayload(c, &req); err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	if len(body.Think) > 0 {
		if err := json.Unmarshal(body.Think, &req.Think); err != nil {
			err = s.thinkingInputError(c.Request.Context(), req.Model, err)
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}

	if req.TopLogprobs < 0 || req.TopLogprobs > 20 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "top_logprobs must be between 0 and 20"})
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusNotFound, fmt.Sprintf("model '%s' not found", req.Model))
		return
	}

	if modelRef.Source == modelSourceCloud {
		if !checkInferenceModelIdentity(c, nil) {
			return
		}
		// TODO(drifkin): evaluate an `/api/*` passthrough for cloud where the
		// original body (modulo model name normalization) is sent to cloud.
		req.Model = modelRef.Base
		req.Runner = ""
		proxyCloudJSONRequest(c, req, cloudErrRemoteInferenceUnavailable)
		return
	}

	if runner, err := normalizeRunner(req.Runner); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Runner = runner
	}

	m, err := s.getExistingModelForRunner(modelRef.Name.String(), req.Runner)
	if err != nil {
		switch {
		case errors.Is(err, fs.ErrNotExist):
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		case errors.Is(err, manifest.ErrNoCompatibleManifest):
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		case err.Error() == errtypes.InvalidModelNameErrMsg:
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	if !checkInferenceModelIdentity(c, m) {
		return
	}

	if modelRef.Source == modelSourceLocal && m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		return
	}

	if m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		if disabled, _ := internalcloud.Status(); disabled {
			c.JSON(http.StatusForbidden, gin.H{"error": internalcloud.DisabledError(cloudErrRemoteInferenceUnavailable)})
			return
		}

		origModel := req.Model

		remoteURL, err := url.Parse(m.Config.RemoteHost)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		if !slices.Contains(envconfig.Remotes(), remoteURL.Hostname()) {
			slog.Info("remote model", "remotes", envconfig.Remotes(), "remoteURL", m.Config.RemoteHost, "hostname", remoteURL.Hostname())
			c.JSON(http.StatusBadRequest, gin.H{"error": "this server cannot run this remote model"})
			return
		}

		req.Model = m.Config.RemoteModel
		req.Runner = ""

		if req.Template == "" && m.Template.String() != "" {
			req.Template = m.Template.String()
		}

		if req.Options == nil {
			req.Options = map[string]any{}
		}

		for k, v := range m.Options {
			if _, ok := req.Options[k]; !ok {
				req.Options[k] = v
			}
		}

		// update the system prompt from the model if one isn't already specified
		if req.System == "" && m.System != "" {
			req.System = m.System
		}

		if len(m.Messages) > 0 {
			slog.Warn("embedded messages in the model not supported with '/api/generate'; try '/api/chat' instead")
		}

		contentType := "application/x-ndjson"
		if req.Stream != nil && !*req.Stream {
			contentType = "application/json; charset=utf-8"
		}
		c.Header("Content-Type", contentType)

		fn := func(resp api.GenerateResponse) error {
			resp.Model = origModel
			resp.RemoteModel = m.Config.RemoteModel
			resp.RemoteHost = m.Config.RemoteHost

			data, err := json.Marshal(resp)
			if err != nil {
				return err
			}

			if _, err = c.Writer.Write(append(data, '\n')); err != nil {
				return err
			}
			c.Writer.Flush()
			return nil
		}

		client := api.NewClient(remoteURL, http.DefaultClient)
		err = client.Generate(c.Request.Context(), &req, fn)
		if err != nil {
			var authError api.AuthorizationError
			if errors.As(err, &authError) {
				sURL, sErr := signinURL()
				if sErr != nil {
					slog.Error(sErr.Error())
					c.JSON(http.StatusInternalServerError, gin.H{"error": "error getting authorization details"})
					return
				}

				c.JSON(authError.StatusCode, gin.H{"error": "unauthorized", "signin_url": sURL})
				return
			}
			var apiError api.StatusError
			if errors.As(err, &apiError) {
				c.JSON(apiError.StatusCode, apiError)
				return
			}
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		return
	}

	// An image alone is still an inference request. A zero keep_alive
	// then means release the runner after answering, not before.
	loadOnly := req.Prompt == "" && len(req.Images) == 0 && req.Suffix == ""
	if loadOnly && req.KeepAlive != nil && req.KeepAlive.Duration == 0 {
		s.sched.expireRunner(m)

		c.JSON(http.StatusOK, api.GenerateResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Response:   "",
			Done:       true,
			DoneReason: "unload",
		})
		return
	}

	modelCaps := m.Capabilities()
	if slices.Contains(modelCaps, model.CapabilityImage) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "image generation models are not currently supported"})
		return
	}

	if req.Raw && (req.Template != "" || req.System != "" || len(req.Context) > 0) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "raw mode does not support template, system, or context"})
		return
	}

	thinking := m.genericThinking(modelCaps)
	if thinking == nil {
		if err := api.ValidateLegacyThinking(req.Think); err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}

	caps := []model.Capability{model.CapabilityCompletion}
	if req.Suffix != "" {
		caps = append(caps, model.CapabilityInsert)
	}

	requestedThink := req.Think
	think := renderers.ResolveThinking(requestedThink, thinking)
	req.Think = think
	if slices.Contains(modelCaps, model.CapabilityThinking) {
		caps = append(caps, model.CapabilityThinking)
		if req.Think == nil && thinking == nil {
			req.Think = &api.ThinkValue{Value: true}
		}
	} else {
		if req.Think != nil && req.Think.Bool() {
			c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support thinking", req.Model)})
			return
		}
	}

	parserName := parserNameForModel(m)
	var builtinParser parsers.Parser
	if shouldUseHarmony(m) {
		// harmony's Reasoning field only understands low/medium/high; map "max" to "high"
		if req.Think != nil {
			if s, ok := req.Think.Value.(string); ok && s == "max" {
				req.Think.Value = "high"
			}
		}
	}

	if !req.Raw && parserName != "" {
		builtinParser = parsers.ParserForName(parserName)
		if builtinParser != nil {
			// no tools or last message for generate endpoint
			builtinParser.Init(nil, nil, req.Think)
		}
	}

	if m.hasFamily("mllama") && len(req.Images) > 1 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "this model only supports one image while more than one image requested"})
		return
	}

	leaseCtx, releaseLease := context.WithCancel(c.Request.Context())
	defer releaseLease()
	r, m, opts, err := s.scheduleWithCapabilities(leaseCtx, m, modelCaps, caps, req.Options, req.KeepAlive, req.Shift)
	if errors.Is(err, errCapabilityCompletion) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support generate", req.Model)})
		return
	} else if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}

	recovery := s.hostKVRecovery(m, opts, req.KeepAlive, req.Shift, releaseLease, req.Options)
	checkpointLoaded := time.Now()

	// load the model
	if loadOnly {
		c.JSON(http.StatusOK, api.GenerateResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Done:       true,
			DoneReason: "load",
		})
		return
	}

	media := make([]llm.MediaData, len(req.Images))
	for i := range req.Images {
		media[i] = llm.NewMediaData(i, req.Images[i])
	}

	prompt := req.Prompt
	var leadingBOS string
	var sizing completionSizing
	shift := resolveContextShift(req.Shift, m)
	if !req.Raw {
		tmpl := m.Template
		if req.Template != "" {
			tmpl, err = template.Parse(req.Template)
			if err != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
				return
			}
		}

		var values template.Values
		if req.Suffix != "" {
			values.Prompt = prompt
			values.Suffix = req.Suffix
		} else {
			var msgs []api.Message
			if req.System != "" {
				msgs = append(msgs, api.Message{Role: "system", Content: req.System})
			} else if m.System != "" {
				msgs = append(msgs, api.Message{Role: "system", Content: m.System})
			}

			if req.Context == nil {
				msgs = append(msgs, m.Messages...)
			}

			userMsg := api.Message{Role: "user", Content: req.Prompt}
			for _, m := range media {
				userMsg.Images = append(userMsg.Images, m.Data)
			}
			values.Messages = append(msgs, userMsg)
		}

		values.Think = req.Think != nil && req.Think.Bool()
		values.ThinkLevel = ""
		if req.Think != nil {
			values.ThinkLevel = req.Think.String()
		}
		values.IsThinkSet = req.Think != nil

		var b bytes.Buffer
		if req.Context != nil {
			slog.Warn("the context field is deprecated and will be removed in a future version of Ollama")
			s, err := r.Detokenize(c.Request.Context(), req.Context)
			if err != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
				return
			}
			b.WriteString(s)
		}

		// check that we're in the `api/chat`-like flow, and if so, generate the
		// prompt the same way
		// TEMP(drifkin): we should really just detect the chat-like flow and call
		// the real chat handler, but doing this as a stopgap to get renderer
		// support for generate
		if values.Messages != nil && values.Suffix == "" && req.Template == "" {
			genTruncate := (req.Truncate == nil || *req.Truncate) && !m.IsMLX()
			if m.HasChatTemplate && chatModeForModel(m) == chatExecutionModeNative {
				var render nativePromptRender
				nativeReq, _, err := prepareNativeChatRequest(c.Request.Context(), m, r, opts, llm.ChatRequest{
					Messages:    values.Messages,
					Format:      req.Format,
					Options:     opts,
					Think:       req.Think,
					Shift:       shift,
					Logprobs:    req.Logprobs,
					TopLogprobs: req.TopLogprobs,
				}, genTruncate, &render)
				if err != nil {
					slog.Error("chat template prompt error", "error", err)
					var serr api.StatusError
					if errors.As(err, &serr) {
						c.JSON(serr.StatusCode, gin.H{"error": serr.ErrorMessage})
					} else {
						c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
					}
					return
				}
				media = nil
				if countChatImages(nativeReq.Messages) != 0 {
					nativeReq.Messages, media, err = imageTaggedMessages(m, nativeReq.Messages, true)
					if err != nil {
						c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
						return
					}
				}
				prompt, err = render.resolve(c.Request.Context(), r, nativeReq)
				if err != nil {
					var serr api.StatusError
					if errors.As(err, &serr) {
						c.JSON(serr.StatusCode, gin.H{"error": serr.ErrorMessage})
					} else {
						c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
					}
					return
				}
				// TEMP(drifkin): req.Context will be removed very soon, but we're temporarily supporting it in this flow here
				if req.Context != nil {
					b.WriteString(prompt)
					prompt = b.String()
				}
			} else {
				leadingBOS = leadingBOSForModel(m)
				counter := sizing.counter(r, leadingBOS, values.Messages, shift, genTruncate && !req.DebugRenderOnly && req.Context == nil)
				prompt, media, err = chatPrompt(c.Request.Context(), m, counter, optionsForPrompt(opts, r), values.Messages, []api.Tool{}, req.Think, genTruncate)
				if err != nil {
					c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
					return
				}
				// TEMP(drifkin): req.Context will be removed very soon, but we're temporarily supporting it in this flow here
				if req.Context != nil {
					b.WriteString(prompt)
					prompt = b.String()
				}
			}
		} else {
			// Direct template execution flow.
			if err := tmpl.Execute(&b, values); err != nil {
				c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
				return
			}

			prompt = b.String()
		}
	}

	// If debug mode is enabled, return the rendered template instead of calling the model
	if req.DebugRenderOnly {
		c.JSON(http.StatusOK, api.GenerateResponse{
			Model:     req.Model,
			CreatedAt: time.Now().UTC(),
			DebugInfo: &api.DebugInfo{
				RenderedTemplate: prompt,
				ImageCount:       len(media),
			},
		})
		return
	}

	var thinkTagParser *thinkingparser.Parser
	if builtinParser == nil {
		openingTag, closingTag := thinkingparser.InferTags(m.Template.Template)
		if req.Think != nil && req.Think.Bool() && openingTag != "" && closingTag != "" {
			thinkTagParser = &thinkingparser.Parser{
				OpeningTag: openingTag,
				ClosingTag: closingTag,
			}
			if strings.HasSuffix(strings.TrimSpace(prompt), openingTag) {
				thinkTagParser.AddContent(openingTag)
			}
		}
	}

	streamCtx, stopStream := context.WithCancel(c.Request.Context())
	defer stopStream()
	ch := make(chan any)
	// Only the native generate API exposes continuation token IDs. The
	// completions adapter never returns them, even for non-streaming requests.
	_, openAICompletion := c.Writer.(*middleware.CompleteWriter)
	returnContext := !req.Raw && !openAICompletion
	go func() {
		var sb strings.Builder
		defer close(ch)

		ctx, cancel := context.WithCancel(streamCtx)
		defer cancel()
		var parserErr error

		// A raw prompt gives no way to tell where the response starts, so the
		// format applies from its first token.
		var thinkingClose []string
		var parsedCalls []api.ToolCall
		var final api.GenerateResponse
		var frames streamFrames[api.GenerateResponse]
		parts := collectResponse(req.Stream)
		// Without a parser, the joined response is also the original text
		// needed for continuation IDs. Keep a separate copy only when the
		// API is streaming or the parser may have removed tags or calls.
		keepOriginal := returnContext && (parts == nil || builtinParser != nil || thinkTagParser != nil)
		if !req.Raw {
			thinkingClose = thinkingCloseForCompletion(builtinParser, thinkTagParser)
		}

		err := recovery.completion(ctx, &r, llm.CompletionRequest{
			Prompt:          prompt,
			PreparedPrompt:  sizing.prepared,
			Media:           media,
			Format:          req.Format,
			Options:         opts,
			Shift:           shift,
			Truncate:        req.Truncate == nil || *req.Truncate,
			Logprobs:        req.Logprobs,
			TopLogprobs:     req.TopLogprobs,
			PreservedTokens: preservedTokensForCompletion(builtinParser),
			LeadingBOS:      leadingBOS,
			ThinkingClose:   thinkingClose,
		}, func(cr llm.CompletionResponse) {
			if final.Done || parserErr != nil {
				return
			}
			res := api.GenerateResponse{
				PromptProgress: cr.PromptProgress,
				Model:          req.Model,
				CreatedAt:      time.Now().UTC(),
				Response:       cr.Content,
				Done:           cr.Done,
				Metrics: api.Metrics{
					PromptEvalCount:           cr.PromptEvalCount,
					PromptEvalCachedCount:     cr.PromptEvalCachedCount,
					PromptCacheReuse:          cr.PromptCacheReuse,
					PromptEvalDuration:        cr.PromptEvalDuration,
					EvalCount:                 cr.EvalCount,
					EvalDuration:              cr.EvalDuration,
					GPUFirst:                  cr.GPUFirst,
					SpeculativeDraftTokens:    cr.SpeculativeDraftTokens,
					SpeculativeAcceptedTokens: cr.SpeculativeAcceptedTokens,
				},
				Logprobs: toAPILogprobs(cr.Logprobs),
			}

			if cr.PromptProgress != nil && cr.Content == "" && !cr.Done {
				if parts == nil {
					frames.send(ctx, ch, &res)
				} else if len(res.Logprobs) != 0 {
					parts.append("", "", res.Logprobs)
				}
				return
			}
			if builtinParser != nil {
				content, thinking, toolCalls, cut, err := parsers.AddWithLimit(builtinParser, cr.Content, cr.Done, cr.DoneReason == llm.DoneReasonLength)
				if err != nil {
					parserErr = err
					cancel()
					return
				}
				res.Response = content
				res.Thinking = thinking
				// Generate returns calls on its terminal frame. A parser can
				// finish several calls before the runner sends that frame.
				parsedCalls = append(parsedCalls, toolCalls...)
				if cut {
					res.ToolCallsTruncated = true
				} else if cr.Done {
					res.ToolCalls = parsedCalls
				}
			} else if thinkTagParser != nil {
				thinking, content := thinkTagParser.AddChunk(cr.Content, cr.Done)
				res.Thinking = thinking
				res.Response = content
			}

			if keepOriginal {
				sb.WriteString(cr.Content)
			}

			if cr.Done {
				res.DoneReason = cr.DoneReason.String()
				res.TotalDuration = time.Since(checkpointStart)
				res.LoadDuration = checkpointLoaded.Sub(checkpointStart)
				final = res
				return
			}
			if parts != nil {
				if ctx.Err() == nil {
					parts.append(res.Response, res.Thinking, res.Logprobs)
				}
				return
			}
			if builtinParser != nil {
				// Emit chunks that carry logprobs even if the parser is still buffering
				// visible content, otherwise generate logprobs disappear for models with
				// builtin thinking/tool parsers.
				if res.Response != "" || res.Thinking != "" || len(res.Logprobs) > 0 {
					frames.send(streamCtx, ch, &res)
				}

				return
			}

			frames.send(streamCtx, ch, &res)
		})
		if parserErr != nil {
			sendResponse(streamCtx, ch, gin.H{"error": parserErr.Error()})
			return
		}
		if final.Done && err == nil && final.DoneReason != "" {
			if parts != nil {
				parts.finish(&final.Response, &final.Thinking, &final.Logprobs)
			}
			// Completion still owns the inference slot during its callback
			// and may fail while reading the tail. Only tokenize a confirmed
			// turn, on the runner selected by any prefill recovery.
			if returnContext && streamCtx.Err() == nil {
				suffix := final.Response
				if keepOriginal {
					suffix = sb.String()
				}
				final.Context, err = r.Tokenize(streamCtx, prompt+suffix)
			}
			if err == nil {
				final.ToolCalls = ensureToolCallIDs(final.ToolCalls, nil)
				sendResponse(streamCtx, ch, final)
				return
			}
		}
		if parts == nil && (final.Response != "" || final.Thinking != "") {
			sendResponse(streamCtx, ch, api.GenerateResponse{Model: final.Model, CreatedAt: final.CreatedAt, Response: final.Response, Thinking: final.Thinking})
		}
		if err != nil {
			s.sched.expireRunnersForRuntimeOOM(m, err)
			sendResponse(streamCtx, ch, inferenceErrorPayload(err))
		}
	}()

	if req.Stream != nil && !*req.Stream {
		var r api.GenerateResponse
		for {
			var rr any
			var ok bool
			select {
			case <-c.Request.Context().Done():
				return
			case rr, ok = <-ch:
			}
			if !ok {
				break
			}
			switch t := rr.(type) {
			case api.GenerateResponse:
				r = t
			case gin.H:
				msg, ok := t["error"].(string)
				if !ok {
					msg = "unexpected error format in response"
				}

				status, ok := t["status"].(int)
				if !ok {
					status = http.StatusInternalServerError
				}

				c.JSON(status, inferenceErrorBody(t, msg))
				return
			default:
				c.JSON(http.StatusInternalServerError, gin.H{"error": "unexpected response"})
				return
			}
		}

		if !r.Done {
			c.JSON(http.StatusBadGateway, gin.H{"error": incompleteResponseMessage})
			return
		}
		writeModelResponse(c, r)
		return
	}

	streamResponse(c, ch)
}

func (s *Server) systemOneLlamaServer(c *gin.Context, m *Model, req decision.Request, body []byte) {
	decisionType := m.metadata.String("decision.type")
	// Old Clef GGUFs have a decision type but use qwen35; llama.cpp now
	// requires the clef architecture and its converted decision head.
	oldClef := decisionType == "clef" && m.metadata.String("general.architecture") == "qwen35"
	if decisionType == "" || oldClef {
		if oldClef || slices.Contains(m.Config.Capabilities, string(model.CapabilityDecision)) {
			c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("'%s' was downloaded in a format that is no longer supported. To re-download, run 'ollama pull %s'", m.ShortName, m.ShortName)})
			return
		}
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("model %q is not a llama.cpp decision model", req.Model)})
		return
	}
	if err := decision.ValidateLimits(req, decisionType); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	var raw struct {
		State     json.RawMessage `json:"state"`
		Questions json.RawMessage `json:"questions"`
	}
	if err := json.Unmarshal(body, &raw); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	caps := []model.Capability{model.CapabilityDecision}
	if len(req.Images) > 0 {
		caps = append(caps, model.CapabilityVision)
	}
	r, _, _, err := s.scheduleRunnerForModel(c.Request.Context(), m, caps, nil, req.KeepAlive, nil)
	if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}
	runner, ok := r.(interface {
		SystemOne(ctx context.Context, state, questions json.RawMessage, images []api.ImageData) (answers, usage json.RawMessage, err error)
	})
	if !ok {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("model %q does not support System One scoring", req.Model)})
		return
	}
	answers, usage, err := runner.SystemOne(c.Request.Context(), raw.State, raw.Questions, req.Images)
	if err != nil {
		s.sched.expireRunnersForRuntimeOOM(m, err)
		status := http.StatusInternalServerError
		var statusErr api.StatusError
		if errors.As(err, &statusErr) {
			status = statusErr.StatusCode
		}
		c.JSON(status, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, struct {
		Model   string          `json:"model"`
		Answers json.RawMessage `json:"answers"`
		Usage   json.RawMessage `json:"usage"`
	}{req.Model, answers, usage})
}

// SystemOneHandler answers typed questions with probabilities.
func (s *Server) SystemOneHandler(c *gin.Context) {
	// TODO(parthsareen): Check token limits before copying state and schema into
	// each question's prompt. Non-Kev models retain the 64 KiB byte cap until then.
	body, err := consumeDecisionBody(c, 32<<20)
	var req decision.Request
	if err == nil {
		err = json.Unmarshal(body, &req)
	}
	if err != nil {
		var sizeErr *http.MaxBytesError
		if errors.As(err, &sizeErr) {
			c.JSON(http.StatusRequestEntityTooLarge, gin.H{"error": "request body must not exceed 32 MiB"})
			return
		}
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if !validInferenceImages(c, req.Images) {
		return
	}
	textOnly := req
	textOnly.Images = nil
	var text bytes.Buffer
	enc := json.NewEncoder(&text)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(textOnly); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	textSize := len(bytes.TrimSpace(text.Bytes()))
	rejectText := func(limit int) {
		c.JSON(http.StatusRequestEntityTooLarge, gin.H{"error": fmt.Sprintf("text and schema must not exceed %d KiB", limit>>10)})
	}
	ref, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		if errors.Is(err, errModelRequired) {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		writeModelRefParseError(c, err, http.StatusNotFound, fmt.Sprintf("model '%s' not found", req.Model))
		return
	}
	if ref.Source == modelSourceCloud {
		c.JSON(http.StatusBadRequest, gin.H{"error": "System One requires a local decision model"})
		return
	}
	if runner, err := normalizeRunner(req.Runner); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Runner = runner
	}
	m, err := s.getExistingModelForRunner(ref.Name.String(), req.Runner)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
			return
		}
		handleScheduleError(c, req.Model, err)
		return
	}
	if !checkInferenceModelIdentity(c, m) {
		return
	}
	textLimit := 64 << 10
	if m.Config.Renderer == "kev" {
		// Kev shares the state across question rows and admits up to 65,536
		// state tokens, which can exceed the generic decision prompt cap.
		textLimit = 1 << 20
	}
	if textSize > textLimit {
		rejectText(textLimit)
		return
	}
	if m.isGGUF() {
		s.systemOneLlamaServer(c, m, req, body)
		return
	}
	var encoding string
	switch m.Config.Renderer {
	case "tev1", "clef", "strands", "kev", "pplx", "d3":
		encoding = m.Config.Renderer
	}
	compiled, err := decision.Compile(req, encoding)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if encoding == "pplx" {
		if m.System == "" {
			c.JSON(http.StatusBadRequest, gin.H{"error": "Perplexity decision models require their publisher system prompt in the Modelfile"})
			return
		}
		compiled.Request.System = m.System
	}
	caps := []model.Capability{model.CapabilityDecision}
	if len(req.Images) > 0 {
		caps = append(caps, model.CapabilityVision)
	}
	r, _, _, err := s.scheduleRunnerForModel(c.Request.Context(), m, caps, nil, req.KeepAlive, nil)
	if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}
	scorer, ok := r.(llm.Scorer)
	if !ok {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("model %q does not support System One scoring; use a local decision model with a scoring-capable runner", req.Model)})
		return
	}
	if err := compiled.Render(func(messages []api.Message) (string, error) {
		if m.System != "" {
			messages = append([]api.Message{{Role: "system", Content: m.System}}, messages...)
		}
		return renderPrompt(m, messages, nil, &api.ThinkValue{Value: false})
	}); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	compiled.Request.MaxTokens = r.ContextLength()
	result, err := scorer.Score(c.Request.Context(), compiled.Request)
	if err != nil {
		s.sched.expireRunnersForRuntimeOOM(m, err)
		status := http.StatusInternalServerError
		var statusErr api.StatusError
		if errors.As(err, &statusErr) {
			status = statusErr.StatusCode
		}
		c.JSON(status, gin.H{"error": err.Error()})
		return
	}
	response, err := compiled.Answer(req.Model, result)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, response)
}

func (s *Server) handleEmbeddingOOM(c *gin.Context, m *Model, err error) bool {
	if !llm.IsOutOfMemory(err) {
		return false
	}
	s.sched.expireRunnersForRuntimeOOM(m, err)
	c.AbortWithStatusJSON(http.StatusInsufficientStorage, inferenceErrorPayload(err))
	return true
}

func (s *Server) EmbedHandler(c *gin.Context) {
	checkpointStart := time.Now()
	var req api.EmbedRequest
	if !bindInferenceJSON(c, &req) {
		return
	}
	if err := middleware.RestoreEmbeddingPayload(c, &req); err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	if req.Dimensions < 0 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "dimensions cannot be negative"})
		return
	}
	limits := s.requestAdmission().limits
	items, err := validateEmbeddingInput(req.Input, limits)
	if err != nil {
		inferenceError(c, 413, "embedding_input_limit", err.Error())
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusNotFound, fmt.Sprintf("model '%s' not found", req.Model))
		return
	}

	if modelRef.Source == modelSourceCloud {
		if !checkInferenceModelIdentity(c, nil) {
			return
		}
		req.Model = modelRef.Base
		req.Runner = ""
		proxyCloudJSONRequest(c, req, cloudErrRemoteInferenceUnavailable)
		return
	}

	if runner, err := normalizeRunner(req.Runner); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Runner = runner
	}

	input := make([]embeddingInput, 0, items)

	switch i := req.Input.(type) {
	case string:
		if i != "" {
			input = append(input, embeddingInput{text: i})
		}
	case map[string]any:
		item, err := parseEmbeddingItem(i)
		if err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		input = append(input, item)
	case []any:
		for _, v := range i {
			switch v := v.(type) {
			case string:
				input = append(input, embeddingInput{text: v})
			case map[string]any:
				item, err := parseEmbeddingItem(v)
				if err != nil {
					c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
					return
				}
				input = append(input, item)
			default:
				c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "invalid input type"})
				return
			}
		}
	default:
		if req.Input != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "invalid input type"})
			return
		}
	}

	m, err := s.getExistingModelForRunner(modelRef.Name.String(), req.Runner)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
			return
		}
		handleScheduleError(c, req.Model, err)
		return
	}

	if !checkInferenceModelIdentity(c, m) {
		return
	}
	outputBytes, err := embeddingOutputBytes(items, m, limits)
	if err != nil {
		inferenceError(c, 413, "embedding_output_limit", err.Error())
		return
	}
	if err := shrinkEmbeddingReservation(c, outputBytes); err != nil {
		inferenceError(c, 413, "request_memory_limit", err.Error())
		return
	}
	r, m, opts, err := s.scheduleRunnerForModel(c.Request.Context(), m, []model.Capability{}, req.Options, req.KeepAlive, nil)
	if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}

	checkpointLoaded := time.Now()

	// Bind the receipt to the manifest used for this request. A download can
	// replace the named tag while the runner is still processing the batch.
	modelDigest := strings.TrimPrefix(m.selectedDigest(), "sha256:")
	if len(input) == 0 {
		writeModelResponse(c, api.EmbedResponse{Model: req.Model, ModelDigest: modelDigest, Embeddings: [][]float32{}})
		return
	}

	ctx, cancelEmbeddings := context.WithCancel(c.Request.Context())
	defer cancelEmbeddings()
	// Only the sequential batch preparation uses this window. Individual
	// requests keep their own tokens until the current embedding finishes.
	tokenCache := make(map[string][]int)
	rememberTokens := func(text string, tokens []int) { tokenCache[text] = tokens }
	cachedTokenize := func(text string) ([]int, error) {
		if value, exists := tokenCache[text]; exists {
			return value, nil
		}
		tokens, err := r.Tokenize(ctx, text)
		if err == nil {
			rememberTokens(text, tokens)
		}
		return tokens, err
	}

	contextLimit := int(m.metadata.Int("context_length"))
	if contextLimit == 0 && m.Config.ModelFormat == "safetensors" {
		contextLimit = m.Config.ContextLen
	}
	// A runner can have a smaller active window after automatic fitting.
	// Use the same bound for single inputs, packed rows and 413 retries.
	if window := optionsForPrompt(opts, r).NumCtx; window > 0 && (contextLimit == 0 || window < contextLimit) {
		contextLimit = window
	}
	// Keep the conservative defaults for GGUFs predating the tokenizer flags.
	policy := embeddingTruncation{
		contextLimit: contextLimit,
		addBOS:       m.metadata.Bool("tokenizer.ggml.add_bos_token", true),
		addEOS:       m.metadata.Bool("tokenizer.ggml.add_eos_token", true),
		bos:          embeddingSpecialToken(m.metadata, "tokenizer.ggml.bos_token_id"),
		eos:          embeddingSpecialToken(m.metadata, "tokenizer.ggml.eos_token_id"),
		truncate:     req.Truncate == nil || *req.Truncate,
	}
	prepareText := func(ctx context.Context, text string, tokens []int, limit int, prefixes *embeddingPrefixWindow) (string, bool, error) {
		if err := ctx.Err(); err != nil {
			return "", false, err
		}
		ctxLen := policy.capacity(tokens, limit)
		if ctxLen <= 0 {
			return "", false, fmt.Errorf("input after truncation exceeds maximum context length")
		}
		if len(tokens) <= ctxLen {
			return text, false, nil
		}
		if !policy.truncate {
			return "", false, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: "the input length exceeds the context length"}
		}

		truncated, err := prefixes.detokenize(ctx, r, tokens[:ctxLen])
		if err != nil {
			return "", false, err
		}
		// A batch may immediately tokenize this prefix again to compute its
		// packing cost. Drop late results before starting that extra work.
		return truncated, true, ctx.Err()
	}

	embedWithRetry := func(ctx context.Context, item embeddingInput, prepared bool, tokens []int) ([]float32, int, error) {
		text := item.text
		var retryTokens []int
		reuseTokens := false
		if !prepared {
			var err error
			if tokens == nil {
				tokens, err = r.Tokenize(ctx, text)
				if err != nil {
					return nil, 0, err
				}
			}
			var changed bool
			text, changed, err = prepareText(ctx, text, tokens, 0, nil)
			if err != nil {
				return nil, 0, err
			}
			if policy.truncate && !changed {
				retryTokens, reuseTokens = tokens, true
			}
		}

		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		emb, tokCount, err := r.Embedding(ctx, text, item.media)
		if cause := ctx.Err(); cause != nil {
			return nil, 0, cause
		}
		if err == nil {
			return emb, tokCount, nil
		}

		// Only a runner 413 (input over context length) justifies a truncation
		// retry. Everything else — 400 media validation, marker mismatches,
		// malformed payloads — belongs to the caller unchanged.
		if !policy.truncate || !retryEmbeddingLimit(err) {
			return nil, 0, err
		}

		physicalLimit := opts.NumBatch
		if opts.NumUbatch > 0 && (physicalLimit == 0 || opts.NumUbatch < physicalLimit) {
			physicalLimit = opts.NumUbatch
		}
		// Only shorten on a length error. The loaded runner may have been
		// fitted below the requested batch, including for a single input.
		if batcher, ok := r.(llm.EmbeddingBatchRunner); ok {
			if _, limit := batcher.EmbeddingBatchLimits(); limit > 0 && (physicalLimit <= 0 || limit < physicalLimit) {
				physicalLimit = limit
			}
		}
		if !reuseTokens {
			var tokenErr error
			retryTokens, tokenErr = r.Tokenize(ctx, text)
			if tokenErr != nil {
				return nil, 0, tokenErr
			}
		}
		truncated, ok, terr := prepareText(ctx, text, retryTokens, physicalLimit, nil)
		if terr != nil {
			return nil, 0, terr
		}
		if !ok {
			// Nothing to truncate. For plain text that means the runner
			// rejected input the server-side limit accepted (e.g. a
			// physical-batch clamp), so keep the truncation-family error the
			// API contract encodes. For media items the overflow came from
			// media expansion past the text the truncator sees, so the
			// runner's 413 is the honest error.
			if len(item.media) == 0 {
				return nil, 0, fmt.Errorf("input exceeds maximum context length and cannot be truncated further")
			}
			return nil, 0, err
		}

		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		return r.Embedding(ctx, truncated, item.media)
	}

	var prefixes embeddingPrefixWindow
	releaseTokens := func() {
		clear(tokenCache)
		prefixes = embeddingPrefixWindow{}
	}
	prepareBatchText := func(text string) (string, bool, error) {
		tokens, err := cachedTokenize(text)
		if err != nil {
			return "", false, err
		}
		return prepareText(ctx, text, tokens, 0, &prefixes)
	}
	// Batched jobs already passed the same validation/truncation. Their token
	// arrays can be released before inference without tokenizing each one again.
	embedPrepared := func(item embeddingInput) ([]float32, int, error) {
		return embedWithRetry(ctx, item, true, nil)
	}
	var trainedDimensions []int
	if req.Dimensions > 0 {
		if ed, ok := r.(interface{ EmbeddingDimensions() []int }); ok {
			trainedDimensions = ed.EmbeddingDimensions()
		}
	}
	// Admission released surplus capacity using the model's native width.
	// Check it before trimming or copying repeated rows into the result.
	maxWidth := outputBytes / 4 / int64(len(input))
	finish := func(vector []float32) ([]float32, error) {
		if int64(len(vector)) > maxWidth {
			return nil, api.StatusError{StatusCode: http.StatusInternalServerError, ErrorMessage: fmt.Sprintf("runner returned %d embedding dimensions, exceeding the reserved width of %d", len(vector), maxWidth)}
		}
		return finalizeEmbedding(vector, req.Dimensions, trainedDimensions)
	}
	embeddings, totalTokens, usedBatch, err := prepareEmbeddingBatch(ctx, r, input, rememberTokens, releaseTokens, cachedTokenize, prepareBatchText, embedPrepared, finish)
	if err == nil && !usedBatch {
		// Compare native dimensions before trimming. Two malformed results
		// of different lengths can otherwise produce matching prefixes.
		var widthOnce sync.Once
		var nativeWidth int
		batcher, _ := r.(llm.EmbeddingBatchRunner)
		embeddings, totalTokens, err = embedIndividualInputs(ctx, input, batcher, policy, func(ctx context.Context, item embeddingInput, tokens []int) ([]float32, int, error) {
			vector, count, err := embedWithRetry(ctx, item, false, tokens)
			if err != nil {
				return nil, 0, err
			}
			if req.Dimensions > 0 && len(input) > 1 {
				widthOnce.Do(func() { nativeWidth = len(vector) })
				if len(vector) != nativeWidth {
					return nil, 0, errors.New("inconsistent embedding dimensions in response")
				}
			}
			vector, err = finish(vector)
			return vector, count, err
		})
	}
	if ctx.Err() != nil {
		c.AbortWithStatus(499)
		return
	}
	if err != nil {
		if s.handleEmbeddingOOM(c, m, err) {
			return
		}
		var serr api.StatusError
		if errors.As(err, &serr) {
			c.AbortWithStatusJSON(serr.StatusCode, gin.H{
				"error": strings.TrimSpace(serr.ErrorMessage),
			})
			return
		}

		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{
			"error": strings.TrimSpace(err.Error()),
		})
		return
	}

	resp := api.EmbedResponse{
		Model:           req.Model,
		ModelDigest:     modelDigest,
		Embeddings:      embeddings,
		TotalDuration:   time.Since(checkpointStart),
		LoadDuration:    checkpointLoaded.Sub(checkpointStart),
		PromptEvalCount: totalTokens,
	}
	writeEmbeddingResponse(c, resp)
}

// All vectors have passed finalizeEmbedding before sending the first byte.
func writeEmbeddingResponse(c *gin.Context, resp api.EmbedResponse) {
	if !middleware.WriteEmbeddingBatch(c, resp) {
		writeModelResponse(c, resp)
	}
}

func writeModelResponse[T any](c *gin.Context, resp T) {
	if writer, ok := c.Writer.(interface{ WriteModelResponse(T) error }); ok && c.Writer.Status() == http.StatusOK {
		if err := writer.WriteModelResponse(resp); err != nil {
			_ = c.Error(err)
			c.Abort()
		}
		return
	}
	c.JSON(http.StatusOK, resp)
}

func finalizeEmbedding(vector []float32, dimensions int, trained []int) ([]float32, error) {
	width := len(vector)
	if width == 0 {
		return nil, api.StatusError{StatusCode: http.StatusInternalServerError, ErrorMessage: "runner returned an empty embedding"}
	}
	prefix := width
	if dimensions > 0 && dimensions < width {
		prefix = dimensions
	}
	vector, err := ml.NormalizeEmbeddingPrefix(vector, prefix)
	if err != nil || dimensions <= 0 {
		return vector, err
	}
	if dimensions > width {
		return nil, fmt.Errorf("dimensions %d exceeds embedding length %d", dimensions, width)
	}
	if len(trained) > 0 && !slices.Contains(trained, dimensions) {
		return nil, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: fmt.Sprintf("dimensions %d not supported by this model; valid values are %v", dimensions, trained)}
	}
	if dimensions < width {
		// Give back a large suffix while the batch is being assembled and sent.
		// Keep modest reductions in place to avoid a near-full-sized allocation.
		if dimensions <= width/2 && width-dimensions >= 256 {
			vector = slices.Clone(vector)
		}
		return normalize(vector[:dimensions:dimensions])
	}
	return vector, nil
}

func normalize(vec []float32) ([]float32, error) {
	return ml.NormalizeEmbeddingPrefix(vec, len(vec))
}

func (s *Server) EmbeddingsHandler(c *gin.Context) {
	var req api.EmbeddingRequest
	if !bindInferenceJSON(c, &req) {
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, "model is required")
		return
	}

	if modelRef.Source == modelSourceCloud {
		if !checkInferenceModelIdentity(c, nil) {
			return
		}
		req.Model = modelRef.Base
		req.Runner = ""
		proxyCloudJSONRequest(c, req, cloudErrRemoteInferenceUnavailable)
		return
	}

	if runner, err := normalizeRunner(req.Runner); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Runner = runner
	}

	m, err := s.getExistingModelForRunner(modelRef.Name.String(), req.Runner)
	if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}
	if !checkInferenceModelIdentity(c, m) {
		return
	}
	r, m, _, err := s.scheduleRunnerForModel(c.Request.Context(), m, []model.Capability{}, req.Options, req.KeepAlive, nil)
	if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}

	// an empty request loads the model
	if req.Prompt == "" {
		c.JSON(http.StatusOK, api.EmbeddingResponse{Embedding: []float64{}})
		return
	}

	ctx := c.Request.Context()
	if ctx.Err() != nil {
		c.AbortWithStatus(499)
		return
	}
	embedding, _, err := r.Embedding(ctx, req.Prompt, nil)
	if ctx.Err() != nil {
		c.AbortWithStatus(499)
		return
	}
	if err != nil {
		if s.handleEmbeddingOOM(c, m, err) {
			return
		}
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": strings.TrimSpace(err.Error())})
		return
	}

	if len(embedding) == 0 {
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": "runner returned an empty embedding"})
		return
	}
	// The legacy endpoint returns float64, unlike /api/embed.
	if limit := s.requestAdmission().limits.OutputBytes; int64(len(embedding)) > limit/8 {
		inferenceError(c, http.StatusRequestEntityTooLarge, "embedding_output_limit", fmt.Sprintf("embedding output exceeds %d bytes", limit))
		return
	}
	e := make([]float64, len(embedding))
	for i, v := range embedding {
		e[i] = float64(v)
		if math.IsNaN(e[i]) || math.IsInf(e[i], 0) {
			c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": "embedding contains NaN or Inf values"})
			return
		}
	}

	resp := api.EmbeddingResponse{
		Embedding: e,
	}
	c.JSON(http.StatusOK, resp)
}

func (s *Server) PullHandler(c *gin.Context) {
	var req api.PullRequest
	err := middleware.BindInferenceJSON(c, &req)
	switch {
	case errors.Is(err, io.EOF):
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	case err != nil:
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	// TEMP(drifkin): we're temporarily allowing to continue pulling cloud model
	// stub-files until we integrate cloud models into `/api/tags` (in which case
	// this roundabout way of "adding" cloud models won't be needed anymore). So
	// right here normalize any `:cloud` models into the legacy-style suffixes
	// `:<tag>-cloud` and `:cloud`
	modelRef, err := parseNormalizePullModelRef(cmp.Or(req.Model, req.Name))
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, errtypes.InvalidModelNameErrMsg)
		return
	}

	name := modelRef.Name
	selection := huggingFaceSelection{File: req.HuggingFaceFile, Draft: req.HuggingFaceDraft, Projector: req.HuggingFaceProjector, Revision: req.HuggingFaceRevision}
	if err := selection.validate(); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if selection.explicit() && !isHuggingFaceName(name) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "Hugging Face selection requires a huggingface.co model"})
		return
	}

	sourceHost, sourceScheme := name.Host, name.ProtocolScheme
	name, err = getExistingName(name)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	name.Host, name.ProtocolScheme = sourceHost, sourceScheme

	runner, err := normalizeRunner(req.Runner)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	streamCtx, stopStream := context.WithCancel(c.Request.Context())
	defer stopStream()
	ch := make(chan any)
	go func() {
		defer close(ch)
		fn := func(r api.ProgressResponse) {
			if r.Status == "success" {
				reportDownloadedThinking(streamCtx, name, runner, func(progress api.ProgressResponse) {
					progress.OverallTotal, progress.OverallCompleted = r.OverallTotal, r.OverallCompleted
					sendResponse(streamCtx, ch, progress)
				})
			}
			sendResponse(streamCtx, ch, r)
		}

		regOpts := &registryOptions{
			Insecure:    req.Insecure,
			HuggingFace: selection,
		}

		ctx, cancel := context.WithCancel(streamCtx)
		defer cancel()

		if err := PullModel(ctx, name.DisplayShortest(), runner, regOpts, fn); err != nil {
			sendResponse(streamCtx, ch, gin.H{"error": err.Error()})
			return
		}

		if s.modelCaches != nil && s.modelCaches.show != nil {
			s.modelCaches.show.invalidateLocal(name)
		}
	}()

	if req.Stream != nil && !*req.Stream {
		waitForStream(c, ch)
		return
	}

	streamResponse(c, ch)
}

func (s *Server) PushHandler(c *gin.Context) {
	var req api.PushRequest
	err := middleware.BindInferenceJSON(c, &req)
	switch {
	case errors.Is(err, io.EOF):
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	case err != nil:
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	mname := cmp.Or(req.Model, req.Name)
	if mname == "" {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "model is required"})
		return
	}

	streamCtx, stopStream := context.WithCancel(c.Request.Context())
	defer stopStream()
	ch := make(chan any)
	go func() {
		defer close(ch)
		fn := func(r api.ProgressResponse) {
			sendResponse(streamCtx, ch, r)
		}

		regOpts := &registryOptions{
			Insecure: req.Insecure,
		}

		ctx, cancel := context.WithCancel(streamCtx)
		defer cancel()

		name, err := getExistingName(model.ParseName(mname))
		if err != nil {
			sendResponse(streamCtx, ch, gin.H{"error": err.Error()})
			return
		}
		destination := model.ParseName(mname)
		name.Host, name.ProtocolScheme = destination.Host, destination.ProtocolScheme

		if err := PushModel(ctx, name.DisplayShortest(), regOpts, fn); err != nil {
			sendResponse(streamCtx, ch, gin.H{"error": err.Error()})
		}
	}()

	if req.Stream != nil && !*req.Stream {
		waitForStream(c, ch)
		return
	}

	streamResponse(c, ch)
}

// getExistingModelForRunner first tries the model retained by a loaded runner.
// A link pins a standalone manifest. Copies require a fresh digest check.
// For lists a previously missing child can appear under the very same tag.
func (s *Server) getExistingModelForRunner(name, runner string) (*Model, error) {
	n := model.ParseName(name)
	if s.sched != nil && n.IsValid() && !manifest.IsDigestReferenceName(n) {
		for _, loaded := range s.sched.loadedModelsForName(n, runner) {
			canonical := model.ParseName(loaded.Name)
			linked := true
			if loaded.ManifestDigest != "" && loaded.ManifestDigest == loaded.Digest {
				match := manifest.MatchLoadedTag(canonical, loaded.Digest)
				if match == manifest.NoTagMatch {
					continue
				}
				linked = match == manifest.LinkedTag
			} else if !manifest.NamedManifestPointsToDigest(canonical, loaded.Digest) {
				continue // a copied parent alone cannot validate the selected child
			}
			if loaded.selectedDigest() != loaded.Digest {
				// Recheck selection without decoding the model config,
				// template and GGUF metadata again on a warm hit.
				current, err := manifest.ParseNamedManifestForRunner(canonical, runner)
				if err != nil || current.Digest() != loaded.Digest ||
					current.SelectedDigest() != loaded.ManifestDigest || current.SelectedRunner() != loaded.Runner {
					continue
				}
			}
			if !linked || loaded.runnerSelection != runner {
				// A warm hit may change the explicit/default selection. Keep
				// the request's intent for a later media restore. Return a
				// fresh view of copied tags, sharing immutable parsed layers.
				selected := *loaded
				selected.runnerSelection = runner
				return &selected, nil
			}
			return loaded, nil
		}
	}

	m, err := loadExistingModelForRunner(name, runner)
	if err == nil {
		m.runnerSelection = runner
	}
	return m, err
}

// loadExistingModelForRunner uses the manifest parsed while resolving the
// stored spelling of a model.
func loadExistingModelForRunner(name, runner string) (*Model, error) {
	n := model.ParseName(name)
	if !n.IsValid() {
		return GetModelForRunner(name, runner)
	}

	selected, err := existingManifestForRunner(n, runner)
	if err != nil {
		return nil, err
	}
	if !manifest.IsDigestReferenceName(n) {
		n = selected.Name()
	}
	return modelFromManifest(n, selected)
}

func existingManifestForRunner(n model.Name, runner string) (*manifest.Manifest, error) {
	if manifest.IsDigestReferenceName(n) {
		return manifest.ParseNamedManifestForRunner(n, runner)
	}
	return manifest.FindNamedManifestForRunner(n, runner)
}

// getExistingName searches the models directory for the longest prefix match of
// the input name and returns the input name with all existing parts replaced
// with each part found. If no parts are found, the input name is returned as
// is.
func getExistingName(n model.Name) (model.Name, error) {
	var zero model.Name
	if manifest.IsDigestReferenceName(n) {
		return n, nil
	}

	// The usual request names an existing model. Avoid decoding every installed
	// manifest just to resolve its spelling; partial matches below are for new names.
	if name, err := manifest.FindName(n); err == nil {
		return name, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return zero, err
	}
	if local := n.LocalName(); !local.EqualFold(n) {
		if name, err := manifest.FindName(local); err == nil {
			return name, nil
		} else if !errors.Is(err, os.ErrNotExist) {
			return zero, err
		}
	}

	existing, err := manifest.Manifests(true)
	if err != nil {
		return zero, err
	}
	// Find the single manifest with the longest consecutive
	// case-insensitive prefix match (host -> namespace -> model) and copy
	// only the matching prefix parts from that manifest. The tag is left
	// as-is so that an unrelated manifest with a matching tag cannot
	// influence the casing of a different model's tag (e.g. pulling
	// "myorg/mymodel:q8" when "MyOrg/MyModel:q4" and
	// "OtherOrg/OtherModel:Q8" exist must not produce "MyOrg/MyModel:Q8").
	var best model.Name
	bestLen := 0
	for e := range existing {
		length := 0
		if strings.EqualFold(e.Host, n.Host) {
			length = 1
			if strings.EqualFold(e.Namespace, n.Namespace) {
				length = 2
				if strings.EqualFold(e.Model, n.Model) {
					length = 3
				}
			}
		}
		if length > bestLen {
			bestLen = length
			best = e
		}
	}

	switch bestLen {
	case 3:
		n.Host = best.Host
		n.Namespace = best.Namespace
		n.Model = best.Model
	case 2:
		n.Host = best.Host
		n.Namespace = best.Namespace
	case 1:
		n.Host = best.Host
	}

	return n, nil
}

func (s *Server) DeleteHandler(c *gin.Context) {
	var r api.DeleteRequest
	if err := middleware.BindInferenceJSON(c, &r); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	requestedModel := cmp.Or(r.Model, r.Name)
	modelRef, err := parseDeleteModelRef(requestedModel)
	if err != nil {
		switch {
		case errors.Is(err, errConflictingModelSource):
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		case errors.Is(err, model.ErrUnqualifiedName):
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("name %q is invalid", requestedModel)})
		default:
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		}
		return
	}

	n, err := getExistingName(modelRef.Name)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", requestedModel)})
		return
	}

	release, _ := reserveModelTarget(n)
	if release == nil {
		c.JSON(http.StatusConflict, gin.H{"error": errModelWriteBusy.Error()})
		return
	}
	defer release()
	if !matchesModelSource(modelRef.Name, n) {
		c.JSON(http.StatusConflict, gin.H{"error": "local model has a different or unknown origin; select the local name to delete it"})
		return
	}
	removed, err := manifest.RemoveNamed(n)
	if err != nil {
		switch {
		case os.IsNotExist(err):
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", requestedModel)})
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}
	removeGGUFMetadata(removed...)
	if err := manifest.ReleaseModelOrigin(n); err != nil {
		slog.Warn("could not remove model origin", "error", err)
	}
}

// Gin serializes model details synchronously and RetrieveWriter reads only
// public metadata. Other typed writers retain their independent response.
func sharedShowResponseFor(w gin.ResponseWriter) func(*api.ShowResponse) *api.ShowResponse {
	if _, custom := w.(interface{ WriteModelResponse(*api.ShowResponse) error }); custom {
		if _, knownReader := w.(*middleware.RetrieveWriter); !knownReader {
			return cloneShowResponse
		}
	}
	return func(resp *api.ShowResponse) *api.ShowResponse { return resp }
}

func (s *Server) ShowHandler(c *gin.Context) {
	var req api.ShowRequest
	err := middleware.BindInferenceJSON(c, &req)
	switch {
	case errors.Is(err, io.EOF):
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	case err != nil:
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	req.Model = cmp.Or(req.Model, req.Name)
	if req.Model == "" {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "model is required"})
		return
	}
	requestedModel := req.Model
	ctx := c.Request.Context()
	if ctx.Err() != nil {
		c.AbortWithStatus(499)
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, err.Error())
		return
	}

	if modelRef.Source == modelSourceCloud {
		req.Model = modelRef.Base
		req.Runner = ""
		req.AllManifests = false
		if modelShowCacheable(req) && s.modelCaches != nil && s.modelCaches.show != nil {
			if disabled, _ := internalcloud.Status(); disabled {
				c.JSON(http.StatusForbidden, gin.H{"error": internalcloud.DisabledError(cloudErrRemoteModelDetailsUnavailable)})
				return
			}

			if resp, ok := s.modelCaches.show.cloudResponse(ctx, req, sharedShowResponseFor(c.Writer)); ok {
				writeModelResponse(c, resp)
				return
			}
		}
		proxyCloudJSONRequest(c, req, cloudErrRemoteModelDetailsUnavailable)
		return
	}

	if req.Runner, err = normalizeRunner(req.Runner); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if req.AllManifests && req.Runner != "" {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "runner cannot be used with all_manifests"})
		return
	}

	selected, err := selectShowManifest(modelRef.Name, req.Runner)
	if err != nil {
		writeShowError(c, modelRef.Name.DisplayShortest(), err)
		return
	}
	req.Model = selected.name.DisplayShortest()

	var resp *api.ShowResponse
	if req.AllManifests {
		resp, err := selected.all(ctx, req, modelRef.Source == modelSourceLocal)
		if ctx.Err() != nil {
			c.AbortWithStatus(499)
			return
		}
		if err != nil {
			writeShowError(c, req.Model, err)
			return
		}

		writeModelResponse(c, resp)
		return
	}

	if modelShowCacheable(req) && s.modelCaches != nil && s.modelCaches.show != nil {
		resp, err = s.modelCaches.show.localResponse(ctx, req, selected, sharedShowResponseFor(c.Writer))
	} else {
		resp, err = selected.info(ctx, req)
	}
	if ctx.Err() != nil {
		c.AbortWithStatus(499)
		return
	}
	if err != nil {
		writeShowError(c, req.Model, err)
		return
	}

	if modelRef.Source == modelSourceLocal && resp.RemoteHost != "" {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", modelRef.Original)})
		return
	}

	userAgent := c.Request.UserAgent()
	if strings.HasPrefix(userAgent, copilotChatUserAgentPrefix) {
		// Override one top-level key. The vocabulary and tensors can stay in
		// the immutable snapshot shared with simultaneous ordinary requests.
		overlay := *resp
		overlay.ModelInfo = maps.Clone(resp.ModelInfo)
		resp = &overlay
		if resp.ModelInfo == nil {
			resp.ModelInfo = map[string]any{}
		}
		// Copilot Chat prefers `general.basename`, but this is usually not what
		// users are familiar with, so echo back the requested model name.
		resp.ModelInfo["general.basename"] = requestedModel
	}

	writeModelResponse(c, resp)
}

func GetModelInfo(req api.ShowRequest) (*api.ShowResponse, error) {
	return getModelInfo(context.Background(), req)
}

func getModelInfo(ctx context.Context, req api.ShowRequest) (*api.ShowResponse, error) {
	runner, err := normalizeRunner(req.Runner)
	if err != nil {
		return nil, api.StatusError{
			StatusCode:   http.StatusBadRequest,
			ErrorMessage: err.Error(),
		}
	}
	req.Runner = runner

	selected, err := selectShowManifest(model.ParseName(req.Model), req.Runner)
	if err != nil {
		return nil, err
	}
	return selected.info(ctx, req)
}

func modelInfoForManifest(ctx context.Context, req api.ShowRequest, name model.Name, mf *manifest.Manifest, variants []manifest.Manifest) (*api.ShowResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m, err := modelFromManifest(name, mf)
	if err != nil {
		return nil, err
	}

	if m.Config.RemoteHost != "" {
		if disabled, _ := internalcloud.Status(); disabled {
			return nil, api.StatusError{
				StatusCode:   http.StatusForbidden,
				ErrorMessage: internalcloud.DisabledError(cloudErrRemoteModelDetailsUnavailable),
			}
		}
	}

	modelDetails := modelDetailsFor(m, m.Config, m.Runner)

	if req.System != "" {
		m.System = req.System
	}
	// Apply the request-local overlay before constructing any of the three
	// views: model_options, the printable parameters and the Modelfile.
	if len(req.Options) > 0 {
		if m.Options == nil {
			m.Options = make(map[string]any)
		}
		maps.Copy(m.Options, req.Options)
		if v, reset := req.Options["kv_cache_initial_tokens"]; reset && v == nil {
			delete(m.Options, "kv_cache_initial_tokens")
		}
	}

	available := m.Capabilities()
	resp := &api.ShowResponse{
		License:      strings.Join(m.License, "\n"),
		System:       m.System,
		Template:     m.Template.String(),
		Details:      modelDetails,
		Messages:     m.Messages,
		Capabilities: m.publicCapabilitiesFor(available),
		ModifiedAt:   mf.FileInfo().ModTime(),
		Requires:     m.Config.Requires,
		// Several integrations crash on a nil/omitempty+empty ModelInfo, so by
		// default we return an empty map.
		ModelInfo: make(map[string]any),
	}
	resp.ModelOptions = m.Options
	resp.Renderer = resolveRendererName(m)
	resp.Parser = m.Config.Parser
	resp.TemplateSource = m.templateSource()
	if !slices.Contains(resp.Capabilities, model.CapabilityDecision) {
		analyzeNativeThinking(ctx, m, available, nil)
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		resp.Thinking = m.thinkingWithCapabilities(resp.Capabilities)
	}
	if slices.Contains(resp.Capabilities, model.CapabilitySpeech) {
		resp.Voices = speechVoices(mf)
	}

	// Only a manifest list has a separate selected child and runner summaries.
	if mf.SelectedDigest() != mf.Digest() {
		resp.Manifests, err = manifestSummariesForShow(variants, mf)
		if err != nil {
			return nil, err
		}
	}

	if m.Config.RemoteHost != "" {
		resp.RemoteHost = m.Config.RemoteHost
		resp.RemoteModel = m.Config.RemoteModel

		if m.Config.ModelFamily != "" {
			resp.ModelInfo = make(map[string]any)
			resp.ModelInfo["general.architecture"] = m.Config.ModelFamily

			if m.Config.BaseName != "" {
				resp.ModelInfo["general.basename"] = m.Config.BaseName
			}

			if m.Config.ContextLen > 0 {
				resp.ModelInfo[fmt.Sprintf("%s.context_length", m.Config.ModelFamily)] = m.Config.ContextLen
			}

			if m.Config.EmbedLen > 0 {
				resp.ModelInfo[fmt.Sprintf("%s.embedding_length", m.Config.ModelFamily)] = m.Config.EmbedLen
			}
		}
	}

	var params []string
	cs := 30
	for _, k := range slices.Sorted(maps.Keys(m.Options)) {
		switch val := m.Options[k].(type) {
		case []any:
			for _, nv := range val {
				params = append(params, fmt.Sprintf("%-*s %#v", cs, k, nv))
			}
		default:
			params = append(params, fmt.Sprintf("%-*s %#v", cs, k, val))
		}
	}
	resp.Parameters = strings.Join(params, "\n")

	var sb strings.Builder
	fmt.Fprintln(&sb, "# Modelfile generated by \"ollama show\"")
	modelfile, inherited := m.exportModelfile()
	if !inherited {
		fmt.Fprintln(&sb, "# To build a new Modelfile based on this, replace FROM with:")
		fmt.Fprintf(&sb, "# FROM %s\n\n", m.ShortName)
	}
	sb.WriteString(modelfile)
	resp.Modelfile = sb.String()

	remote := m.Config.RemoteHost != "" && m.Config.RemoteModel != ""
	if m.IsMLX() && (slices.Contains(m.Config.Capabilities, "completion") || slices.Contains(m.Config.Capabilities, "decision") || slices.Contains(m.Config.Capabilities, "speech")) {
		info, tensors, dtype := readSafetensorsModelInfo(mf, req.Verbose && !remote, resp.Details.QuantizationLevel == "")
		if arch, ok := info["general.architecture"].(string); ok && arch != "" {
			resp.Details.Family = arch
		}
		if count, ok := info["general.parameter_count"].(int64); ok && count > 0 {
			resp.Details.ParameterSize = format.HumanNumber(uint64(count))
		}
		if resp.Details.QuantizationLevel == "" {
			resp.Details.QuantizationLevel = dtype
		}
		if !remote && info != nil {
			resp.ModelInfo = info
		}
		resp.Tensors = tensors
		return resp, nil
	}

	if remote {
		return resp, nil
	}

	// Image and embedding models have safetensors layers rather than a GGUF.
	if slices.Contains(available, model.CapabilityImage) {
		if req.Verbose {
			resp.Tensors = scanSafetensorsLayers(mf, true, false).tensors
		}
		return resp, nil
	}
	if m.IsMLX() && slices.Contains(available, model.CapabilityEmbedding) {
		info, tensors, _ := readSafetensorsModelInfo(mf, req.Verbose, false)
		if info != nil {
			resp.ModelInfo = info
		}
		resp.Tensors = tensors
		return resp, nil
	}

	kvData, tensors, err := getModelData(m.modelPaths(), req.Verbose)
	if err != nil {
		return nil, err
	}

	resp.Template = selectedModelTemplate(m, kvData)
	if isUnknownQuantization(resp.Details.QuantizationLevel) {
		if value := kvData.FileType().String(); !isUnknownQuantization(value) {
			resp.Details.QuantizationLevel = value
		}
	}

	modelInfo := jsonSafeValues(kvData)
	delete(modelInfo, "general.name")
	delete(modelInfo, "tokenizer.chat_template")
	resp.ModelInfo = modelInfo

	if req.SpeculativeInfo {
		info := &api.SpeculativeModelInfo{EmbeddedMTP: llm.HasEmbeddedMTP(kvData, tensors)}
		for _, layer := range mf.Layers {
			switch layer.MediaType {
			case "application/vnd.ollama.image.model":
				info.TargetDigests = append(info.TargetDigests, layer.Digest)
				info.TargetBytes += layer.Size
			case manifest.MediaTypeImageDraft:
				info.DraftDigests = append(info.DraftDigests, layer.Digest)
				info.DraftBytes += layer.Size
			}
		}
		if m.DraftPath != "" {
			info.DraftType, err = llm.ExternalDraftType(m.DraftPath, m.DraftShardPaths...)
			if err != nil {
				return nil, err
			}
		}
		resp.SpeculativeInfo = info
	}

	if req.Verbose {
		resp.Tensors = describeGGUFTensors(tensors)
	}

	if len(m.ProjectorPaths) > 0 {
		projectorData, _, err := getModelData(m.ProjectorPaths[:1], req.Verbose)
		if err != nil {
			return nil, err
		}
		projectorInfo := jsonSafeValues(projectorData)
		resp.ProjectorInfo = projectorInfo
	}

	return resp, nil
}

func describeGGUFTensors(tensors gguf.Tensors) []api.Tensor {
	items := make([]api.Tensor, tensors.Len())
	names := make(map[gguf.TensorType]string)
	for i, tensor := range tensors.All() {
		tensorType, found := names[tensor.Type]
		if !found {
			tensorType = tensor.Type.String()
			if tensorType != "unknown" {
				tensorType = strings.ToUpper(tensorType)
			}
			names[tensor.Type] = tensorType
		}
		items[i] = api.Tensor{Name: tensor.Name, Type: tensorType, Shape: tensor.Shape}
	}
	return items
}

func getModelData(paths []string, verbose bool) (*gguf.Metadata, gguf.Tensors, error) {
	if len(paths) == 0 {
		return nil, gguf.Tensors{}, os.ErrNotExist
	}

	maxArraySize := 0
	if verbose {
		maxArraySize = -1
	}
	data, err := llm.LoadModel(paths[0], maxArraySize, paths[1:]...)
	if err != nil {
		return nil, gguf.Tensors{}, err
	}

	return data.KV(), data.Tensors(), nil
}

func selectedModelTemplate(m *Model, kv *gguf.Metadata) string {
	if m.HasChatTemplate && chatModeForModel(m) == chatExecutionModeNative {
		if chatTemplate := llm.NativeChatTemplate(kv.String("general.architecture"), kv.ChatTemplate()); chatTemplate != "" {
			return chatTemplate
		}
	}
	return m.Template.String()
}

func (s *Server) ListHandler(c *gin.Context) {
	models, err := listModels(c.Request.Context())
	if err != nil {
		if errors.Is(err, context.Canceled) {
			c.AbortWithStatus(499)
			return
		}
		if errors.Is(err, context.DeadlineExceeded) {
			c.AbortWithStatusJSON(http.StatusGatewayTimeout, gin.H{"error": err.Error()})
			return
		}
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	writeModelResponse(c, api.ListResponse{Models: models})
}

func (s *Server) CopyHandler(c *gin.Context) {
	var r api.CopyRequest
	if err := middleware.BindInferenceJSON(c, &r); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	srcRef, err := parseAndValidateModelRef(r.Source)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("source %q is invalid", r.Source)})
		return
	}
	if srcRef.Source == modelSourceCloud {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("source %q is invalid", r.Source)})
		return
	}
	src := srcRef.Name
	src, err = getExistingName(src)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	dst := model.ParseName(r.Destination)
	if !dst.IsValid() {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("destination %q is invalid", r.Destination)})
		return
	}
	dst, err = getExistingName(dst.LocalName())
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	release, _ := reserveModelTarget(dst)
	if release == nil {
		c.JSON(http.StatusConflict, gin.H{"error": errModelWriteBusy.Error()})
		return
	}
	defer release()
	// Keep the registry check and the subsequent snapshot on the same
	// source when a qualified request fell back to the local alias.
	if !manifest.SameLogicalName(srcRef.Name, src) && modelWriteKey(src) != modelWriteKey(dst) {
		releaseSource, _ := reserveModelTarget(src)
		if releaseSource == nil {
			c.JSON(http.StatusConflict, gin.H{"error": errModelWriteBusy.Error()})
			return
		}
		defer releaseSource()
	}
	if !matchesModelSource(srcRef.Name, src) {
		c.JSON(http.StatusConflict, gin.H{"error": "local model has a different or unknown origin; select the local source to copy it"})
		return
	}
	warning, err := CopyModel(src, dst)
	switch {
	case errors.Is(err, os.ErrNotExist):
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model %q not found", r.Source)})
	case errors.Is(err, manifest.ErrCopySourceChanged):
		c.JSON(http.StatusConflict, gin.H{"error": err.Error()})
	case errors.Is(err, manifest.ErrNoCompatibleManifest):
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
	case err != nil:
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
	default:
		c.JSON(http.StatusOK, api.ProgressResponse{Status: cmp.Or(warning, "success")})
	}
}

func (s *Server) HeadBlobHandler(c *gin.Context) {
	digest := manifest.NormalizeDigest(c.Param("digest"))
	path, err := manifest.BlobsPath(digest)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	size, err := checkImportBlob(c.Request.Context(), path, digest, -1)
	if errors.Is(err, os.ErrNotExist) || errors.Is(err, errDigestMismatch) {
		c.AbortWithStatusJSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("blob %q not found", digest)})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	// A local import can repair a truncated blob without hashing every
	// cached file. Report the size from the same stat as the existence check.
	c.Header("Content-Length", strconv.FormatInt(size, 10))
	c.Status(http.StatusOK)
}

func (s *Server) CreateBlobHandler(c *gin.Context) {
	status, failure := importRequestBlob(c)
	if failure != nil {
		c.AbortWithStatusJSON(status, failure)
		return
	}
	c.Status(status)
}

// Release reservations and the cleanup gate before writing to the client.
func importRequestBlob(c *gin.Context) (int, gin.H) {
	downloadCleanupGate.RLock()
	defer downloadCleanupGate.RUnlock()
	digest := manifest.NormalizeDigest(c.Param("digest"))
	path, err := manifest.BlobsPath(digest)
	if err != nil {
		return http.StatusBadRequest, gin.H{"error": err.Error()}
	}

	ctx := c.Request.Context()
	size := c.Request.ContentLength
	_, err = checkImportBlob(ctx, path, digest, size)
	switch {
	case ctx.Err() != nil:
		return 499, gin.H{"error": ctx.Err().Error()}
	case errors.Is(err, os.ErrNotExist), errors.Is(err, errDigestMismatch):
		// Replace a damaged file only after validating the new payload.
	case err != nil:
		return http.StatusInternalServerError, gin.H{"error": err.Error()}
	default:
		return http.StatusOK, nil
	}

	reservation, err := modelTransfersDisk.reserve(ctx, path, max(0, size))
	if err != nil {
		if ctx.Err() != nil {
			return 499, gin.H{"error": ctx.Err().Error()}
		}
		return http.StatusInsufficientStorage, gin.H{"error": err.Error(), "code": "insufficient_disk_space", "retryable": false}
	}
	defer reservation.close()
	controller := http.NewResponseController(c.Writer)
	defer guardRequestUpload(ctx, controller, c.Request.Body)()
	source := &uploadReader{ctx: ctx, controller: controller, body: c.Request.Body, remaining: size}
	reader := &modelDiskReader{source: source, reservation: reservation, unknown: size < 0}
	if _, err := manifest.ImportLayer(reader, "", digest); err != nil {
		if ctx.Err() != nil {
			return 499, gin.H{"error": ctx.Err().Error()}
		}
		if errors.Is(err, manifest.ErrLayerDigestMismatch) || errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, errUploadSize) {
			return http.StatusBadRequest, gin.H{"error": err.Error()}
		}
		if imagegen.IsDiskSpaceError(err) {
			return http.StatusInsufficientStorage, gin.H{"error": err.Error(), "code": "insufficient_disk_space", "retryable": false}
		}
		return http.StatusInternalServerError, gin.H{"error": err.Error()}
	}

	// An earlier interrupted transfer may have left a verification marker
	// and metadata belonging to the damaged file.
	removeGGUFMetadata(digest)
	return http.StatusCreated, nil
}

func isLocalIP(ip netip.Addr) bool {
	if interfaces, err := net.Interfaces(); err == nil {
		for _, iface := range interfaces {
			addrs, err := iface.Addrs()
			if err != nil {
				continue
			}

			for _, a := range addrs {
				if parsed, _, err := net.ParseCIDR(a.String()); err == nil {
					if parsed.String() == ip.String() {
						return true
					}
				}
			}
		}
	}

	return false
}

func allowedHost(host string) bool {
	host = strings.ToLower(host)

	if host == "" || host == "localhost" {
		return true
	}

	if hostname, err := os.Hostname(); err == nil && host == strings.ToLower(hostname) {
		return true
	}

	tlds := []string{
		"localhost",
		"local",
		"internal",
	}

	// check if the host is a local TLD
	for _, tld := range tlds {
		if strings.HasSuffix(host, "."+tld) {
			return true
		}
	}

	return false
}

func allowedHostsMiddleware(addr net.Addr) gin.HandlerFunc {
	return func(c *gin.Context) {
		if addr == nil {
			c.Next()
			return
		}

		if addr, err := netip.ParseAddrPort(addr.String()); err == nil && !addr.Addr().IsLoopback() {
			c.Next()
			return
		}

		host, _, err := net.SplitHostPort(c.Request.Host)
		if err != nil {
			host = c.Request.Host
		}

		if addr, err := netip.ParseAddr(host); err == nil {
			if addr.IsLoopback() || addr.IsPrivate() || addr.IsUnspecified() || isLocalIP(addr) {
				c.Next()
				return
			}
		}

		if allowedHost(host) {
			if c.Request.Method == http.MethodOptions {
				c.AbortWithStatus(http.StatusNoContent)
				return
			}

			c.Next()
			return
		}

		c.AbortWithStatus(http.StatusForbidden)
	}
}

func (s *Server) GenerateRoutes() (http.Handler, error) {
	codexDesktopProxy, err := newCodexDesktopProxy()
	if err != nil {
		return nil, err
	}

	corsConfig := cors.DefaultConfig()
	corsConfig.AllowWildcard = true
	corsConfig.AllowBrowserExtensions = true
	corsConfig.AllowHeaders = []string{
		"Authorization",
		"Content-Type",
		"User-Agent",
		"Accept",
		"X-Requested-With",
		"X-Request-ID",
		"X-Wildgoose-Priority",

		// OpenAI compatibility headers
		"OpenAI-Beta",
		"x-stainless-arch",
		"x-stainless-async",
		"x-stainless-custom-poll-interval",
		"x-stainless-helper-method",
		"x-stainless-lang",
		"x-stainless-os",
		"x-stainless-package-version",
		"x-stainless-poll-helper",
		"x-stainless-retry-count",
		"x-stainless-runtime",
		"x-stainless-runtime-version",
		"x-stainless-timeout",
	}
	corsConfig.AllowOrigins = envconfig.AllowedOrigins()
	corsConfig.ExposeHeaders = append(corsConfig.ExposeHeaders, "X-Request-ID", "X-Wildllama-Queue-Ms", "Retry-After")

	r := gin.Default()
	r.HandleMethodNotAllowed = true
	r.Use(
		cors.New(corsConfig),
		allowedHostsMiddleware(s.addr),
		s.imageInferenceGate(),
		s.inferenceGuard(),
	)

	// General
	r.HEAD("/", func(c *gin.Context) { c.String(http.StatusOK, "Ollama is running") })
	r.GET("/", func(c *gin.Context) { c.String(http.StatusOK, "Ollama is running") })
	r.HEAD("/api/version", func(c *gin.Context) { c.JSON(http.StatusOK, gin.H{"version": version.Version}) })
	r.GET("/api/version", s.versionHandler)
	r.GET("/api/activity", s.RuntimeActivityHandler)
	r.GET("/api/memory/cuda", s.CUDAFreeMemoryHandler)
	s.registerImageRoutes(r)
	r.GET("/api/huggingface/search", s.HuggingFaceSearchHandler)
	r.GET("/api/huggingface/files", s.HuggingFaceFilesHandler)
	r.GET("/api/status", s.StatusHandler)
	// Codex uses this existing Ollama listener for both native and Ollama
	// models. The proxy selects the upstream per request.
	r.Any(proxy.CodexDesktopPathPrefix+"/*path", gin.WrapH(codexDesktopProxy))

	// Local model cache management (new implementation is at end of function)
	r.POST("/api/pull", s.PullHandler)
	r.DELETE("/api/download", s.DiscardDownloadHandler)
	r.POST("/api/push", s.PushHandler)
	r.HEAD("/api/tags", s.ListHandler)
	r.GET("/api/tags", s.ListHandler)
	r.POST("/api/show", s.ShowHandler)
	r.DELETE("/api/delete", s.DeleteHandler)

	r.POST("/api/me", s.WhoamiHandler)
	r.GET("/api/balance", s.BalanceHandler)
	r.GET("/api/usage", s.UsageHandler)

	r.POST("/api/signout", s.SignoutHandler)
	// deprecated
	r.DELETE("/api/user/keys/:encodedKey", s.SignoutHandler)

	// Create
	r.POST("/api/create", s.CreateHandler)
	r.POST("/api/blobs/:digest", s.CreateBlobHandler)
	r.HEAD("/api/blobs/:digest", s.HeadBlobHandler)
	r.POST("/api/copy", s.CopyHandler)
	r.POST("/api/experimental/web_search", s.WebSearchExperimentalHandler)
	r.POST("/api/experimental/web_fetch", s.WebFetchExperimentalHandler)
	r.GET("/api/experimental/model-recommendations", s.ModelRecommendationsExperimentalHandler)

	// Inference
	r.GET("/api/ps", s.PsHandler)
	r.POST("/api/generate", s.withInferenceRequestLogging("/api/generate", s.GenerateHandler)...)
	r.POST("/api/chat", s.withInferenceRequestLogging("/api/chat", s.ChatHandler)...)
	r.POST("/api/embed", s.EmbedHandler)
	r.POST("/api/embeddings", s.EmbeddingsHandler)
	r.POST("/v1/systemone", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), s.SystemOneHandler)

	// Inference (OpenAI compatibility)
	// TODO(cloud-stage-a): apply Modelfile overlay deltas for local models with cloud
	// parents on v1 request families while preserving this explicit :cloud passthrough.
	r.POST("/v1/chat/completions", s.withInferenceRequestLogging("/v1/chat/completions", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), middleware.ShareChatPayload, s.chatAdapter(middleware.ChatMiddleware), s.ChatHandler)...)
	r.POST("/v1/completions", s.withInferenceRequestLogging("/v1/completions", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), middleware.ShareInferencePayload, middleware.CompletionsMiddleware(), s.GenerateHandler)...)
	r.POST("/v1/embeddings", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), middleware.ShareInferencePayload, middleware.EmbeddingsMiddleware(), s.EmbedHandler)
	r.GET("/v1/models", middleware.ListMiddleware(), s.ListHandler)
	modelDetails := r.Group("/v1/models", cloudModelPathPassthroughMiddleware(cloudErrRemoteModelDetailsUnavailable), middleware.RetrieveMiddleware())
	for _, path := range []string{"/:model", "/:model/:second", "/:model/:second/:third"} {
		modelDetails.GET(path, s.ShowHandler)
	}
	r.POST("/v1/responses", s.withInferenceRequestLogging("/v1/responses", s.responsesCompactionMiddleware(), cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), middleware.ShareChatPayload, s.chatAdapter(middleware.ResponsesMiddleware), s.ChatHandler)...)
	r.POST("/v1/responses/compact", s.ResponsesCompactHandler)
	// OpenAI-compatible audio endpoints
	r.POST("/v1/audio/transcriptions", middleware.ShareChatPayload, middleware.TranscriptionMiddleware(), s.ChatHandler)
	r.POST("/v1/audio/speech", s.SpeechHandler)

	// Inference (Anthropic compatibility)
	r.POST("/v1/messages", s.withInferenceRequestLogging("/v1/messages", cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable), middleware.ShareChatPayload, s.chatAdapter(middleware.AnthropicMessagesMiddleware), s.ChatHandler)...)

	return r, nil
}

func (s *Server) ModelRecommendationsExperimentalHandler(c *gin.Context) {
	recs := defaultModelRecommendations
	source := "default"
	if s.modelCaches != nil && s.modelCaches.recommendations != nil {
		ctx := context.Background()
		if c.Request != nil {
			ctx = c.Request.Context()
		}
		recs = s.modelCaches.recommendations.GetSWR(ctx)
		source = "cache"
	}

	slog.Debug("serving model recommendations", "recommendation_source", source, "count", len(recs))
	c.JSON(http.StatusOK, api.ModelRecommendationsResponse{
		Recommendations: recs,
	})
}

var registerWebP = sync.OnceFunc(func() {
	image.RegisterFormat("webp", "RIFF????WEBP", webp.Decode, webp.DecodeConfig)
})

func Serve(ln net.Listener) error {
	// net/http owns the listener only after startup checks succeed.
	handedOff := false
	defer func() {
		if !handedOff {
			_ = ln.Close()
		}
	}()
	slog.SetDefault(logutil.NewLogger(os.Stderr, envconfig.LogLevel()))
	slog.Info("server config", "env", envconfig.Values())
	cloudDisabled, _ := internalcloud.Status()
	slog.Info(fmt.Sprintf("Ollama cloud disabled: %t", cloudDisabled))

	blobsDir, err := manifest.BlobsPath("")
	if err != nil {
		return err
	}
	if err := llm.PruneSplitModelDirs(blobsDir, time.Now().Add(-layerPruneGracePeriod)); err != nil {
		return err
	}
	if err := fixBlobs(blobsDir); err != nil {
		return err
	}
	if _, err := manifest.LocalizeModelNames(); err != nil {
		slog.Warn("could not localize all model names", "error", err)
	}

	if !envconfig.NoPrune() {
		if _, err := manifest.Manifests(false); err != nil {
			slog.Warn("corrupt manifests detected, skipping prune operation.  Re-pull or delete to clear", "error", err)
		} else {
			// clean up unused layers and manifests
			if err := PruneLayers(); err != nil {
				return err
			}

			for _, rootFn := range []func() (string, error){manifest.Path, manifest.V2Path} {
				manifestsPath, err := rootFn()
				if err != nil {
					return err
				}

				if err := manifest.PruneDirectory(manifestsPath); err != nil && !os.IsNotExist(err) {
					return err
				}
			}
		}
	}

	s := &Server{
		addr:        ln.Addr(),
		modelCaches: newModelCaches(),
	}
	if err := s.initRequestLogging(); err != nil {
		return err
	}

	if useClient2 {
		slog.Warn("OLLAMA_EXPERIMENT=client2 is no longer available. Please remove this environment.")
	}

	h, err := s.GenerateRoutes()
	if err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	schedCtx, schedDone := context.WithCancel(ctx)
	sched := InitScheduler(schedCtx)
	s.sched = sched
	// A listener failure needs the same cleanup as a normal stop.
	defer func() {
		s.stopImageJobs()
		schedDone()
		sched.unloadAllRunners()
	}()

	s.modelCaches.Start(ctx)
	s.sched.Run(schedCtx)
	registerWebP()

	// At startup we retrieve GPU information so we can get log messages before loading a model
	// This will log warnings to the log in case we have problems with detected GPUs
	gpus := discover.GPUDevices(ctx, nil)
	discover.LogDetails(gpus)

	totalVRAM, defaultCtx := defaultContextForGPUs(gpus, envconfig.GpuOverhead())
	s.defaultNumCtx = defaultCtx
	slog.Info("vram-based default context", "total_vram", format.HumanBytes2(totalVRAM), "default_num_ctx", s.defaultNumCtx)

	slog.Info(fmt.Sprintf("Listening on %s (version %s)", ln.Addr(), version.Version))
	handedOff = true
	return serveHTTP(ctx, ln, h)
}

func serveHTTP(parent context.Context, ln net.Listener, handler http.Handler) error {
	// A process can restart its listener. Keep routes and connection
	// lifetimes local to this instance, including on unexpected Accept errors.
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	mux := http.NewServeMux()
	mux.Handle("/", handler)
	base := context.WithValue(ctx, cacheLifetimeKey{}, ctx)
	srv := &http.Server{
		Handler:           mux,
		BaseContext:       func(net.Listener) context.Context { return base },
		ReadHeaderTimeout: 30 * time.Second,
	}
	stopped := make(chan struct{})
	context.AfterFunc(ctx, func() {
		defer close(stopped)
		_ = srv.Close()
	})
	err := srv.Serve(ln)
	cancel()
	<-stopped
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

func defaultContextForGPUs(gpus []ml.DeviceInfo, reserve uint64) (uint64, int) {
	var total uint64
	for _, gpu := range gpus {
		total = saturatingMemorySum(total, gpu.TotalMemory-min(gpu.TotalMemory, reserve))
	}
	// Allow for small differences in the usable capacity of nominal 24/48 GiB cards.
	switch {
	case total >= 47*format.GibiByte:
		return total, 262144
	case total >= 23*format.GibiByte:
		return total, 32768
	default:
		return total, 4096
	}
}

const incompleteResponseMessage = "response stream ended before completion"

func waitForStream(c *gin.Context, ch chan any) {
	c.Header("Content-Type", "application/json")
	var terminal api.ProgressResponse
	for {
		var resp any
		var ok bool
		select {
		case <-c.Request.Context().Done():
			return
		case resp, ok = <-ch:
		}
		if !ok {
			break
		}
		switch r := resp.(type) {
		case api.ProgressResponse:
			if r.Status == "success" {
				terminal = r
			}
		case gin.H:
			status, ok := r["status"].(int)
			if !ok {
				status = http.StatusInternalServerError
			}
			errorMsg, ok := r["error"].(string)
			if !ok {
				errorMsg = "unknown error"
			}
			c.JSON(status, gin.H{"error": errorMsg})
			return
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": "unknown message type"})
			return
		}
	}

	if terminal.Status == "" {
		c.JSON(http.StatusBadGateway, gin.H{"error": incompleteResponseMessage})
		return
	}
	c.JSON(http.StatusOK, terminal)
}

// A response consumer may return before its producer (disconnect, write
// failure or parser error). Never leave the producer holding a runner slot
// while sending to an abandoned response channel.
func sendResponse(ctx context.Context, ch chan<- any, value any) bool {
	if ctx.Err() != nil {
		return false
	}
	select {
	case ch <- value:
		return true
	case <-ctx.Done():
		return false
	}
}

func streamResponse(c *gin.Context, ch chan any) {
	c.Header("Content-Type", "application/x-ndjson")
	ctx := c.Request.Context()
	encoder := json.NewEncoder(c.Writer)
	var textEncoder streamTextEncoder
	// Preserve wrappers and their write/error behavior. Only a matching
	// protocol adapter knows how to render its native frame directly.
	var chatWriter interface{ WriteModelResponse(api.ChatResponse) error }
	switch writer := c.Writer.(type) {
	case *middleware.ChatWriter:
		chatWriter = writer
	case *middleware.ResponsesWriter:
		chatWriter = writer
	case *middleware.AnthropicWriter:
		chatWriter = writer
	case *middleware.WebSearchResponsesWriter:
		chatWriter = writer
	case *middleware.WebSearchAnthropicWriter:
		chatWriter = writer
	}
	generateWriter, _ := c.Writer.(*middleware.CompleteWriter)
	wroteFrame := func(err error) bool {
		if err != nil {
			slog.Info("streamResponse: writing frame failed", "error", err)
			return false
		}
		return true
	}
	complete := false
	c.Stream(func(_ io.Writer) bool {
		var val any
		var ok bool
		select {
		case <-ctx.Done():
			return false
		case val, ok = <-ch:
		}
		if !ok {
			if complete || ctx.Err() != nil {
				return false
			}
			val = gin.H{"error": incompleteResponseMessage, "status": http.StatusBadGateway}
		}
		switch frame := val.(type) {
		case *api.ChatResponse:
			complete = complete || frame.Done
			if chatWriter != nil && c.Writer.Status() == http.StatusOK {
				return wroteFrame(chatWriter.WriteModelResponse(*frame))
			}
		case *api.GenerateResponse:
			complete = complete || frame.Done
			if generateWriter != nil && generateWriter.Status() == http.StatusOK {
				return wroteFrame(generateWriter.WriteModelResponse(*frame))
			}
		case api.ChatResponse:
			complete = complete || frame.Done
			if chatWriter != nil && c.Writer.Status() == http.StatusOK {
				return wroteFrame(chatWriter.WriteModelResponse(frame))
			}
		case api.GenerateResponse:
			complete = complete || frame.Done
			if generateWriter != nil && generateWriter.Status() == http.StatusOK {
				return wroteFrame(generateWriter.WriteModelResponse(frame))
			}
		case api.ProgressResponse:
			complete = complete || frame.Status == "success"
		}

		// errors are provided as a gin.H with an "error" field and
		// an optional "status" field.  For errors that are streamed
		// before any content, we need to set the status code and
		// content type for the error.
		if h, ok := val.(gin.H); ok {
			if e, ok := h["error"].(string); ok {
				status, ok := h["status"].(int)
				if !ok {
					status = http.StatusInternalServerError
				}

				if !c.Writer.Written() {
					c.Header("Content-Type", "application/json")
					c.JSON(status, inferenceErrorBody(h, e))
				} else {
					if err := encoder.Encode(inferenceErrorBody(h, e)); err != nil {
						slog.Error("streamResponse failed to encode json error", "error", err)
					}
				}

				return false
			}
		}

		if data := textEncoder.encode(val); data != nil {
			_, err := c.Writer.Write(data)
			return wroteFrame(err)
		}
		return wroteFrame(encoder.Encode(val))
	})
}

// Auxiliary clients must measure the server's GPU when connected remotely.
func (s *Server) CUDAFreeMemoryHandler(c *gin.Context) {
	ctx, cancel := context.WithTimeout(c.Request.Context(), 5*time.Second)
	defer cancel()
	free, err := (&schedulerImageText{server: s}).FreeVRAM(ctx)
	if err != nil {
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, gin.H{"free_bytes": free})
}

func (s *Server) StatusHandler(c *gin.Context) {
	disabled, source := internalcloud.Status()
	c.JSON(http.StatusOK, api.StatusResponse{
		Cloud: api.CloudStatus{
			Disabled: disabled,
			Source:   source,
		},
	})
}

func (s *Server) BalanceHandler(c *gin.Context) {
	c.Header("Cache-Control", "private, no-store")
	// Use the account signed into this server, regardless of caller credentials.
	c.Request.Header.Del("Authorization")
	proxyCloudRequest(c, nil, cloudErrBalanceUnavailable)
}

func (s *Server) UsageHandler(c *gin.Context) {
	c.Header("Cache-Control", "private, no-store")
	// Use the account signed into this server, regardless of caller credentials.
	c.Request.Header.Del("Authorization")
	proxyCloudRequest(c, nil, cloudErrUsageUnavailable)
}

func (s *Server) WebSearchExperimentalHandler(c *gin.Context) {
	s.webExperimentalProxyHandler(c, "/api/web_search", cloudErrWebSearchUnavailable)
}

func (s *Server) WebFetchExperimentalHandler(c *gin.Context) {
	s.webExperimentalProxyHandler(c, "/api/web_fetch", cloudErrWebFetchUnavailable)
}

func (s *Server) webExperimentalProxyHandler(c *gin.Context, proxyPath, disabledOperation string) {
	// This endpoint is authenticated by the server's cloud signature. A client
	// may have supplied an unrelated provider credential (for example, Codex's
	// Responses API key); it must not be sent to the web-search service.
	c.Request.Header.Del("Authorization")

	limit := s.requestAdmission().limits.BodyBytes
	if c.Request.ContentLength > limit {
		c.AbortWithStatusJSON(http.StatusRequestEntityTooLarge, gin.H{"error": "web request exceeds the request body limit"})
		return
	}
	defer limitRequestUpload(c, limit)()
	body, err := readRequestBody(c.Request)
	if err != nil {
		c.AbortWithStatusJSON(compatibilityBodyStatus(err), gin.H{"error": err.Error()})
		return
	}

	if len(bytes.TrimSpace(body)) == 0 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	}

	proxyCloudRequestWithPath(c, body, proxyPath, disabledOperation)
}

func (s *Server) WhoamiHandler(c *gin.Context) {
	// todo allow other hosts
	u, err := url.Parse("https://ollama.com")
	if err != nil {
		slog.Error(err.Error())
		c.JSON(http.StatusInternalServerError, gin.H{"error": "URL parse error"})
		return
	}

	client := api.NewClient(u, http.DefaultClient)
	user, err := client.Whoami(c.Request.Context())
	if err != nil {
		var authErr api.AuthorizationError
		if errors.As(err, &authErr) && authErr.StatusCode == http.StatusUnauthorized {
			// Preserve an actionable sign-in response for launch; other failures
			// below mean account or plan verification is temporarily unavailable.
			sURL := authErr.SigninURL
			if sURL == "" {
				var sErr error
				sURL, sErr = signinURL()
				if sErr != nil {
					slog.Error(sErr.Error())
					c.JSON(http.StatusInternalServerError, gin.H{"error": "error getting authorization details"})
					return
				}
			}
			c.JSON(http.StatusUnauthorized, gin.H{"error": "unauthorized", "signin_url": sURL})
			return
		}

		slog.Error(err.Error())
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": "account unavailable"})
		return
	}

	if user == nil || user.Name == "" {
		sURL, sErr := signinURL()
		if sErr != nil {
			slog.Error(sErr.Error())
			c.JSON(http.StatusInternalServerError, gin.H{"error": "error getting authorization details"})
			return
		}

		c.JSON(http.StatusUnauthorized, gin.H{"error": "unauthorized", "signin_url": sURL})
		return
	}

	if strings.TrimSpace(user.Plan) == "" {
		slog.Warn("account plan was not set; defaulting to free")
		user.Plan = "free"
	}
	c.JSON(http.StatusOK, user)
}

func (s *Server) SignoutHandler(c *gin.Context) {
	pubKey, err := auth.GetPublicKey()
	if err != nil {
		slog.Error("couldn't get public key", "error", err)
		c.JSON(http.StatusInternalServerError, gin.H{"error": "there was an error signing out"})
		return
	}

	encKey := base64.RawURLEncoding.EncodeToString([]byte(pubKey))

	// todo allow other hosts
	u, err := url.Parse("https://ollama.com")
	if err != nil {
		slog.Error(err.Error())
		c.JSON(http.StatusInternalServerError, gin.H{"error": "URL parse error"})
		return
	}

	client := api.NewClient(u, http.DefaultClient)
	err = client.Disconnect(c.Request.Context(), encKey)
	if err != nil {
		var authError api.AuthorizationError
		if errors.As(err, &authError) {
			c.JSON(http.StatusUnauthorized, gin.H{"error": "you are not currently signed in"})
			return
		}
		c.JSON(http.StatusInternalServerError, gin.H{"error": "there was an error signing out"})
		return
	}

	c.JSON(http.StatusOK, nil)
}

func (s *Server) PsHandler(c *gin.Context) {
	models := []api.ProcessModelResponse{}

	for _, v := range s.sched.loadedModels() {
		m := v.model
		displayName := model.ParseName(m.ShortName).DisplayShortest()
		digest := m.selectedDigest()
		runner := v.runner
		if runner == "" {
			runner = m.Runner
		}
		if runner == "" {
			// Legacy manifests predate runner metadata; report the default
			// the scheduler applies for the config's weight format.
			runner, _ = manifest.MetadataForConfig(m.Config)
		}
		if normalized, err := normalizeRunner(runner); err == nil && normalized != "" {
			runner = normalized
		}
		modelDetails := modelDetailsFor(m, m.Config, runner)

		contextLength := v.contextLength
		if slices.Contains(m.Config.Capabilities, "speech") {
			// Speech models have no text context.
			contextLength = 0
		}

		mr := api.ProcessModelResponse{
			Model:         displayName,
			Name:          displayName,
			Size:          v.size,
			SizeVRAM:      v.sizeVRAM,
			Digest:        digest,
			Details:       modelDetails,
			ExpiresAt:     v.expiresAt,
			ContextLength: contextLength,
			Runner:        runner,
			Loading:       v.loading,
		}
		if reporter, ok := v.llama.(llm.RuntimeMemoryReporter); ok && !v.loading {
			memory := reporter.RuntimeMemory()
			mr.Memory = &memory
		}

		models = append(models, mr)
	}

	slices.SortStableFunc(models, func(i, j api.ProcessModelResponse) int {
		// longest duration remaining listed first
		return cmp.Compare(j.ExpiresAt.Unix(), i.ExpiresAt.Unix())
	})

	// Preserve the /api/ps model schema. Automatic limits are known only
	// after the first device discovery in the scheduler.
	c.JSON(http.StatusOK, gin.H{"models": models, "max_loaded_models": s.sched.runnerLimit.Load()})
}

func toolCallId() string {
	const letterBytes = "abcdefghijklmnopqrstuvwxyz0123456789"
	var b [8]byte
	for i := range b {
		b[i] = letterBytes[rand.Intn(len(letterBytes))]
	}
	return "call_" + string(b[:])
}

func preservedTokensForCompletion(builtinParser parsers.Parser) []string {
	if builtinParser != nil {
		return builtinParser.PreservedTokens()
	}
	return nil
}

func toolCallTagForCompletion(toolParser *tools.Parser) string {
	if toolParser == nil {
		return ""
	}
	return toolParser.Tag()
}

func thinkingCloseForCompletion(builtinParser parsers.Parser, thinkTagParser *thinkingparser.Parser) []string {
	if builtinParser != nil {
		return builtinParser.ThinkingClose()
	}
	if thinkTagParser != nil {
		return []string{thinkTagParser.ClosingTag}
	}
	return nil
}

func leadingBOSForModel(m *Model) string {
	if m == nil || m.Config.Renderer == "" {
		return ""
	}

	return renderers.LeadingBOSForRenderer(resolveRendererName(m))
}

func optionsForPrompt(opts *api.Options, runner llm.LlamaServer) *api.Options {
	if opts == nil || runner == nil {
		return opts
	}

	// The scheduler normalizes non-positive sizes on its private options copy.
	// Use the actual runner window in that case, including for strict budgets.
	if ctxLen := runner.ContextLength(); ctxLen > 0 && (opts.NumCtx <= 0 || opts.NumCtx > ctxLen) {
		copied := *opts
		copied.NumCtx = ctxLen
		return &copied
	}

	return opts
}

type chatExecutionMode int

const (
	chatExecutionModeNative chatExecutionMode = iota
	chatExecutionModeRendered
)

func chatModeForModel(m *Model) chatExecutionMode {
	if m.IsMLX() || usesOllamaRenderedChat(m) {
		return chatExecutionModeRendered
	}

	return chatExecutionModeNative
}

func llamaServerConfigForModel(m *Model) llm.LlamaServerConfig {
	cfg := llm.LlamaServerConfig{
		DisableJinja:         usesOllamaRenderedChat(m),
		ManifestDigest:       strings.TrimPrefix(m.selectedDigest(), "sha256:"),
		DraftModelPath:       m.DraftPath,
		DraftModelShardPaths: slices.Clone(m.DraftShardPaths),
	}
	if d := m.profileDraft; d != nil {
		// Mutable profile bindings are outside the manifest digest. Include
		// the revision in the checkpoint and placement fingerprints.
		cfg.DraftRevision = d.revision
	}
	return cfg
}

func usesOllamaRenderedChat(m *Model) bool {
	return m != nil && (m.Config.Renderer != "" || m.Config.Parser != "" || shouldUseHarmony(m) || shouldUseGoTemplate(m))
}

func shouldUseGoTemplate(m *Model) bool {
	if !m.HasGoTemplate {
		return false
	}
	if goTemplateEnvSet() {
		return envconfig.GoTemplate(true)
	}

	return !m.PreferChatTemplate && envconfig.GoTemplate(true)
}

func writeChatResponse(c *gin.Context, req api.ChatRequest, ch chan any) {
	if req.Stream != nil && !*req.Stream {
		var resp api.ChatResponse
		var toolCalls []api.ToolCall
		var parts responseParts
		for {
			var rr any
			var ok bool
			select {
			case <-c.Request.Context().Done():
				return
			case rr, ok = <-ch:
			}
			if !ok {
				break
			}
			switch t := rr.(type) {
			case api.ChatResponse:
				// Only copy a frame if another one follows it. The native
				// and templated producers send a single confirmed response.
				parts.append(resp.Message.Content, resp.Message.Thinking, resp.Logprobs)
				if len(req.Tools) > 0 {
					toolCalls = append(toolCalls, resp.Message.ToolCalls...)
				}
				resp = t
			case gin.H:
				msg, ok := t["error"].(string)
				if !ok {
					msg = "unexpected error format in response"
				}

				status, ok := t["status"].(int)
				if !ok {
					status = http.StatusInternalServerError
				}

				c.JSON(status, inferenceErrorBody(t, msg))
				return
			default:
				c.JSON(http.StatusInternalServerError, gin.H{"error": "unexpected response"})
				return
			}
		}

		if !resp.Done {
			c.JSON(http.StatusBadGateway, gin.H{"error": incompleteResponseMessage})
			return
		}
		parts.finish(&resp.Message.Content, &resp.Message.Thinking, &resp.Logprobs)

		if len(toolCalls) > 0 {
			resp.Message.ToolCalls = append(toolCalls, resp.Message.ToolCalls...)
		}

		writeModelResponse(c, resp)
		return
	}

	streamResponse(c, ch)
}

func (s *Server) ChatHandler(c *gin.Context) {
	checkpointStart := time.Now()

	var req api.ChatRequest
	body := struct {
		*api.ChatRequest
		InputBudget *int            `json:"input_budget"`
		Think       json.RawMessage `json:"think"`
	}{ChatRequest: &req}
	if !bindInferenceJSON(c, &body) {
		return
	}
	if err := middleware.RestoreChatPayload(c, req.Messages); err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	for i := range req.Messages {
		if !validInferenceImages(c, req.Messages[i].Images) {
			return
		}
	}

	if body.InputBudget != nil {
		if *body.InputBudget < 1 {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "input_budget must be positive"})
			return
		}
		disabled := false
		req.Truncate, req.Shift = &disabled, &disabled
		c.Request = c.Request.WithContext(context.WithValue(c.Request.Context(), strictBudgetKey{}, *body.InputBudget))
	}
	if len(body.Think) > 0 {
		if err := json.Unmarshal(body.Think, &req.Think); err != nil {
			err = s.thinkingInputError(c.Request.Context(), req.Model, err)
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}

	if req.TopLogprobs < 0 || req.TopLogprobs > 20 {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "top_logprobs must be between 0 and 20"})
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, "model is required")
		return
	}

	if modelRef.Source == modelSourceCloud {
		if !checkInferenceModelIdentity(c, nil) {
			return
		}
		req.Model = modelRef.Base
		req.Runner = ""
		if c.GetBool(cloudWebSearchOrchestrationKey) {
			proxyCloudJSONRequestWithPath(c, req, "/api/chat", cloudErrRemoteInferenceUnavailable)
			return
		}
		proxyCloudJSONRequest(c, req, cloudErrRemoteInferenceUnavailable)
		return
	}

	if runner, err := normalizeRunner(req.Runner); err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	} else {
		req.Runner = runner
	}

	m, selection, err := s.chatModel(c, modelRef.Name, req.Runner)
	if err != nil {
		switch {
		case errors.Is(err, os.ErrNotExist):
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		case errors.Is(err, manifest.ErrNoCompatibleManifest):
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		case err.Error() == errtypes.InvalidModelNameErrMsg:
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	if !checkInferenceModelIdentity(c, m) {
		return
	}

	if modelRef.Source == modelSourceLocal && m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		return
	}

	// expire the runner
	if len(req.Messages) == 0 && req.KeepAlive != nil && req.KeepAlive.Duration == 0 {
		s.sched.expireRunner(m)

		c.JSON(http.StatusOK, api.ChatResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Message:    api.Message{Role: "assistant"},
			Done:       true,
			DoneReason: "unload",
		})
		return
	}

	if m.Config.RemoteHost != "" && m.Config.RemoteModel != "" {
		if disabled, _ := internalcloud.Status(); disabled {
			c.JSON(http.StatusForbidden, gin.H{"error": internalcloud.DisabledError(cloudErrRemoteInferenceUnavailable)})
			return
		}

		origModel := req.Model

		remoteURL, err := url.Parse(m.Config.RemoteHost)
		if err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		if !slices.Contains(envconfig.Remotes(), remoteURL.Hostname()) {
			slog.Info("remote model", "remotes", envconfig.Remotes(), "remoteURL", m.Config.RemoteHost, "hostname", remoteURL.Hostname())
			c.JSON(http.StatusBadRequest, gin.H{"error": "this server cannot run this remote model"})
			return
		}

		req.Model = m.Config.RemoteModel
		req.Runner = ""
		if req.Options == nil {
			req.Options = map[string]any{}
		}

		req.Messages = chatMessagesForRequest(m, req.Messages)

		for k, v := range m.Options {
			if _, ok := req.Options[k]; !ok {
				req.Options[k] = v
			}
		}

		contentType := "application/x-ndjson"
		if req.Stream != nil && !*req.Stream {
			contentType = "application/json; charset=utf-8"
		}
		c.Header("Content-Type", contentType)

		fn := func(resp api.ChatResponse) error {
			resp.Model = origModel
			resp.RemoteModel = m.Config.RemoteModel
			resp.RemoteHost = m.Config.RemoteHost

			data, err := json.Marshal(resp)
			if err != nil {
				return err
			}

			if _, err = c.Writer.Write(append(data, '\n')); err != nil {
				return err
			}
			c.Writer.Flush()
			return nil
		}

		client := api.NewClient(remoteURL, http.DefaultClient)
		err = client.Chat(c.Request.Context(), &req, fn)
		if err != nil {
			var authError api.AuthorizationError
			if errors.As(err, &authError) {
				sURL, sErr := signinURL()
				if sErr != nil {
					slog.Error(sErr.Error())
					c.JSON(http.StatusInternalServerError, gin.H{"error": "error getting authorization details"})
					return
				}

				c.JSON(authError.StatusCode, gin.H{"error": "unauthorized", "signin_url": sURL})
				return
			}
			var apiError api.StatusError
			if errors.As(err, &apiError) {
				c.JSON(apiError.StatusCode, apiError)
				return
			}
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		return
	}

	var modelCaps []model.Capability
	var thinking *model.Thinking
	if selection != nil {
		modelCaps, thinking = selection.caps, selection.thinking
	} else {
		modelCaps = m.Capabilities()
		thinking = m.genericThinking(modelCaps)
	}
	if thinking == nil {
		if err := api.ValidateLegacyThinking(req.Think); err != nil {
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
	}

	caps := []model.Capability{model.CapabilityCompletion}
	if len(req.Tools) > 0 {
		caps = append(caps, model.CapabilityTools)
	}

	requestedThink := req.Think
	think := renderers.ResolveThinking(requestedThink, thinking)
	req.Think = think
	if slices.Contains(modelCaps, model.CapabilityThinking) {
		caps = append(caps, model.CapabilityThinking)
		if req.Think == nil && thinking == nil {
			req.Think = &api.ThinkValue{Value: true}
		}
	} else {
		if req.Think != nil && req.Think.Bool() {
			// Clients may retain thinking settings when switching models.
			if _, ok := c.Get("relax_thinking"); ok {
				slog.Debug("model does not support thinking, relaxing thinking to nil", "model", req.Model)
				req.Think = nil
			} else {
				c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support thinking", req.Model)})
				return
			}
		}
	}

	leaseCtx, releaseLease := context.WithCancel(c.Request.Context())
	defer releaseLease()
	r, m, opts, err := s.scheduleWithCapabilities(leaseCtx, m, modelCaps, caps, req.Options, req.KeepAlive, req.Shift)
	if errors.Is(err, errCapabilityCompletion) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support chat", req.Model)})
		return
	} else if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}

	recovery := s.hostKVRecovery(m, opts, req.KeepAlive, req.Shift, releaseLease, req.Options)
	checkpointLoaded := time.Now()

	if len(req.Messages) == 0 {
		c.JSON(http.StatusOK, api.ChatResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Message:    api.Message{Role: "assistant"},
			Done:       true,
			DoneReason: "load",
		})
		return
	}

	msgs := chatMessagesForRequest(m, req.Messages)

	parserName := parserNameForModel(m)
	if shouldUseHarmony(m) {
		// harmony's Reasoning field only understands low/medium/high; map "max" to "high"
		if req.Think != nil {
			if s, ok := req.Think.Value.(string); ok && s == "max" {
				req.Think.Value = "high"
			}
		}
	}

	// Reuse resolved thinking for server-side tool follow-ups.
	if w, ok := c.Writer.(interface{ SetThinking(*api.ThinkValue) }); ok {
		w.SetThinking(req.Think)
	}

	if chatModeForModel(m) == chatExecutionModeNative {
		s.handleNativeChat(c, req, m, r, opts, msgs, checkpointStart, checkpointLoaded, recovery)
		return
	}

	var builtinParser parsers.Parser
	processedTools := req.Tools

	if parserName != "" {
		builtinParser = parsers.ParserForName(parserName)
		if builtinParser != nil {
			// Determine last message for chat prefill
			var lastMessage *api.Message
			if len(msgs) > 0 {
				lastMessage = &msgs[len(msgs)-1]
			}
			// Initialize parser and get processed tools
			processedTools = builtinParser.Init(req.Tools, lastMessage, req.Think)
		}
	}

	truncate := req.Truncate == nil || *req.Truncate
	if m.IsMLX() {
		truncate = false
	}
	promptOpts := optionsForPrompt(opts, r)
	leadingBOS := leadingBOSForModel(m)
	shift := resolveContextShift(req.Shift, m)
	var sizing completionSizing
	counter := sizing.counter(r, leadingBOS, msgs, shift, truncate && !req.DebugRenderOnly)
	prompt, media, err := chatPrompt(c.Request.Context(), m, counter, promptOpts, msgs, processedTools, req.Think, truncate || strictInputBudget(c.Request.Context()) > 0)
	if err != nil {
		var status api.StatusError
		if errors.As(err, &status) {
			c.JSON(status.StatusCode, gin.H{"error": status.ErrorMessage})
			return
		}
		slog.Error("chat prompt error", "error", err)
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	// If debug mode is enabled, return the rendered template instead of calling the model
	if req.DebugRenderOnly {
		c.JSON(http.StatusOK, api.ChatResponse{
			Model:     req.Model,
			CreatedAt: time.Now().UTC(),
			DebugInfo: &api.DebugInfo{
				RenderedTemplate: prompt,
				ImageCount:       len(media),
			},
		})
		return
	}

	var thinkTagParser *thinkingparser.Parser
	openingTag, closingTag := thinkingparser.InferTags(m.Template.Template)
	if req.Think != nil && req.Think.Bool() && openingTag != "" && closingTag != "" {
		thinkTagParser = &thinkingparser.Parser{
			OpeningTag: openingTag,
			ClosingTag: closingTag,
		}

		if strings.HasSuffix(strings.TrimSpace(prompt), openingTag) {
			thinkTagParser.AddContent(openingTag)
		}
	}

	var toolParser *tools.Parser
	if len(req.Tools) > 0 && (builtinParser == nil || !builtinParser.HasToolSupport()) {
		toolParser = tools.NewParser(m.Template.Template, req.Tools)
	}

	streamCtx, stopStream := context.WithCancel(c.Request.Context())
	defer stopStream()
	ch := make(chan any)
	go func() {
		defer close(ch)

		ctx, cancel := context.WithCancel(streamCtx)
		defer cancel()

		var parserErr error
		delivery := chatDelivery{history: req.Messages, parts: collectResponse(req.Stream)}

		err := recovery.completion(ctx, &r, llm.CompletionRequest{
			Prompt:          prompt,
			PreparedPrompt:  sizing.prepared,
			Media:           media,
			Format:          req.Format,
			Options:         opts,
			Shift:           shift,
			Truncate:        truncate,
			Logprobs:        req.Logprobs,
			TopLogprobs:     req.TopLogprobs,
			PreservedTokens: preservedTokensForCompletion(builtinParser),
			ToolCallTag:     toolCallTagForCompletion(toolParser),
			LeadingBOS:      leadingBOS,
			ThinkingClose:   thinkingCloseForCompletion(builtinParser, thinkTagParser),
		}, func(r llm.CompletionResponse) {
			if delivery.final.Done || parserErr != nil {
				return
			}
			res := api.ChatResponse{
				PromptProgress: r.PromptProgress,
				Model:          req.Model,
				CreatedAt:      time.Now().UTC(),
				Message:        api.Message{Role: "assistant", Content: r.Content},
				Done:           r.Done,
				Metrics: api.Metrics{
					PromptEvalCount:           r.PromptEvalCount,
					PromptEvalCachedCount:     r.PromptEvalCachedCount,
					PromptCacheReuse:          r.PromptCacheReuse,
					PromptEvalDuration:        r.PromptEvalDuration,
					EvalCount:                 r.EvalCount,
					EvalDuration:              r.EvalDuration,
					GPUFirst:                  r.GPUFirst,
					SpeculativeDraftTokens:    r.SpeculativeDraftTokens,
					SpeculativeAcceptedTokens: r.SpeculativeAcceptedTokens,
				},
				Logprobs: toAPILogprobs(r.Logprobs),
			}
			// Parsers may buffer an entire tool argument (including source files).
			// Keep the stream live on real incoming output without publishing an
			// incomplete tool call or inventing model content/token counts.
			sendBufferedProgress := func(phase string) {
				if delivery.parts != nil || r.Done || r.Content == "" {
					return
				}
				if p := delivery.progress.Next(phase); p != nil {
					sendResponse(streamCtx, ch, api.ChatResponse{
						Model: req.Model, CreatedAt: res.CreatedAt,
						Message: api.Message{Role: "assistant"}, GenerationProgress: p,
					})
				}
			}

			if r.Done {
				res.DoneReason = r.DoneReason.String()
				res.TotalDuration = time.Since(checkpointStart)
				res.LoadDuration = checkpointLoaded.Sub(checkpointStart)
			}
			if r.PromptProgress != nil && r.Content == "" && !r.Done {
				delivery.emit(ctx, ch, &res)
				return
			}

			if builtinParser != nil {
				trace := logutil.TraceEnabled(ctx)
				if trace {
					slog.Log(ctx, logutil.LevelTrace, "builtin parser input", "parser", parserName, "content", r.Content)
				}

				content, thinking, toolCalls, cut, err := parsers.AddWithLimit(builtinParser, r.Content, r.Done, r.DoneReason == llm.DoneReasonLength)
				if err != nil {
					parserErr = err
					cancel()
					return
				}

				res.Message.Content = content
				res.Message.Thinking = thinking
				res.ToolCallsTruncated = cut
				for i := range toolCalls {
					toolCalls[i].ID = toolCallId()
				}
				res.Message.ToolCalls = toolCalls

				if content == "" && thinking == "" && len(toolCalls) == 0 && !r.Done && len(res.Logprobs) == 0 {
					if trace {
						slog.Log(ctx, logutil.LevelTrace, "builtin parser empty output", "parser", parserName)
					}
					sendBufferedProgress("buffered_output")
					return
				}
				if trace {
					slog.Log(ctx, logutil.LevelTrace, "builtin parser output", "parser", parserName, "content", content, "thinking", thinking, "toolCalls", toolCalls, "done", r.Done)
				}
			} else if thinkTagParser != nil {
				thinkingContent, remainingContent := thinkTagParser.AddChunk(res.Message.Content, r.Done)
				if thinkingContent == "" && remainingContent == "" && !r.Done && len(res.Logprobs) == 0 {
					// need to accumulate more to decide what to send
					sendBufferedProgress("buffered_output")
					return
				}
				res.Message.Thinking = thinkingContent
				res.Message.Content = remainingContent
			}

			// For a thinking-only parser, apply the template's tool syntax to
			// visible content only. Builtins with tool support handled it above.
			if toolParser != nil {
				toolCalls, content := toolParser.Add(res.Message.Content)
				if r.Done {
					content += toolParser.Content()
					res.ToolCallsTruncated = r.DoneReason == llm.DoneReasonLength && toolParser.IncompleteCall()
				}
				res.Message.Content = content
				for i := range toolCalls {
					toolCalls[i].ID = toolCallId()
				}
				res.Message.ToolCalls = toolCalls
				if content == "" && len(toolCalls) == 0 && res.Message.Thinking == "" {
					//  Send logprobs while content is being buffered by the parser for tool calls
					if len(res.Logprobs) > 0 && !r.Done {
						logprobRes := res
						logprobRes.Message.Content = ""
						logprobRes.Message.ToolCalls = nil
						delivery.emit(streamCtx, ch, &logprobRes)
					} else {
						sendBufferedProgress("tool_call")
					}

					if r.Done {
						delivery.emit(streamCtx, ch, &res)
					}
					return
				}
			}

			delivery.emit(streamCtx, ch, &res)
		})
		delivery.finish(streamCtx, ch, err == nil && parserErr == nil)
		if parserErr != nil {
			sendResponse(streamCtx, ch, gin.H{"error": parserErr.Error()})
			return
		}
		if err != nil {
			s.sched.expireRunnersForRuntimeOOM(m, err)
			sendResponse(streamCtx, ch, inferenceErrorPayload(err))
		}
	}()

	writeChatResponse(c, req, ch)
}

// Generate and debug previews consume the rendered text. Ordinary native
// chat instead reuses a prepared submission and never needs the text here.
type nativePromptRender struct {
	text  string
	ready bool
}

func (p nativePromptRender) resolve(ctx context.Context, r llm.LlamaServer, req llm.ChatRequest) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if p.ready {
		return p.text, nil
	}
	return r.ApplyChatTemplate(ctx, req)
}

func prepareNativeChatRequest(ctx context.Context, m *Model, r llm.LlamaServer, opts *api.Options, nativeReq llm.ChatRequest, truncate bool, render *nativePromptRender) (llm.ChatRequest, llm.PreparedChat, error) {
	messages, err := nativeInstructionMessages(m, nativeReq.Messages)
	if err != nil {
		return nativeReq, nil, err
	}
	nativeReq.Messages = messages
	key := ""
	// Reuse the normal render/tokenization and prepared submission. For a strict
	// budget fittingPromptStart rejects overflow before selecting any suffix.
	truncate = truncate || strictInputBudget(ctx) > 0
	if render == nil && truncate && (len(nativeReq.Messages) > 1 || strictInputBudget(ctx) > 0) && countChatImages(nativeReq.Messages) == 0 {
		key = crand.Text()
	}
	messages, submit, err := truncateNativeChatMessages(ctx, m, r, optionsForPrompt(opts, r), &nativeReq, truncate, key, render)
	nativeReq.Messages = messages
	return nativeReq, submit, err
}

func (s *Server) handleNativeChat(c *gin.Context, req api.ChatRequest, m *Model, r llm.LlamaServer, opts *api.Options, msgs []api.Message, checkpointStart, checkpointLoaded time.Time, recovery recoverHostKV) {
	truncate := req.Truncate == nil || *req.Truncate
	var render *nativePromptRender
	if req.DebugRenderOnly {
		render = new(nativePromptRender)
	}
	nativeReq, prepared, err := prepareNativeChatRequest(c.Request.Context(), m, r, opts, llm.ChatRequest{
		CheckpointSession: localCheckpointSession(c, msgs),
		Messages:          msgs,
		Tools:             req.Tools,
		Format:            req.Format,
		Options:           opts,
		Think:             req.Think,
		Shift:             resolveContextShift(req.Shift, m),
		Logprobs:          req.Logprobs,
		TopLogprobs:       req.TopLogprobs,
	}, truncate, render)
	if err != nil {
		slog.Error("chat template prompt error", "error", err)
		var serr api.StatusError
		if errors.As(err, &serr) {
			c.JSON(serr.StatusCode, gin.H{"error": serr.ErrorMessage})
		} else {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	if req.DebugRenderOnly {
		prompt, err := render.resolve(c.Request.Context(), r, nativeReq)
		if err != nil {
			var serr api.StatusError
			if errors.As(err, &serr) {
				c.JSON(serr.StatusCode, gin.H{"error": serr.ErrorMessage})
			} else {
				c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			}
			return
		}

		c.JSON(http.StatusOK, api.ChatResponse{
			Model:     req.Model,
			CreatedAt: time.Now().UTC(),
			DebugInfo: &api.DebugInfo{
				RenderedTemplate: prompt,
				ImageCount:       countChatImages(nativeReq.Messages),
			},
		})
		return
	}

	streamCtx, stopStream := context.WithCancel(c.Request.Context())
	defer stopStream()
	ch := make(chan any)
	go func() {
		defer close(ch)

		delivery := chatDelivery{history: req.Messages, parts: collectResponse(req.Stream)}
		onResponse := func(r llm.ChatResponse) {
			res := api.ChatResponse{
				PromptProgress:     r.PromptProgress,
				GenerationProgress: r.GenerationProgress,
				Model:              req.Model,
				CreatedAt:          time.Now().UTC(),
				Message:            r.Message,
				Done:               r.Done,
				ToolCallsTruncated: r.ToolCallsTruncated,
				Metrics: api.Metrics{
					PromptEvalCount:           r.PromptEvalCount,
					PromptEvalCachedCount:     r.PromptEvalCachedCount,
					PromptCacheReuse:          r.PromptCacheReuse,
					PromptEvalDuration:        r.PromptEvalDuration,
					EvalCount:                 r.EvalCount,
					EvalDuration:              r.EvalDuration,
					GPUFirst:                  r.GPUFirst,
					SpeculativeDraftTokens:    r.SpeculativeDraftTokens,
					SpeculativeAcceptedTokens: r.SpeculativeAcceptedTokens,
				},
				Logprobs: toAPILogprobs(r.Logprobs),
			}

			if res.Message.Role == "" {
				res.Message.Role = "assistant"
			}

			if r.Done {
				res.DoneReason = r.DoneReason.String()
				res.TotalDuration = time.Since(checkpointStart)
				res.LoadDuration = checkpointLoaded.Sub(checkpointStart)
			}

			delivery.emit(streamCtx, ch, &res)
		}
		err := recovery.chat(streamCtx, r, nativeReq, prepared, onResponse)
		delivery.finish(streamCtx, ch, err == nil)
		if err != nil {
			s.sched.expireRunnersForRuntimeOOM(m, err)
			sendResponse(streamCtx, ch, inferenceErrorPayload(err))
		}
	}()

	writeChatResponse(c, req, ch)
}

func truncateNativeChatMessages(ctx context.Context, m *Model, r llm.LlamaServer, opts *api.Options, req *llm.ChatRequest, truncate bool, prepareKey string, render *nativePromptRender) ([]api.Message, llm.PreparedChat, error) {
	if render != nil {
		*render = nativePromptRender{}
	}
	strict := strictInputBudget(ctx)
	if !truncate || opts == nil || (strict == 0 && (opts.NumCtx <= 0 || len(req.Messages) <= 1)) {
		return req.Messages, nil, nil
	}

	var previousPrompt string
	var previousTokenCount int
	haveTokenCount := false
	preparedStart := -1
	countPrompt := promptTokenCounter(r)
	var preparedSubmit llm.PreparedChat
	history := promptHistory{messages: req.Messages}
	var scratch []api.Message
	native := llm.IsLlamaCPP(r)
	preparer, canPrepare := r.(interface {
		PrepareChatSnapshot(context.Context, llm.ChatRequest, string, int) (int, llm.PreparedChat, error)
	})
	sizer, canSize := r.(interface {
		ChatTemplateTokenCount(context.Context, llm.ChatRequest) (int, error)
	})
	counter, canCount := r.(interface {
		ApplyChatTemplateWithTokenCount(context.Context, llm.ChatRequest) (string, int, error)
	})
	fitting, canFit := r.(interface {
		RenderFittingChatTemplate(context.Context, llm.ChatRequest, int) (string, int, error)
	})
	mediaCounter, hasMediaCounter := r.(interface {
		ChatMediaTokenCount(context.Context, llm.ChatRequest) (int, error)
	})
	fullCounter, hasFullCounter := r.(interface {
		CountChatInput(context.Context, llm.ChatRequest) (int, bool, error)
	})
	// Non-strict prepared requests are text-only.
	hasMedia := (strict > 0 || prepareKey == "") && countChatImages(req.Messages) > 0
	// Generate replaces attachments with numbered placeholders after sizing.
	// A multimodal probe is not the final template in that case.
	if hasMedia || prepareKey != "" || (canSize && !canCount && !canFit) {
		render = nil
	}
	budget := promptInputLimit(opts.NumCtx, strict)
	renderStart := -1
	var fit string
	if hasMedia && native {
		req.EnableMediaReuse()
	}
	// In strict mode the only admissible candidate is the entire input.
	// Ask the native multimodal parser first, even if the projector is
	// internal or a separate media-only counter is also available.
	if strict > 0 && hasFullCounter && hasMedia {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		count, ok, err := fullCounter.CountChatInput(ctx, *req)
		if err != nil {
			return nil, nil, err
		}
		if ok {
			if count <= 0 {
				return nil, nil, errors.New("invalid native input token count")
			}
			if err := checkStrictInputBudget(ctx, opts.NumCtx, count); err != nil {
				return nil, nil, err
			}
			return req.Messages, nil, nil
		}
	}
	var mediaBudget chatMediaBudget
	if hasMedia && !hasMediaCounter {
		var err error
		mediaBudget, err = estimateChatMedia(ctx, m, req.Messages, false, opts)
		if err != nil {
			return nil, nil, err
		}
	}
	historySizer := promptSizer{allowMediaWindows: !hasMediaCounter, media: mediaBudget}
	currMsgIdx, err := historySizer.fittingStart(ctx, req.Messages, opts.NumCtx, func(valid []bool) int {
		limit := historySizer.monotonicLimit(m, req.Messages, true, valid)
		if limit >= 0 && hasMediaCounter && len(req.Messages[limit].Images) != 0 {
			// A custom backend can price the same attachment differently
			// as the prompt changes. Its counter need not be monotonic.
			return -1
		}
		return limit
	}, func(i int) (int, error) {
		renderReq := *req
		if i > 0 {
			if native && !history.hasPinnedPrefix(i) {
				renderReq.Messages = slices.Clip(req.Messages[i:])
			} else {
				scratch = history.selectInto(scratch, i)
				renderReq.Messages = scratch
			}
		}
		var ctxLen int
		var rendered string
		if canPrepare && prepareKey != "" {
			count, prepared, err := preparer.PrepareChatSnapshot(ctx, renderReq, prepareKey, budget)
			if err != nil {
				return 0, err
			}
			ctxLen = count
			if prepared != nil {
				preparedStart, preparedSubmit = i, prepared
				// llama.cpp keeps encoded bytes only. Other backends can
				// retain the exact message slice across subsequent probes.
				if !native {
					scratch = nil
				}
			}
		} else if canFit && render != nil {
			prompt, count, err := fitting.RenderFittingChatTemplate(ctx, renderReq, budget)
			if err != nil {
				return 0, err
			}
			rendered, ctxLen = prompt, count
		} else if canSize && render == nil {
			count, err := sizer.ChatTemplateTokenCount(ctx, renderReq)
			if err != nil {
				return 0, err
			}
			ctxLen = count
		} else if canCount {
			prompt, count, err := counter.ApplyChatTemplateWithTokenCount(ctx, renderReq)
			if err != nil {
				return 0, err
			}
			rendered = prompt
			ctxLen = count
		} else {
			prompt, err := r.ApplyChatTemplate(ctx, renderReq)
			if err != nil {
				return 0, err
			}
			// Keep one exact prompt/count during preparation only. Templates can
			// ignore old turns; avoid repeated tokenization without hashing or
			// retaining sensitive prompts across requests.
			if !haveTokenCount || prompt != previousPrompt {
				count, err := countPrompt(ctx, prompt)
				if err != nil {
					return 0, err
				}
				previousPrompt, previousTokenCount = prompt, count
				haveTokenCount = true
			}
			ctxLen = previousTokenCount
			rendered = prompt
		}
		mediaTokens := mediaBudget.at(i)
		if hasMediaCounter {
			var err error
			mediaTokens, err = mediaCounter.ChatMediaTokenCount(ctx, renderReq)
			if err != nil {
				return 0, err
			}
		}
		if ctxLen < 0 || mediaTokens < 0 {
			return 0, errors.New("runner returned a negative chat token count")
		}
		if mediaTokens > math.MaxInt-ctxLen {
			return math.MaxInt, nil
		}
		ctxLen += mediaTokens
		// History search may end with a rejected probe. Retain only one
		// bounded, fitting result and only until the selected index is known.
		if render != nil && ctxLen <= budget && len(rendered) <= 1<<20 {
			renderStart, fit = i, rendered
		}
		return ctxLen, nil
	})
	if err != nil {
		return nil, nil, err
	}

	if currMsgIdx > 0 {
		slog.Debug("truncating native chat messages which exceed context length", "truncated", currMsgIdx)
	}
	if currMsgIdx != preparedStart {
		preparedSubmit = nil
	}
	if render != nil && currMsgIdx == renderStart {
		render.text, render.ready = fit, true
	}
	if currMsgIdx == 0 {
		return req.Messages, preparedSubmit, nil
	}
	if native && !history.hasPinnedPrefix(currMsgIdx) {
		return slices.Clip(req.Messages[currMsgIdx:]), preparedSubmit, nil
	}
	return history.selectInto(nil, currMsgIdx), preparedSubmit, nil
}

func countChatImages(msgs []api.Message) int {
	var count int
	for i := range msgs {
		count += len(msgs[i].Images)
	}
	return count
}

func handleScheduleError(c *gin.Context, name string, err error) {
	if llm.IsOutOfMemory(err) {
		c.JSON(http.StatusInsufficientStorage, inferenceErrorPayload(err))
		return
	}
	if errors.Is(err, errImageResidentOnly) {
		c.Header("Retry-After", "1")
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": err.Error(), "code": "image_gpu_resident_only", "retryable": true})
		return
	}
	status, message := scheduleError(name, err)
	c.JSON(status, gin.H{"error": message})
}

// scheduleError keeps native and OpenAI-compatible endpoints consistent while
// allowing each to use its own error response format.
func scheduleError(name string, err error) (int, string) {
	var status api.StatusError
	switch {
	case errors.As(err, &status) && status.StatusCode == http.StatusBadRequest:
		return http.StatusBadRequest, status.ErrorMessage
	case errors.Is(err, errCapabilities), errors.Is(err, errRequired), errors.Is(err, manifest.ErrNoCompatibleManifest):
		return http.StatusBadRequest, err.Error()
	case errors.Is(err, context.Canceled):
		return 499, "request canceled"
	case errors.Is(err, ErrMaxQueue):
		return http.StatusServiceUnavailable, err.Error()
	case errors.Is(err, errImageResidentOnly):
		return http.StatusServiceUnavailable, err.Error()
	case errors.Is(err, os.ErrNotExist):
		return http.StatusNotFound, fmt.Sprintf("model %q not found, try pulling it first", name)
	default:
		return http.StatusInternalServerError, err.Error()
	}
}

func chatMessagesForRequest(m *Model, requestMessages []api.Message) []api.Message {
	if len(requestMessages) == 0 {
		return nil
	}

	// Native chat reads the request's turns without editing them. Keep a
	// private copy for legacy filtering, renderers and model-owned prefixes.
	addSystem := requestMessages[0].Role != "system" && m.System != ""
	if !addSystem && len(m.Messages) == 0 && m.Config.RemoteHost == "" &&
		!filtersThinkTags(m) && chatModeForModel(m) == chatExecutionModeNative {
		return slices.Clip(requestMessages)
	}

	// Loaded runners retain m, so request messages must not share its backing slice.
	n := len(m.Messages) + len(requestMessages)
	var msgs []api.Message
	if addSystem {
		msgs = make([]api.Message, 0, n+1)
		msgs = append(msgs, api.Message{Role: "system", Content: m.System})
	} else {
		msgs = make([]api.Message, 0, n)
	}
	msgs = append(msgs, m.Messages...)
	msgs = append(msgs, requestMessages...)
	return filterThinkTags(msgs, m)
}

func filtersThinkTags(m *Model) bool {
	return m.Config.ModelFamily == "qwen3" || model.ParseName(m.Name).Model == "deepseek-r1"
}

func filterThinkTags(msgs []api.Message, m *Model) []api.Message {
	if filtersThinkTags(m) {
		end := len(msgs)
		for end > 0 && msgs[end-1].Role != "user" {
			end--
		}
		for i, msg := range msgs[:end] {
			if msg.Role == "assistant" {
				// TODO(drifkin): this is from before we added proper thinking support.
				// However, even if thinking is not enabled (and therefore we shouldn't
				// change the user output), we should probably perform this filtering
				// for all thinking models (not just qwen3 & deepseek-r1) since it tends
				// to save tokens and improve quality.
				thinkTagParser := &thinkingparser.Parser{
					OpeningTag: "<think>",
					ClosingTag: "</think>",
				}
				_, content := thinkTagParser.AddChunk(msg.Content, true)
				// A short answer can be a view into a long historical trace.
				if len(msg.Content) > 4096 && len(content) < len(msg.Content)/2 {
					content = strings.Clone(content)
				}
				msgs[i].Content = content
			}
		}
	}
	return msgs
}
