package server

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/internal/cloud"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/thinking"
	"github.com/ollama/ollama/types/model"
)

func (s *Server) thinkingInputError(ctx context.Context, name string, inputErr error) error {
	ref, err := parseAndValidateModelRef(name)
	if err != nil {
		return inputErr
	}
	var thinking *model.Thinking
	if ref.Source == modelSourceCloud {
		if disabled, _ := cloud.Status(); disabled {
			return inputErr
		}
		var cache *modelShowCache
		if s.modelCaches != nil && s.modelCaches.show != nil {
			cache = s.modelCaches.show
		} else {
			cache = newModelShowCache()
		}
		key := modelShowCloudKeyForModel(ref.Base, false)
		info, ok := cache.cloudSnapshot(key)
		if !ok {
			info, err = cache.fetchCloudShow(ctx, ref.Base, false)
			if err != nil {
				return inputErr
			}
			cache.setCloud(key, info)
		}
		thinking = info.Thinking
	} else if m, err := s.getExistingModelForRunner(ref.Name.String(), ""); err == nil {
		thinking = m.Thinking()
	}
	if !thinking.Valid() {
		return inputErr
	}
	values, _ := json.Marshal(thinking.Values)
	return fmt.Errorf("%w; supported values: %s", inputErr, values)
}

// Exact template identities keep legacy metadata from leaking to custom templates.
// These entries describe the existing local endpoint behavior, without migrations.
var legacyThinking = map[string]model.Thinking{
	// Qwen3 template with explicit /think and /no_think controls.
	"sha256:ae370d884f108d16e7cc8fd5259ebc5773a0afa6e078b11f4ed7e39a27e0dfc4": {Values: []any{false, true}, Default: true},
	// Older Qwen3 template always opens a thinking block.
	"sha256:2d54db2b9bb29ce7db54fea63a891f5859603813c555b1f88b5e0994652897f9": {Values: []any{true}, Default: true},
	// Llama3.2 tool-use template.
	"sha256:966de95ca8a62200913e3f8bfbf84c8494536f1b94b49166851e76644e966396": {Values: []any{false}, Default: false},
}

// Thinking returns the effective local serving contract. Remote models obtain
// their current contract from the remote show response.
func (m *Model) Thinking() *model.Thinking {
	return m.thinkingWithCapabilities(nil)
}

// Discovery and serving must prefer the same explicit runner controls. A
// generic Jinja probe knows nothing about architecture-specific settings.
func (m *Model) nativeThinkingControls(source string) *model.Thinking {
	arch := m.metadata.String("general.architecture")
	if arch == llm.NemoChonkArchitecture {
		return &model.Thinking{Values: []any{"low", "high", "max"}, Default: "max"}
	}
	if llm.MuseGlimmerEffort(arch, source) {
		return &model.Thinking{Values: []any{"low", "medium", "high", "xhigh"}, Default: "high"}
	}
	return thinking.TemplateControls(source)
}

func (m *Model) thinkingWithCapabilities(capabilities []model.Capability) *model.Thinking {
	if m == nil || m.Config.RemoteHost != "" {
		return nil
	}
	if shouldUseHarmony(m) {
		return renderers.ThinkingForRenderer("harmony")
	}
	if name := resolveRendererName(m); name != "" {
		thinking := renderers.ThinkingForRenderer(name)
		if thinking == nil {
			return nil
		}
		// Discovery must match the controls accepted by the serving boundary.
		if capabilities == nil {
			capabilities = m.Capabilities()
		}
		if !slices.Contains(capabilities, model.CapabilityThinking) {
			return &model.Thinking{Values: []any{false}, Default: false}
		}
		// Preserve the local endpoint's historical default-on behavior.
		if thinking.Default == false && thinking.Supports(true) {
			thinking.Default = true
		}
		return thinking
	}
	if m.HasChatTemplate && !usesOllamaRenderedChat(m) {
		source := m.metadata.String("tokenizer.chat_template")
		static := m.nativeThinkingControls(source)
		if !hasNamedThinking(static) && canProbeThinking(source) {
			if inferred, _ := loadThinkingProbe(thinkingProbePath(source)); inferred.Valid() {
				return inferred
			}
		}
		return static
	}
	if shouldUseGoTemplate(m) {
		if thinking, ok := legacyThinking[m.templateDigest]; ok {
			return thinking.Clone()
		}
	}
	return nil
}

// genericThinking excludes Harmony and legacy Go-template paths from new fallback
// rules. Native Jinja templates can declare their own exact named controls.
func (m *Model) genericThinking(capabilities []model.Capability) *model.Thinking {
	if m == nil || shouldUseHarmony(m) || (m.Config.Renderer == "" && usesOllamaRenderedChat(m)) {
		return nil
	}
	return m.thinkingWithCapabilities(capabilities)
}

// lookupThinking lets compatibility middleware preserve named efforts only for
// local renderers or declared native-template controls. Other models retain the
// existing protocol conversions.
func (s *Server) lookupThinking(name string) *model.Thinking {
	return s.resolveChatThinking(nil, name)
}

// Named efforts require knowing the selected model during protocol
// conversion. Carry that descriptor only as far as this request's handler.
const chatSelectionKey = "wildllama.chatSelection"

type chatSelection struct {
	name     model.Name
	model    *Model
	caps     []model.Capability
	thinking *model.Thinking
}

func (s *Server) chatAdapter(adapter func(...middleware.ThinkingLookup) gin.HandlerFunc) gin.HandlerFunc {
	return func(c *gin.Context) {
		adapter(func(name string) *model.Thinking {
			return s.resolveChatThinking(c, name)
		})(c)
	}
}

func (s *Server) resolveChatThinking(c *gin.Context, name string) *model.Thinking {
	ref, err := parseAndValidateModelRef(name)
	if err != nil || ref.Source == modelSourceCloud {
		return nil
	}
	// Use the same verified tag and default runner selection as ChatHandler.
	// Loading the entire model descriptor again can reopen every GGUF shard.
	m, err := s.getExistingModelForRunner(ref.Name.String(), "")
	if err != nil {
		return nil
	}
	if c == nil || m.Config.RemoteHost != "" || m.ManifestDigest == "" || m.ManifestDigest != m.Digest || manifest.IsDigestReferenceName(ref.Name) {
		return m.genericThinking(nil)
	}
	caps := m.Capabilities()
	controls := m.genericThinking(caps)
	c.Set(chatSelectionKey, &chatSelection{ref.Name, m, caps, controls})
	return controls.Clone()
}

func (s *Server) chatModel(c *gin.Context, name model.Name, runner string) (*Model, *chatSelection, error) {
	if cached, ok := c.Get(chatSelectionKey); ok {
		c.Set(chatSelectionKey, nil)
		picked, _ := cached.(*chatSelection)
		// A pull or profile edit may have replaced the tag while parsing a
		// large history. Recheck it without reopening every layer or shard.
		if runner == "" && picked != nil && picked.name == name && picked.model.matchesVerifiedTag(model.ParseName(picked.model.Name)) {
			return picked.model, picked, nil
		}
	}
	m, err := s.getExistingModelForRunner(name.String(), runner)
	return m, nil, err
}
