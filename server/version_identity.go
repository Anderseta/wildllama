package server

import (
	"cmp"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/version"
)

// Only clients that request a specific local manifest get these headers.
// Check the selected child of a manifest list, as /api/tags does, on the
// same Model instance that is passed to the scheduler.
const expectedDigestHeader = "X-Wildllama-Expected-Digest"

// A list can contain two variants sharing base weights but using different
// adapters. Bind runtime state and client receipts to the same selected child.
func (m *Model) selectedDigest() string {
	return cmp.Or(m.ManifestDigest, m.Digest)
}

// The parent digest of a list is insufficient to identify its selected child.
func (m *Model) matchesVerifiedTag(name model.Name) bool {
	return m.ManifestDigest != "" && m.ManifestDigest == m.Digest && manifest.VerifiedNamedCopy(name, m.Digest)
}

func (s *Server) profileDigest(n model.Name, runner string) string {
	if s.sched != nil && !manifest.IsDigestReferenceName(n) {
		for _, loaded := range s.sched.loadedModelsForName(n, runner) {
			if loaded.matchesVerifiedTag(model.ParseName(loaded.Name)) {
				return loaded.Digest
			}
		}
	}
	if mf, err := existingManifestForRunner(n, runner); err == nil {
		return strings.TrimPrefix(mf.SelectedDigest(), "sha256:")
	}
	return ""
}

func checkInferenceModelIdentity(c *gin.Context, m *Model) bool {
	want := c.Request.Header.Values(expectedDigestHeader)
	if len(want) == 0 {
		return true
	}
	if m != nil && m.Config.RemoteHost == "" && len(want) == 1 {
		digest := m.selectedDigest()
		if digest != "" && manifest.SameDigest(want[0], digest) {
			c.Header("X-Wildllama-Model-Digest", strings.TrimPrefix(digest, "sha256:"))
			c.Header("X-Wildllama-Version", version.Version)
			return true
		}
	}
	inferenceError(c, http.StatusPreconditionFailed, "model_changed", "requested local model digest is no longer available")
	return false
}

// A fresh identity/digest probe lets clients reuse a confirmed profile without
// enumerating every model or rediscovering the listener PID on every message.
// The optional model lookup reads metadata only; it never starts a runner.
func (s *Server) versionHandler(c *gin.Context) {
	s.identityOnce.Do(func() { s.instanceID = uuid.NewString() })
	protocol := s.protocolCapabilities()
	protocol["instance_id"] = s.instanceID
	protocol["features"].(gin.H)["profile_identity"] = true
	requested := c.Query("model")
	if header := c.GetHeader("X-Wildllama-Profile-Model"); header != "" {
		requested = header
	}
	if requested != "" || c.Request.URL.Query().Has("model") {
		check := gin.H{"model": requested}
		// Use the same local name and manifest-list child as inference.
		// The platform default may be a different runner with other adapters.
		runner, runnerErr := normalizeRunner(c.Query("runner"))
		if len(requested) > 1024 {
			check["error"] = "invalid_model"
		} else if runnerErr != nil {
			check["error"] = "invalid_runner"
		} else if ref, err := parseAndValidateModelRef(requested); err != nil || !ref.Name.IsFullyQualified() {
			check["error"] = "invalid_model"
		} else if ref.Source == modelSourceCloud {
			check["error"] = "model_unavailable"
		} else if digest := s.profileDigest(ref.Name, runner); digest != "" {
			check["digest"] = digest
		} else {
			check["error"] = "model_unavailable"
		}
		protocol["profile_check"] = check
	}
	c.JSON(http.StatusOK, gin.H{"version": version.Version, "capabilities": []string{"runner_env", "num_ubatch", "embedding_batch", "embedding_model_digest", "gpu_exclusive", "gpu_vram_limit_mib", "gpu_diagnostics", "live_activity", "moe_runtime", "kv_cache_initial_tokens", "kv_cache_reset", "reasoning_budget", "huggingface_catalog", "download_cleanup", "model_disk_headroom"}, "wildllama": protocol})
}
