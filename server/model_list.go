package server

import (
	"cmp"
	"context"
	"log/slog"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// listModels builds /api/tags from the manifests and the per-blob metadata
// files, extracting for any blob that has none yet. Manifest lists contribute
// one row for the locally preferred child.
func listModels(ctx context.Context) ([]api.ListModelResponse, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	manifests, err := manifest.ManifestsContext(ctx, true)
	if err != nil {
		return nil, err
	}

	models := make([]api.ListModelResponse, 0, len(manifests))
	for name, mf := range manifests {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// Suppress showing the downgrade guard tag
		if name.EqualFold(model.ParseName(manifest.RunnerLlamaCPP + ":" + mf.Digest())) {
			continue
		}

		row, err := describeModelRow(name, mf)
		if err != nil {
			slog.Warn("failed to describe model", "model", name.String(), "error", err)
			continue
		}
		models = append(models, row)
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	sortListModelResponses(models)
	return models, nil
}

// Enumeration has already read and verified the selected child's manifest.
// Its file info describes the named parent and its selected digest the child.
func describeModelRow(name model.Name, mf *manifest.Manifest) (api.ListModelResponse, error) {
	m, err := loadManifestModel(name, mf, true)
	var cfg model.ConfigV2
	if err == nil {
		cfg = m.Config
	} else {
		// Even if a template or another layer is broken, keep the model
		// visible so the user can repair or remove it.
		slog.Warn("could not load model to describe it", "model", name.String(), "error", err)
		cfg, err = readModelListConfig(mf)
		if err != nil {
			// Preserve the identity and size for removal, without advertising
			// capabilities or partial metadata from a damaged config.
			cfg = model.ConfigV2{}
			m = nil
		}
	}
	runner := mf.SelectedRunner()
	if runner == "" {
		runner, _ = manifest.MetadataForConfig(cfg)
	}
	runner, err = normalizeRunner(runner)
	if err != nil {
		return api.ListModelResponse{}, err
	}
	return describeModelFromManifest(name, mf, runner, m, cfg), nil
}

// describeModelFromManifest describes one manifest, enriching the row from
// the loaded model when one is available. Capabilities come from the same
// Model.Capabilities() the inference path uses, so the two cannot drift.
func describeModelFromManifest(name model.Name, mf *manifest.Manifest, runner string, m *Model, cfg model.ConfigV2) api.ListModelResponse {
	var modified time.Time
	if fi := mf.FileInfo(); fi != nil {
		modified = fi.ModTime()
	}

	displayName := name.DisplayShortest()
	origin := manifest.ReadModelOrigin(name)
	summary := api.ListModelResponse{
		Source:       origin.Source,
		DownloadedAt: origin.DownloadedAt,
		Model:        displayName,
		Name:         displayName,
		RemoteModel:  cfg.RemoteModel,
		RemoteHost:   cfg.RemoteHost,
		Size:         mf.Size(),
		Digest:       strings.TrimPrefix(mf.SelectedDigest(), "sha256:"),
		ModifiedAt:   modified,
		Details:      modelDetailsFor(m, cfg, runner),
	}

	// A model that will not load is the one a user most needs to see, in
	// order to remove it. Report what the manifest says.
	if m == nil {
		return summary
	}
	summary.Capabilities = m.publicCapabilities()
	return summary
}

// Keep /api/tags and /api/show in sync, including older GGUF manifests
// without dimension fields. These describe the model, not the live slot.
func modelDetailsFor(m *Model, cfg model.ConfigV2, runner string) api.ModelDetails {
	details := api.ModelDetails{
		Format:            cfg.ModelFormat,
		Family:            cfg.ModelFamily,
		Families:          append([]string(nil), cfg.ModelFamilies...),
		ParameterSize:     cfg.ModelType,
		QuantizationLevel: cfg.FileType,
		ContextLength:     max(0, cfg.ContextLen),
		EmbeddingLength:   max(0, cfg.EmbedLen),
		Runner:            runner,
	}
	if m == nil {
		return details
	}
	details.ParentModel = m.ParentModel
	if m.ModelPath != "" && m.isGGUF() {
		if arch := m.metadata.String("general.architecture"); arch != "" {
			if details.Family == "" {
				details.Family = arch
			}
			if len(details.Families) == 0 {
				details.Families = []string{details.Family}
			}
			if details.Format == "" {
				details.Format = manifest.FormatGGUF
			}
		}
		if n := m.metadata.Int("context_length"); details.ContextLength == 0 && n > 0 && n <= math.MaxInt {
			details.ContextLength = int(n)
		}
		if n := m.metadata.Int("embedding_length"); details.EmbeddingLength == 0 && n > 0 && n <= math.MaxInt {
			details.EmbeddingLength = int(n)
		}
		// Zero is a real file type (F32). Do not turn an invalid value
		// into zero or narrow an oversized integer to a different format.
		if value, ok := m.metadata.number("general.file_type"); ok && isUnknownQuantization(details.QuantizationLevel) {
			if n, err := value.Int64(); err == nil && n >= 0 && n <= math.MaxUint32 {
				if fileType := gguf.FileType(n).String(); !isUnknownQuantization(fileType) {
					details.QuantizationLevel = fileType
				}
			}
		}
	}
	return details
}

func readModelListConfig(mf *manifest.Manifest) (model.ConfigV2, error) {
	var cfg model.ConfigV2
	if mf == nil || mf.Config.Digest == "" {
		return cfg, nil
	}

	return mf.ModelConfig()
}

func isUnknownQuantization(quantization string) bool {
	return quantization == "" || quantization == "unknown"
}

func sortListModelResponses(models []api.ListModelResponse) {
	slices.SortStableFunc(models, func(i, j api.ListModelResponse) int {
		// Preserve the existing /api/tags order: most recently modified first.
		if c := j.ModifiedAt.Compare(i.ModifiedAt); c != 0 {
			return c
		}
		// Rows that share an mtime (manifest-list children under one parent,
		// models created within the same instant) would otherwise follow map
		// iteration order; tie-break so row order is deterministic.
		if c := cmp.Compare(i.Name, j.Name); c != 0 {
			return c
		}
		return cmp.Compare(i.Digest, j.Digest)
	})
}
