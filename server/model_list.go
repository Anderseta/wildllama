package server

import (
	"cmp"
	"context"
	"encoding/json"
	"log/slog"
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
			return api.ListModelResponse{}, err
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
		Details: api.ModelDetails{
			Format:            cfg.ModelFormat,
			Family:            cfg.ModelFamily,
			Families:          append([]string(nil), cfg.ModelFamilies...),
			ParameterSize:     cfg.ModelType,
			QuantizationLevel: cfg.FileType,
			ContextLength:     cfg.ContextLen,
			EmbeddingLength:   cfg.EmbedLen,
			Runner:            runner,
		},
	}

	// A model that will not load is the one a user most needs to see, in
	// order to remove it. Report what the manifest says.
	if m == nil {
		return summary
	}
	summary.Details.ParentModel = m.ParentModel
	summary.Capabilities = m.publicCapabilities()

	if m.ModelPath != "" && m.isGGUF() {
		if summary.Details.ContextLength == 0 {
			summary.Details.ContextLength = int(m.metadata.Int("context_length"))
		}
		if summary.Details.EmbeddingLength == 0 {
			summary.Details.EmbeddingLength = int(m.metadata.Int("embedding_length"))
		}
		if m.metadata.Valid("general.file_type") {
			fileType := gguf.FileType(m.metadata.Int("general.file_type")).String()
			if isUnknownQuantization(summary.Details.QuantizationLevel) && !isUnknownQuantization(fileType) {
				summary.Details.QuantizationLevel = fileType
			}
		}
	}

	return summary
}

func readModelListConfig(mf *manifest.Manifest) (model.ConfigV2, error) {
	var cfg model.ConfigV2
	if mf == nil || mf.Config.Digest == "" {
		return cfg, nil
	}

	f, err := mf.Config.Open()
	if err != nil {
		return cfg, err
	}
	defer f.Close()

	if err := json.NewDecoder(f).Decode(&cfg); err != nil {
		return cfg, err
	}

	return cfg, nil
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
