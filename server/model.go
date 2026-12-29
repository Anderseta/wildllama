package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/types/model"
)

type modelLayer struct {
	manifest.Layer
	GGUF           *gguf.Metadata
	parameterCount uint64
	splitFile      string
	splitLayers    []manifest.Layer
}

var errCreateSourceOrigin = errors.New("local model has a different or unknown origin")

// Both regular creates and offline LoRA overlays must resolve the same
// downloaded weights, including registry aliases stored without a host.
func localCreateSource(name model.Name) (*manifest.Manifest, error) {
	m, err := manifest.ParseNamedManifest(name)
	local := name.LocalName()
	if errors.Is(err, os.ErrNotExist) && !local.EqualFold(name) {
		// Pulls store the model under its host-free name. Reuse it only
		// when its recorded registry agrees with the requested base.
		cached, localErr := manifest.ParseNamedManifest(local)
		switch {
		case localErr == nil:
			if !matchesModelSource(name, local) {
				return nil, fmt.Errorf("%w for %s; select the local base or pull the requested registry explicitly", errCreateSourceOrigin, local.DisplayShortest())
			}
			m, err = cached, nil
		case !errors.Is(localErr, os.ErrNotExist):
			return nil, localErr
		}
	}
	return m, err
}

func createSource(ctx context.Context, name model.Name, fn func(api.ProgressResponse)) (*manifest.Manifest, error) {
	m, err := localCreateSource(name)
	if errors.Is(err, os.ErrNotExist) {
		if err := PullModel(ctx, name.String(), "", &registryOptions{}, func(progress api.ProgressResponse) {
			if progress.Status != "success" {
				fn(progress)
			}
		}); err != nil {
			return nil, err
		}

		return localCreateSource(name)
	}
	return m, err
}

func parseFromModel(parent model.Name, m *manifest.Manifest) ([]*modelLayer, model.ConfigV2, error) {
	name := m.Name()
	var config model.ConfigV2
	if m.Config.Digest == "" {
		return nil, config, fmt.Errorf("model %s is missing its config", name.DisplayShortest())
	}
	if err := m.Config.DecodeJSON(&config); err != nil {
		return nil, config, fmt.Errorf("decode config for %s: %w", name.DisplayShortest(), err)
	}

	var layers []*modelLayer
	for _, srcLayer := range m.Layers {
		from := srcLayer.From
		if parent != (model.Name{}) {
			from = parent.DisplayShortest()
		}
		layer, err := manifest.NewLayerFromLayer(srcLayer.Digest, srcLayer.MediaType, from)
		if err != nil {
			return nil, config, err
		}
		layer.Name = srcLayer.Name

		switch layer.MediaType {
		case "application/vnd.ollama.image.model",
			"application/vnd.ollama.image.projector",
			manifest.MediaTypeImageAdapter,
			manifest.MediaTypeImageDraft:
			blobpath, err := manifest.BlobsPath(layer.Digest)
			if err != nil {
				return nil, config, err
			}

			metadata, err := llm.LoadImportHeader(blobpath)
			if err != nil {
				return nil, config, err
			}

			layers = append(layers, &modelLayer{
				Layer:          layer,
				GGUF:           metadata,
				parameterCount: metadata.ParameterCount(),
			})
		default:
			layers = append(layers, &modelLayer{Layer: layer})
		}
	}

	layers, err := groupManifestSplitGGUFLayers(layers)
	return layers, config, err
}

func detectChatTemplate(layers []*modelLayer) ([]*modelLayer, error) {
	for _, layer := range layers {
		if layer.GGUF == nil || layer.MediaType != manifest.MediaTypeImageModel {
			continue
		}
		chatTemplate := layer.GGUF.ChatTemplate()
		if chatTemplate == "" {
			continue
		}

		t, err := template.Named(chatTemplate)
		if err != nil {
			slog.Debug("template detection", "error", err, "template", chatTemplate)
			return layers, nil
		}

		templateLayer, err := manifest.NewLayer(t.Reader(), "application/vnd.ollama.image.template")
		if err != nil {
			return nil, err
		}
		templateLayer.Status = fmt.Sprintf("using autodetected template %s", t.Name)
		layers = append(layers, &modelLayer{Layer: templateLayer})

		if t.Parameters != nil {
			var b bytes.Buffer
			if err := json.NewEncoder(&b).Encode(t.Parameters); err != nil {
				return nil, err
			}

			paramsLayer, err := manifest.NewLayer(&b, "application/vnd.ollama.image.params")
			if err != nil {
				return nil, err
			}
			layers = append(layers, &modelLayer{Layer: paramsLayer})
		}
		return layers, nil
	}

	return layers, nil
}
