package server

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/errtypes"
	"github.com/ollama/ollama/types/model"
)

func writeShowError(c *gin.Context, model string, err error) {
	var statusErr api.StatusError
	switch {
	case os.IsNotExist(err):
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", model)})
	case errors.Is(err, manifest.ErrNoCompatibleManifest):
		// Not found rather than bad request: the client's show-then-pull path
		// treats 404 as "fetch it", which is what a missing runner variant needs.
		c.JSON(http.StatusNotFound, gin.H{"error": err.Error()})
	case errors.As(err, &statusErr):
		c.JSON(statusErr.StatusCode, gin.H{"error": statusErr.ErrorMessage})
	case err.Error() == errtypes.InvalidModelNameErrMsg:
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
	default:
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
	}
}

func readBlobData(digest string) ([]byte, error) {
	blobPath, err := manifest.BlobsPath(digest)
	if err != nil {
		return nil, err
	}

	return os.ReadFile(blobPath)
}

func resolveShowManifestChild(child manifest.Manifest) (*manifest.Manifest, error) {
	resolved, ok, err := resolveLocalShowManifestChild(child)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, os.ErrNotExist
	}

	return resolved, nil
}

func resolveLocalShowManifestChild(child manifest.Manifest) (*manifest.Manifest, bool, error) {
	if child.MediaType == manifest.MediaTypeManifestList {
		return nil, false, errors.New("nested manifest lists are not supported")
	}

	return manifest.ResolveManifestReference(child)
}

func manifestSummariesForShow(variants []manifest.Manifest, selected *manifest.Manifest) ([]api.ManifestSummary, error) {
	summaries := make([]api.ManifestSummary, 0, len(variants))
	for _, child := range variants {
		runner, err := normalizeRunner(child.SelectedRunner())
		if err != nil {
			return nil, err
		}
		summaries = append(summaries, api.ManifestSummary{
			Digest:   "sha256:" + child.SelectedDigest(),
			Runner:   runner,
			Format:   child.Format,
			Selected: child.SelectedDigest() == selected.SelectedDigest() && child.SelectedRunner() == selected.SelectedRunner(),
		})
	}
	// Only report manifests when there is a real choice: a single-child list
	// behaves like a plain model, and show omits the runner rows for it.
	if len(summaries) < 2 {
		return nil, nil
	}

	return summaries, nil
}

func collectManifestLicenseText(children []manifest.Manifest) (string, error) {
	seen := make(map[string]struct{})
	var licenses []string

	for _, child := range children {
		for _, layer := range child.Layers {
			if layer.MediaType != manifest.MediaTypeImageLicense || layer.Digest == "" {
				continue
			}

			digest := layer.Digest
			if _, ok := seen[digest]; ok {
				continue
			}

			data, err := readBlobData(digest)
			if err != nil {
				return "", err
			}

			seen[digest] = struct{}{}
			licenses = append(licenses, string(data))
		}
	}

	return strings.Join(licenses, "\n"), nil
}

func GetAllManifestsInfo(req api.ShowRequest) (*api.ShowManifestsResponse, error) {
	return getAllManifestsInfo(context.Background(), req, false)
}

func getAllManifestsInfo(ctx context.Context, req api.ShowRequest, localOnly bool) (*api.ShowManifestsResponse, error) {
	runner, err := normalizeRunner(req.Runner)
	if err != nil {
		return nil, api.StatusError{
			StatusCode:   http.StatusBadRequest,
			ErrorMessage: err.Error(),
		}
	}
	req.Runner = runner
	if req.Runner != "" {
		return nil, api.StatusError{
			StatusCode:   http.StatusBadRequest,
			ErrorMessage: "runner cannot be used with all_manifests",
		}
	}

	name := model.ParseName(req.Model)
	if !name.IsValid() {
		return nil, model.Unqualified(name)
	}
	name, err = getExistingName(name)
	if err != nil {
		return nil, err
	}
	req.Model = name.String()

	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		return nil, err
	}

	variants, err := mf.LocalVariants()
	if err != nil {
		return nil, err
	}

	if mf.SelectedDigest() == mf.Digest() {
		resp, err := modelInfoForManifest(ctx, req, name, mf, nil)
		if err != nil {
			return nil, err
		}
		if localOnly && resp.RemoteHost != "" {
			return nil, os.ErrNotExist
		}

		return &api.ShowManifestsResponse{
			Manifests: []api.ShowManifest{{
				Runner:       mf.Runner,
				ShowResponse: *resp,
			}},
			License: resp.License,
		}, nil
	}

	// Filter before assembling summaries and licenses. A remote stub in a
	// mixed list must not hide an installed variant when cloud is disabled.
	if localOnly {
		local := variants[:0]
		for i := range variants {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			child := &variants[i]
			var cfg model.ConfigV2
			if child.Config.Digest != "" {
				if err := child.Config.DecodeJSON(&cfg); err != nil {
					return nil, err
				}
			}
			if cfg.RemoteHost == "" {
				local = append(local, *child)
			}
		}
		if len(local) == 0 {
			return nil, os.ErrNotExist
		}
		variants = local
	}
	resp := &api.ShowManifestsResponse{
		Manifests: make([]api.ShowManifest, 0, len(variants)),
	}
	for i := range variants {
		child := &variants[i]
		if child.SelectedRunner() == "" {
			return nil, fmt.Errorf("manifest list child %q is missing runner metadata", child.SelectedDigest())
		}
		runner, err := normalizeRunner(child.SelectedRunner())
		if err != nil {
			return nil, err
		}
		// Read this exact child. Selecting again by runner can return the
		// first child twice when the list contains two variants for one runner.
		childResp, err := modelInfoForManifest(ctx, req, name, child, variants)
		if err != nil {
			return nil, err
		}

		resp.Manifests = append(resp.Manifests, api.ShowManifest{
			Runner:       runner,
			ShowResponse: *childResp,
		})
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	resp.License, err = collectManifestLicenseText(variants)
	if err != nil {
		return nil, err
	}

	return resp, nil
}
