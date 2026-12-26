package server

import (
	"context"
	"errors"
	"strings"
	"sync"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

// Registry and local aliases publish to one manifest. Allow concurrent blob
// transfers across different destinations, but never replace another active
// writer's pin, manifest or origin at the same destination.
var modelWrites sync.Map // lowercase local model name -> chan struct{}
var errModelWriteBusy = errors.New("model update already in progress for this destination")

type createTargetKey struct{}

// A qualified source can resolve to a host-free local name only if that
// registry actually supplied the model. Plain local names remain unambiguous.
func matchesModelSource(requested, found model.Name) bool {
	if manifest.SameLogicalName(requested, found) {
		return true
	}
	if !requested.LocalName().EqualFold(found) {
		return false
	}
	origin := manifest.ModelOrigin(found)
	if origin == "" {
		return false
	}
	source := model.ParseName(origin)
	return source.EqualFold(requested) || (isHuggingFaceName(source) && isHuggingFaceName(requested) && source.LocalName().EqualFold(found))
}

func modelWriteKey(n model.Name) string {
	return strings.ToLower(n.LocalName().String())
}

func reserveModelTarget(n model.Name) (release func(), wait <-chan struct{}) {
	key := modelWriteKey(n)
	done := make(chan struct{})
	if existing, loaded := modelWrites.LoadOrStore(key, done); loaded {
		return nil, existing.(chan struct{})
	}
	return func() {
		modelWrites.Delete(key)
		close(done)
	}, nil
}

func acquirePullTarget(ctx context.Context, n model.Name, fn func(api.ProgressResponse)) (func(), error) {
	parent, nested := ctx.Value(createTargetKey{}).(string)
	if nested && parent == modelWriteKey(n) {
		// Create can pull its own missing base while holding the destination.
		return func() {}, nil
	}
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		release, wait := reserveModelTarget(n)
		if release != nil {
			return release, nil
		}
		// Two creates may refer to one another. Never wait under a second key.
		if nested {
			return nil, errModelWriteBusy
		}
		if fn != nil {
			fn(api.ProgressResponse{Status: "waiting for current model update"})
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-wait:
		}
	}
}
