package server

import "context"

type cacheLifetimeKey struct{}

// Revalidation outlives the individual request, but must stop with its server.
// Use the listener's context directly so we don't retain request-local data.
func cacheRefreshContext(ctx context.Context) context.Context {
	if ctx == nil {
		return context.Background()
	}
	if owner, ok := ctx.Value(cacheLifetimeKey{}).(context.Context); ok {
		return owner
	}
	return context.WithoutCancel(ctx)
}

type modelCaches struct {
	recommendations *modelRecommendationsCache
	show            *modelShowCache
}

func newModelCaches() *modelCaches {
	return &modelCaches{
		recommendations: newModelRecommendationsCache(),
		show:            newModelShowCache(),
	}
}

func (c *modelCaches) Start(ctx context.Context) {
	if c == nil {
		return
	}
	if c.recommendations != nil {
		c.recommendations.Start(ctx)
	}
	if c.show != nil {
		c.show.Start(ctx)
	}
}
