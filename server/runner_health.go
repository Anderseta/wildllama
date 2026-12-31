package server

import (
	"context"
	"sync"

	"github.com/ollama/ollama/llm"
)

// A burst of requests for one resident model needs only one concurrent
// HTTP health check. Never cache a completed reply. The caller still checks
// placement, profile and expiration under refMu before reserving its slot.
type runnerHealth struct {
	mu      sync.Mutex
	active  bool
	waiters *healthResult
}

type healthResult struct {
	done      chan struct{}
	healthy   bool
	cancelled bool
}

func (p *runnerHealth) check(ctx context.Context, child llm.LlamaServer) bool {
	for ctx.Err() == nil {
		p.mu.Lock()
		if !p.active {
			p.active = true
			p.mu.Unlock()

			ok := child.Ping(ctx) == nil
			p.mu.Lock()
			if w := p.waiters; w != nil {
				w.healthy, w.cancelled = ok, ctx.Err() != nil
				p.waiters = nil
				close(w.done)
			}
			p.active = false
			p.mu.Unlock()
			return ok
		}
		// Uncontended probes need neither an extra goroutine nor a channel.
		if p.waiters == nil {
			p.waiters = &healthResult{done: make(chan struct{})}
		}
		w := p.waiters
		p.mu.Unlock()
		select {
		case <-ctx.Done():
			return false
		case <-w.done:
			// Cancellation of the first caller says nothing about the child.
			// Elect a new caller using its own remaining deadline.
			if !w.cancelled {
				return w.healthy
			}
		}
	}
	return false
}
