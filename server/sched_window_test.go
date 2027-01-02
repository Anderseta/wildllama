package server

import (
	"context"
	"math/rand/v2"
	"testing"
	"time"
)

func TestPendingWindowSlidingRefill(t *testing.T) {
	now := time.Unix(1000, 0)
	rng := rand.New(rand.NewPCG(123, 456))
	queue := &pendingModelQueue{}
	s := &Scheduler{}
	var live []*LlmRequest
	var cancel []context.CancelFunc
	burst := 0
	for step := range 3000 {
		switch {
		case len(live) == 0 || len(live) < 56 && rng.IntN(100) < 54:
			c, stop := context.WithCancel(t.Context())
			r := priorityFixture(c, "chat", rng.IntN(3) == 0, now)
			live = append(live, r)
			cancel = append(cancel, stop)
			queue.add(r, now)
		case rng.IntN(5) == 0:
			i := rng.IntN(len(cancel))
			cancel[i]()
			s.collectPending(queue)
			live = append(live[:i], live[i+1:]...)
			cancel = append(cancel[:i], cancel[i+1:]...)
		default:
			fg, bg := -1, -1
			for i, req := range live {
				if req.background && bg < 0 {
					bg = i
				}
				if !req.background && fg < 0 {
					fg = i
				}
			}
			i := fg
			if fg == -1 || bg >= 0 && (burst == pendingInteractiveBurst || burst > 0 && now.Sub(live[bg].queuedAt) >= pendingAgingTime) {
				i = bg
				burst = 0
			} else {
				burst = min(burst+1, pendingInteractiveBurst)
			}
			if queue.take(now, nil) != live[i] {
				t.Fatalf("step %d: priority changed", step)
			}
			cancel[i]()
			live = append(live[:i], live[i+1:]...)
			cancel = append(cancel[:i], cancel[i+1:]...)
		}
		now = now.Add(time.Second)
		if len(queue.requests) != len(live) {
			t.Fatalf("step %d: backlog %d, want %d", step, len(queue.requests), len(live))
		}
		for i, req := range live {
			if queue.requests[i] != req {
				t.Fatalf("step %d: position %d changed", step, i)
			}
		}
		all := queue.requests[:cap(queue.requests)]
		if queue.front != nil {
			all = queue.front[:cap(queue.front)]
		}
		for _, req := range all {
			if req != nil && req.ctx.Err() != nil {
				t.Fatalf("step %d: retained a retired request", step)
			}
		}
	}
	for _, stop := range cancel {
		stop()
	}
}
