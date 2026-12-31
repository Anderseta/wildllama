package server

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"testing/synctest"
)

type schedulerHealthChild struct {
	mockLlm
	wait  chan struct{}
	calls atomic.Int32
}

func (r *schedulerHealthChild) Ping(ctx context.Context) error {
	r.calls.Add(1)
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-r.wait:
		return r.pingResp
	}
}

func TestSchedulerOverlappingHealth(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		_, runner, req := acquireTestRunner(t)
		child := &schedulerHealthChild{wait: make(chan struct{})}
		runner.llama = child
		results := make(chan bool, 32)
		for range cap(results) {
			go func() { results <- runner.needsReload(t.Context(), req) }()
		}
		synctest.Wait()
		close(child.wait)
		for range cap(results) {
			if <-results {
				t.Fatal("reloaded healthy model")
			}
		}
		calls := child.calls.Load()
		t.Logf("32 simultaneous lookups, %d health probes", calls)
		if calls != 1 {
			t.Errorf("health probes = %d, want one", calls)
		}
		child.pingResp = errors.New("runner died")
		if !runner.needsReload(t.Context(), req) || child.calls.Load() != calls+1 {
			t.Fatal("a completed result must never mask a subsequent failure")
		}
	})
}

func TestSchedulerSharedHealthCancellation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		_, runner, req := acquireTestRunner(t)
		child := &schedulerHealthChild{wait: make(chan struct{})}
		runner.llama = child
		check := func(ctx context.Context) chan bool {
			out := make(chan bool, 1)
			go func() { out <- runner.needsReload(ctx, req) }()
			synctest.Wait()
			return out
		}
		lead, cancel := context.WithCancel(t.Context())
		defer cancel()
		leader := check(lead)
		follower, stop := context.WithCancel(t.Context())
		defer stop()
		wait := check(follower)
		first, second := check(t.Context()), check(t.Context())
		stop()
		if !<-wait || child.calls.Load() != 1 {
			t.Fatal("cancelling a waiter affected the in-flight check")
		}
		cancel()
		if !<-leader {
			t.Fatal("cancelled leader reused a runner")
		}
		synctest.Wait()
		close(child.wait)
		if <-first || <-second || child.calls.Load() != 2 {
			t.Fatal("remaining callers must share a fresh probe")
		}
	})
}

func TestSchedulerSharedHealthRechecksReservation(t *testing.T) {
	for _, change := range []string{"expire", "failure", "profile"} {
		t.Run(change, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				_, runner, req := acquireTestRunner(t)
				child := &schedulerHealthChild{wait: make(chan struct{})}
				runner.llama = child
				out := make(chan bool, 2)
				for range cap(out) {
					go func() { out <- runner.needsReload(t.Context(), req) }()
				}
				synctest.Wait()
				runner.refMu.Lock()
				switch change {
				case "expire":
					runner.evicting = true
				case "failure":
					child.pingResp = errors.New("lost child")
				case "profile":
					runner.Options.NumThread++
				}
				runner.refMu.Unlock()
				close(child.wait)
				if !<-out || !<-out || child.calls.Load() != 1 {
					t.Fatal("invalid reservation after shared probe")
				}
			})
		})
	}
}
