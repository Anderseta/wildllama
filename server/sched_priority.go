package server

import (
	"context"
	"os"
	"slices"
	"time"

	"github.com/ollama/ollama/api"
)

const (
	pendingInteractiveBurst  = 4
	pendingAgingTime         = 30 * time.Second
	pendingGroupingOvertakes = 1
)

// Only the pending scheduler goroutine owns this bounded reorder window. Native
// loading is not preempted and each request retains its own context/result pair.
type pendingModelQueue struct {
	requests []*LlmRequest
	// When a prefix is retired the active slice slides forward. Keep a
	// zero-length view of its allocation for reuse at the next refill.
	front            []*LlmRequest
	backgroundCount  int
	interactiveBurst int
	groupedOvertakes int
	previous         pendingModelAffinity
}

// The queue may sleep indefinitely. Keep only the placement inputs needed to
// group the next request, not the previous HTTP context, channels or model.
type pendingModelAffinity struct {
	key, runner, draftPath                              string
	adapterPaths, projectorPaths, draftShardPaths       []string
	profileDraft                                        *profileDraftBinding
	loopAdapter                                         os.FileInfo
	options                                             api.Runner
	numCtxAuto, numBatchAuto, useMMapAuto, contextShift bool
	disableJinja                                        bool
}

func modelAffinity(req *LlmRequest) pendingModelAffinity {
	m := req.model
	if m == nil {
		return pendingModelAffinity{}
	}
	var draft *profileDraftBinding
	if m.profileDraft != nil {
		// Only the sidecar identity belongs here. The binding's base would
		// keep the full previous model alive after it was unloaded.
		snapshot := *m.profileDraft
		snapshot.base = nil
		draft = &snapshot
	}
	return pendingModelAffinity{
		key: req.routingKey(), runner: m.Runner, draftPath: m.DraftPath, profileDraft: draft,
		loopAdapter:  req.loopAdapter,
		adapterPaths: m.AdapterPaths, projectorPaths: m.ProjectorPaths, draftShardPaths: m.DraftShardPaths,
		options: req.opts.Runner, numCtxAuto: req.numCtxAuto, numBatchAuto: req.numBatchAuto,
		useMMapAuto: req.useMMapAuto, contextShift: req.contextShift, disableJinja: req.disableJinja,
	}
}

// Channel slots alone are insufficient once requests have entered the reorder
// window. Count both locations against the original configured queue bound.
func (s *Scheduler) reservePendingSlot(req *LlmRequest) bool {
	limit := int64(cap(s.pendingReqCh))
	if limit == 0 {
		return true
	} // preserve an unbuffered scheduler's handoff
	for {
		count := s.pendingOwned.Load()
		if count >= limit {
			return false
		}
		if s.pendingOwned.CompareAndSwap(count, count+1) {
			req.queueOwned.Store(true)
			return true
		}
	}
}

func (s *Scheduler) releasePendingSlot(req *LlmRequest) {
	if req == nil {
		return
	}
	if req.queueOwned.CompareAndSwap(true, false) {
		s.pendingOwned.Add(-1)
	}
}

func (s *Scheduler) rejectPendingRequest(req *LlmRequest, err error) {
	if req == nil {
		return
	}
	s.releasePendingSlot(req)
	if req.ctx.Err() != nil {
		return
	} // the original caller already owns cancellation
	select {
	case req.errCh <- err:
	default:
	}
}

func (s *Scheduler) discardPendingQueue(queue *pendingModelQueue) {
	s.admissionMu.Lock()
	defer s.admissionMu.Unlock()
	s.pendingWindow = nil
	for _, req := range queue.requests {
		s.rejectPendingRequest(req, context.Canceled)
	}
	queue.requests = nil
	queue.front = nil
	queue.backgroundCount = 0
	s.pendingBacklog.Store(0)
	// The listener/request contexts shut down with the scheduler. Release any
	// arrivals already accepted while the active request was being cancelled.
	for {
		select {
		case req, open := <-s.pendingReqCh:
			if !open {
				return
			}
			s.rejectPendingRequest(req, context.Canceled)
		default:
			return
		}
	}
}

// Between selections the scheduler is working on the selected request.
// Admission may then compact the backlog under admissionMu. It never
// competes with a blocked receiver, puts live requests back on the channel
// or changes the queue's scheduling history.
func (s *Scheduler) reclaimPendingSlotLocked(req *LlmRequest) bool {
	if s.pendingWindow == nil {
		return false
	}
	if !s.collectPending(s.pendingWindow) {
		return false
	}
	return s.reservePendingSlot(req)
}

// Called by the sole queue owner. Drain only a snapshot of arrivals so a
// busy producer cannot indefinitely postpone scheduling.
func (s *Scheduler) collectPending(queue *pendingModelQueue) bool {
	for range len(s.pendingReqCh) {
		select {
		case req, open := <-s.pendingReqCh:
			if !open {
				return false
			}
			queue.add(req, time.Time{})
		default:
		}
	}
	kept := 0
	for i, req := range queue.requests {
		if req.ctx.Err() != nil {
			s.releasePendingSlot(req)
			if req.background {
				queue.backgroundCount--
			}
			continue
		}
		// Most passes have no cancellations. Avoid rewriting the live prefix.
		if i != kept {
			queue.requests[kept] = req
		}
		kept++
	}
	clear(queue.requests[kept:])
	queue.requests = queue.requests[:kept]
	s.pendingBacklog.Store(int64(kept))
	return true
}

func (s *Scheduler) nextPendingRequest(ctx context.Context, queue *pendingModelQueue) *LlmRequest {
	s.admissionMu.Lock()
	s.pendingWindow = nil
	s.admissionMu.Unlock()
	for {
		if ctx.Err() != nil {
			return nil
		}
		if len(queue.requests) == 0 {
			select {
			case <-ctx.Done():
				return nil
			case req, open := <-s.pendingReqCh:
				if !open {
					return nil
				}
				queue.add(req, time.Time{})
			case <-s.unloadedCh:
				continue
			}
		}
		if !s.collectPending(queue) {
			return nil
		}
		if len(queue.requests) == 0 {
			continue
		}
		pending := queue.take(time.Now(), s.loadedSnapshot.Load())
		s.pendingBacklog.Store(int64(len(queue.requests)))
		s.releasePendingSlot(pending)
		s.admissionMu.Lock()
		s.pendingWindow = queue
		s.admissionMu.Unlock()
		return pending
	}
}

func (queue *pendingModelQueue) add(req *LlmRequest, now time.Time) {
	if req.queuedAt.IsZero() {
		if now.IsZero() {
			now = time.Now()
		}
		req.queuedAt = now
	}
	if req.background {
		queue.backgroundCount++
	}
	if queue.front != nil && (len(queue.requests) == 0 || len(queue.requests) == cap(queue.requests)) {
		// Recover space in one move. Clear the obsolete tail even if the
		// source and destination overlap.
		n := len(queue.requests)
		if n > 0 {
			copy(queue.front[:n], queue.requests)
			clear(queue.front[max(n, cap(queue.front)-n):cap(queue.front)])
		}
		queue.requests = queue.front[:n]
		queue.front = nil
	}
	queue.requests = append(queue.requests, req)
}

func (queue *pendingModelQueue) priorityHead(now time.Time) int {
	// Bursts waiting for one model usually have a single priority. Don't scan
	// the entire remaining queue for an absent class on every dispatch.
	if queue.backgroundCount == 0 || queue.backgroundCount == len(queue.requests) {
		return 0
	}
	headBackground := queue.requests[0].background
	if !headBackground && queue.interactiveBurst == 0 || headBackground &&
		(queue.interactiveBurst >= pendingInteractiveBurst || queue.interactiveBurst > 0 && now.Sub(queue.requests[0].queuedAt) >= pendingAgingTime) {
		return 0
	}
	for i := 1; i < len(queue.requests); i++ {
		if queue.requests[i].background == headBackground {
			continue
		}
		interactive, background := 0, i
		if headBackground {
			interactive, background = i, 0
		}
		if queue.interactiveBurst >= pendingInteractiveBurst || queue.interactiveBurst > 0 && now.Sub(queue.requests[background].queuedAt) >= pendingAgingTime {
			return background
		}
		return interactive
	}
	return 0
}

func (queue *pendingModelQueue) take(now time.Time, resident *loadedRunnerSnapshot) *LlmRequest {
	selected := queue.priorityHead(now)
	oldest := queue.requests[selected]
	// At most one compatible request can pass the oldest same-priority item,
	// only while the previous model is still resident and the oldest is fresh.
	// A queued configuration change for that same model is an ordering fence.
	// If the oldest already has that key, it wins regardless of its options.
	// The actual runner still checks the selected request before reuse.
	if selected+1 < len(queue.requests) && queue.previous.key != "" && queue.groupedOvertakes < pendingGroupingOvertakes &&
		oldest.routingKey() != queue.previous.key && now.Sub(oldest.queuedAt) < pendingAgingTime && resident != nil && resident.byKey[queue.previous.key] != nil {
		for i := selected + 1; i < len(queue.requests); i++ {
			candidate := queue.requests[i]
			if candidate.background != oldest.background {
				continue
			}
			if candidate.routingKey() == queue.previous.key {
				if queue.previous.compatibleOptions(candidate) {
					selected = i
				}
				break
			}
		}
	}
	if queue.requests[selected] != oldest {
		queue.groupedOvertakes++
	} else {
		queue.groupedOvertakes = 0
	}
	req := queue.requests[selected]
	// Preserve order on both sides of an overtaking request. The common
	// FIFO case retires a pointer without moving the remaining backlog.
	if selected < len(queue.requests)/2 {
		if queue.front == nil {
			queue.front = queue.requests[:0]
		}
		if selected != 0 {
			copy(queue.requests[1:selected+1], queue.requests[:selected])
		}
		queue.requests[0] = nil
		queue.requests = queue.requests[1:]
	} else {
		last := len(queue.requests) - 1
		copy(queue.requests[selected:], queue.requests[selected+1:])
		queue.requests[last] = nil
		queue.requests = queue.requests[:last]
	}
	if req.background {
		queue.backgroundCount--
		queue.interactiveBurst = 0
	} else {
		queue.interactiveBurst = min(pendingInteractiveBurst, queue.interactiveBurst+1)
	}
	return req
}

func (first *pendingModelAffinity) compatibleOptions(next *LlmRequest) bool {
	return first.contextShift == next.contextShift &&
		first.disableJinja == next.disableJinja &&
		first.runner == next.model.Runner &&
		slices.Equal(first.adapterPaths, next.model.AdapterPaths) &&
		slices.Equal(first.projectorPaths, next.model.ProjectorPaths) &&
		first.draftPath == next.model.DraftPath &&
		slices.Equal(first.draftShardPaths, next.model.DraftShardPaths) &&
		sameProfileDraft(first.profileDraft, next.model.profileDraft) &&
		sameLoopAdapter(first.loopAdapter, next.loopAdapter) &&
		next.canReuseSettings(first.options, 0, first.numCtxAuto, first.numBatchAuto, first.useMMapAuto)
}
