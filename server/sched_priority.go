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
	requests         []*LlmRequest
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
		key: schedulerModelKey(m), runner: m.Runner, draftPath: m.DraftPath, profileDraft: draft,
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
			queue.add(req, time.Now())
		default:
		}
	}
	kept := queue.requests[:0]
	for _, req := range queue.requests {
		if req.ctx.Err() != nil {
			s.releasePendingSlot(req)
		} else {
			kept = append(kept, req)
		}
	}
	clear(queue.requests[len(kept):])
	queue.requests = kept
	s.pendingBacklog.Store(int64(len(kept)))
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
				queue.add(req, time.Now())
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
		req.queuedAt = now
	}
	queue.requests = append(queue.requests, req)
}

func (queue *pendingModelQueue) take(now time.Time, resident *loadedRunnerSnapshot) *LlmRequest {
	interactive, background, agedBackground := -1, -1, false
	for i, req := range queue.requests {
		if req.background {
			if background < 0 {
				background = i
				agedBackground = now.Sub(req.queuedAt) >= pendingAgingTime
			}
		} else if interactive < 0 {
			interactive = i
		}
		if background >= 0 && interactive >= 0 {
			break
		}
	}
	selected := interactive
	if background >= 0 && (interactive < 0 || queue.interactiveBurst >= pendingInteractiveBurst || agedBackground && queue.interactiveBurst > 0) {
		selected = background
	}
	oldest := queue.requests[selected]
	// At most one compatible request can pass the oldest same-priority item,
	// only while the previous model is still resident and the oldest is fresh.
	// A queued configuration change for that same model is an ordering fence.
	if queue.previous.key != "" && queue.groupedOvertakes < pendingGroupingOvertakes && now.Sub(oldest.queuedAt) < pendingAgingTime && resident != nil && resident.byKey[queue.previous.key] != nil {
		for i := selected; i < len(queue.requests); i++ {
			candidate := queue.requests[i]
			if candidate.background != oldest.background {
				continue
			}
			if schedulerModelKey(candidate.model) == queue.previous.key {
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
	copy(queue.requests[selected:], queue.requests[selected+1:])
	queue.requests[len(queue.requests)-1] = nil
	queue.requests = queue.requests[:len(queue.requests)-1]
	if req.background {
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
