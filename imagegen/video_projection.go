package imagegen

import (
	"encoding/binary"
	"math"
	"os/exec"
	"sync"
	"sync/atomic"
	"unsafe"
)

// See wildimage_h3_preview.h. One anonymous mapping, independent of recovery,
// with at most one outstanding request. No producer-side waiting or retries.
const projectionBytes = 2 << 20
const projectionHeader = 384

type VideoProjection struct {
	mu        sync.Mutex
	memory    wanReference
	requested bool
	prefix    int
}

type ProjectionStrip struct {
	Width  int    `json:"width"`
	Height int    `json:"height"`
	Frames int    `json:"frames"`
	Window int    `json:"window"`
	Step   int    `json:"step"`
	Steps  int    `json:"steps"`
	Start  int    `json:"start_frame"`
	End    int    `json:"end_frame"`
	RGB    []byte `json:"rgb"`
}

func NewVideoProjection() *VideoProjection {
	// Keep the reader's view from the first poll until Close. Idle polls
	// only need to check the publication word, not remap the entire buffer.
	m := openWanReference(projectionBytes, true)
	if m.view == nil {
		m.release()
		return nil
	}
	return &VideoProjection{memory: m}
}

func (p *VideoProjection) pass(cmd *exec.Cmd, history *VideoHistory) {
	if p != nil {
		p.mu.Lock()
		defer p.mu.Unlock()
		p.prefix = 0
		if history != nil {
			p.prefix = history.Prefix
		}
		p.memory.pass(cmd, "WILDLLAMA_H3_PREVIEW")
	}
}

func (p *VideoProjection) Close() {
	if p != nil {
		p.mu.Lock()
		p.memory.release()
		p.mu.Unlock()
	}
}

// A retry reuses the mapping, but never the previous attempt's predictions.
// Only call between children, when no native writer can still be publishing.
func (p *VideoProjection) resetAttempt() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	// Without a request the worker cannot have published anything. Leave
	// the reader unmapped across retries if the viewer was never opened.
	if p.requested && p.memory.view != nil {
		_ = p.memory.view(4, func(data []byte) error {
			atomic.StoreUint32((*uint32)(unsafe.Pointer(&data[0])), 0)
			p.requested = false
			return nil
		})
	}
}

// Next runs on the queue HTTP reader, only when a viewer is open. The
// page-aligned publication word synchronizes with the native worker. State
// 0 is idle, 1 gives the worker exclusive write access and 2 gives us a
// stable sample until we request another. Never return shared slices.
// On opening or resuming a view, discard an already published sample. Leave
// an in-flight write alone, even when the viewer has been hidden for a while.
func (p *VideoProjection) Next(fresh bool) *ProjectionStrip {
	if p == nil || !p.mu.TryLock() {
		return nil
	}
	defer p.mu.Unlock()
	if p.memory.view == nil {
		return nil
	}
	var result *ProjectionStrip
	_ = p.memory.view(projectionBytes, func(data []byte) error {
		p.requested = true
		state := (*uint32)(unsafe.Pointer(&data[0]))
		switch atomic.LoadUint32(state) {
		case 2:
			if !fresh {
				result = projectVideoStripWithHistory(data, p.prefix)
			}
			atomic.StoreUint32(state, 1)
		case 0:
			atomic.StoreUint32(state, 1)
		}
		return nil
	})
	return result
}

func projectVideoStripWithHistory(data []byte, prefix int) *ProjectionStrip {
	if len(data) < projectionHeader {
		return nil
	}
	u32 := func(offset int) int { return int(binary.LittleEndian.Uint32(data[offset:])) }
	frame := &ProjectionStrip{Width: u32(4), Height: u32(8), Frames: u32(12), Window: u32(16),
		Step: u32(20), Steps: u32(24), Start: u32(28), End: u32(32)}
	// Older workers skip imported latents but report the first window's
	// start as zero. Trim padding against the sampled interval only.
	if frame.Window == 1 && frame.Start == 0 {
		frame.Start = prefix
	}
	// The native timeline includes up to 56 imported frames in addition
	// to the 300 seconds of new material.
	if frame.Width < 1 || frame.Width > 48 || frame.Height < 1 || frame.Height > 48 ||
		frame.Frames < 1 || frame.Frames > 24 || frame.Window < 1 || frame.Window > 425 ||
		frame.Step < 1 || frame.Step > frame.Steps || frame.Steps > 1000 ||
		frame.Start < 0 || frame.Start >= frame.End || frame.End > 300*24+56 {
		return nil
	}
	n := frame.Width * frame.Height * frame.Frames
	if n > (len(data)-projectionHeader)/(24*4) {
		return nil
	}
	// Every native window ends at 5 + 17*k except the last, whose reported
	// end is clipped to the requested duration. Drop sampled tail padding
	// without changing the original plane stride or removing the last view.
	if pad := (5 - frame.End%17 + 17) % 17; pad > 0 {
		duration := frame.End - frame.Start
		span := duration + pad
		frame.Frames = max(1, (duration*frame.Frames+span/2)/span)
	}
	count := frame.Width * frame.Height * frame.Frames
	frame.RGB = make([]byte, count*3)
	// A single call for all complete SIMD blocks. The native mapping is
	// still held by Next; the synchronous projection never retains it.
	first := projectVideoBlocks(frame.RGB, data, n)
	if first == count {
		return frame
	}
	f32 := func(offset int) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(data[offset:])) }
	// Use the exact projection coefficients and bias from the running engine.
	// Packed video is planar. The sampler never publishes the audio planes.
	var weights [24][3]float32
	for c := range weights {
		for k := range weights[c] {
			weights[c][k] = f32(64 + 4*(c*3+k))
		}
	}
	bias := [3]float32{f32(352), f32(356), f32(360)}
	// Adjacent pixels share weights and the plane stride per channel.
	// Accumulate in the original channel order, also for an odd last pixel.
	for i := first; i < count; i += 2 {
		var r0, g0, b0, r1, g1, b1 float32
		pos := projectionHeader + 4*i
		delta := 4
		if i+1 == count {
			delta = 0
		}
		for c := range weights {
			a := f32(pos)
			b := f32(pos + delta)
			r0 += a * weights[c][0]
			g0 += a * weights[c][1]
			b0 += a * weights[c][2]
			r1 += b * weights[c][0]
			g1 += b * weights[c][1]
			b1 += b * weights[c][2]
			pos += 4 * n
		}
		dst := 3 * i
		frame.RGB[dst] = projectionByte(r0 + bias[0])
		frame.RGB[dst+1] = projectionByte(g0 + bias[1])
		frame.RGB[dst+2] = projectionByte(b0 + bias[2])
		if i+1 < count {
			frame.RGB[dst+3] = projectionByte(r1 + bias[0])
			frame.RGB[dst+4] = projectionByte(g1 + bias[1])
			frame.RGB[dst+5] = projectionByte(b1 + bias[2])
		}
	}
	return frame
}

func projectionByte(value float32) uint8 {
	if !(value > -1) {
		return 0
	}
	if value >= 1 {
		return 255
	}
	return uint8((value*.5 + .5) * 255)
}
