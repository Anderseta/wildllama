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
	mu     sync.Mutex
	memory wanReference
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
	m := newWanReference(projectionBytes)
	if m.view == nil {
		m.release()
		return nil
	}
	return &VideoProjection{memory: m}
}

func (p *VideoProjection) pass(cmd *exec.Cmd) {
	if p != nil {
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

// Next runs on the queue HTTP reader, only when a viewer is open. The
// page-aligned publication word synchronizes with the native worker. State
// 0 is idle, 1 gives the worker exclusive write access and 2 gives us a
// stable sample until we request another. Never return shared slices.
func (p *VideoProjection) Next() *ProjectionStrip {
	if p == nil || !p.mu.TryLock() {
		return nil
	}
	defer p.mu.Unlock()
	if p.memory.view == nil {
		return nil
	}
	var result *ProjectionStrip
	_ = p.memory.view(projectionBytes, func(data []byte) error {
		state := (*uint32)(unsafe.Pointer(&data[0]))
		switch atomic.LoadUint32(state) {
		case 2:
			result = projectVideoStrip(data)
			atomic.StoreUint32(state, 1)
		case 0:
			atomic.StoreUint32(state, 1)
		}
		return nil
	})
	return result
}

func projectVideoStrip(data []byte) *ProjectionStrip {
	if len(data) < projectionHeader {
		return nil
	}
	u32 := func(offset int) int { return int(binary.LittleEndian.Uint32(data[offset:])) }
	frame := &ProjectionStrip{Width: u32(4), Height: u32(8), Frames: u32(12), Window: u32(16),
		Step: u32(20), Steps: u32(24), Start: u32(28), End: u32(32)}
	if frame.Width < 1 || frame.Width > 48 || frame.Height < 1 || frame.Height > 48 ||
		frame.Frames < 1 || frame.Frames > 24 || frame.Window < 1 || frame.Window > 425 ||
		frame.Step < 1 || frame.Step > frame.Steps || frame.Steps > 1000 ||
		frame.Start < 0 || frame.Start >= frame.End || frame.End > 7200 {
		return nil
	}
	n := frame.Width * frame.Height * frame.Frames
	if n > (len(data)-projectionHeader)/(24*4) {
		return nil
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
	frame.RGB = make([]byte, n*3)
	for i := range n {
		var r, g, b float32
		for c := range weights {
			v := f32(projectionHeader + 4*(c*n+i))
			r += v * weights[c][0]
			g += v * weights[c][1]
			b += v * weights[c][2]
		}
		frame.RGB[3*i] = projectionByte(r + bias[0])
		frame.RGB[3*i+1] = projectionByte(g + bias[1])
		frame.RGB[3*i+2] = projectionByte(b + bias[2])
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
