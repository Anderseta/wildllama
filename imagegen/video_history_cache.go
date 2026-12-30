package imagegen

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

// VideoHistoryCache holds only the most recent imported clip's exact visual
// latents. A random, anonymous mapping is lent to one child at a time. Neither
// the pixels, audio nor hidden states are put in the prompt cache on disk.
type VideoHistoryCache struct {
	mu    sync.Mutex
	entry *historySlot
}

type historySlot struct {
	id      string
	key     [32]byte
	memory  wanReference
	busy    bool
	discard bool
	idle    *time.Timer
}

func (c *VideoHistoryCache) Forget(sourceID string) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if slot := c.entry; slot != nil && (sourceID == "" || sourceID == slot.id) {
		if slot.busy {
			slot.discard = true
			return
		}
		c.entry = nil
		slot.idle.Stop()
		slot.memory.release()
	}
}

func (c *VideoHistoryCache) lease(id string, key [32]byte, size int64) *historySlot {
	c.mu.Lock()
	defer c.mu.Unlock()
	slot := c.entry
	if slot != nil {
		if slot.busy {
			return nil
		}
		slot.idle.Stop()
		if slot.key != key || slot.id != id || slot.memory.size != size {
			slot.memory.release()
			slot, c.entry = nil, nil
		}
	}
	if slot == nil {
		m := newWanReference(size)
		if m.view == nil {
			m.release()
			return nil
		}
		slot = &historySlot{id: id, key: key, memory: m}
		c.entry = slot
	}
	slot.busy = true
	return slot
}

func (c *VideoHistoryCache) done(slot *historySlot) {
	c.mu.Lock()
	defer c.mu.Unlock()
	var complete bool
	if c.entry == slot && !slot.discard {
		// The native runner publishes the 5D layout only after the last byte.
		_ = slot.memory.view(1, func(b []byte) error { complete = b[0] == 5; return nil })
	}
	if !complete {
		if c.entry == slot {
			c.entry = nil
		}
		slot.memory.release()
		return
	}
	slot.busy = false
	var t *time.Timer
	t = time.AfterFunc(15*time.Minute, func() {
		c.mu.Lock()
		defer c.mu.Unlock()
		if c.entry == slot && !slot.busy && slot.idle == t {
			c.entry = nil
			slot.memory.release()
		}
	})
	slot.idle = t
}

// Match the native H3 video encoder switches in the child's environment.
// Its convolution and fusion choices can change even with the same VAE file.
func historyEncoderSettings(env []string) map[string]string {
	var settings map[string]string
	for _, entry := range env {
		name, value, _ := strings.Cut(entry, "=")
		if runtime.GOOS == "windows" {
			name = strings.ToUpper(name)
		}
		switch name {
		case "WILDIMAGE_H3_ENCODER_BORDER", "WILDIMAGE_H3_FRAME_GROUPS", "WILDIMAGE_H3_FRAME_FUSION",
			"WILDIMAGE_H3_FRAME_CONV", "GGML_CUDA_DISABLE_FUSION", "CUDA_VISIBLE_DEVICES":
			if settings == nil {
				settings = make(map[string]string)
			}
			settings[name] = value
		}
	}
	return settings
}

// The H3 history cache arrived with the streaming VAE (patch 0123). It
// reads one padded group of 17 RGB float frames and one strip before
// sampling. The later decoder packs RGB8 and can omit imported groups.
// Count the larger stage, retaining the entire temporal latent allowance.
// The parent already deducted both recovery slots from this child's cap.
func (s RunnerStatus) historyCacheWorkingBytes(v VideoOptions, p Profile) int64 {
	if !s.MiniMaxHistoryCache || !s.MiniMaxVideoHistory || v.History == nil || !v.LongEnabled() || v.Long.Method != "motion" || !p.IsMiniMaxVideo() {
		return v.frameWorkingBytes(p)
	}
	pixels := int64(p.Width) * int64(p.Height)
	encode := pixels*17*3*4 + 3*min(pixels, 65536)
	decode := pixels * 3 * int64(v.OutputFrames()-v.omittedHistory(s))
	return max(encode, decode) + v.LongLatentBytes(p.Width, p.Height)
}

// The key for the visual latents is independent of text, seed or storyboard.
// Check the actual RGB bytes and the identities of the VAE, adapters and runtime.
// Unsupported layouts or a tight budget always fall back to live encoding.
func (c *VideoHistoryCache) bind(ctx context.Context, cmd *exec.Cmd, p Profile, r Request, cfg Config, mode imageMemoryMode, status RunnerStatus) func() {
	if c == nil || ctx.Err() != nil || !status.MiniMaxHistoryCache || !status.MiniMaxVideoHistory ||
		r.Video == nil || r.Video.History == nil || !p.IsMiniMaxVideo() || !r.Video.LongEnabled() ||
		r.Video.Long.Method != "motion" ||
		cfg.ConditioningCacheMiB <= 0 || cfg.ConditioningCacheMiB > 8192 || r.VideoCheckpoint.Step() > 0 ||
		r.VoiceReference != nil || p.VAEOnCPU || r.CPUOnly || mode == imageRAMCPU {
		return nil
	}
	h := r.Video.History
	if h.ID == "" || h.Frames < h.Prefix || h.Prefix < 5 || h.Prefix > 56 || h.Prefix%17 != 5 || p.Width < 32 || p.Height < 32 ||
		p.Width > 8192 || p.Height > 8192 || p.Width%32 != 0 || p.Height%32 != 0 {
		return nil
	}
	size := 1 + int64(p.Width/16)*int64(p.Height/16)*24*4*int64(2+5*((h.Prefix-5)/17))
	if size > min(int64(8<<20), int64(cfg.ConditioningCacheMiB)<<20) ||
		(p.MaxRAMMiB > 0 && int64(p.MaxRAMMiB)<<20 < status.historyCacheWorkingBytes(*r.Video, p)+size+(256<<20)) {
		return nil
	}
	// Avoid re-reading a large RGB tail when another child holds the only
	// mapping. lease still checks exclusivity after the files are hashed.
	c.mu.Lock()
	busy := c.entry != nil && c.entry.busy
	c.mu.Unlock()
	if busy {
		return nil
	}
	// Match the active order used by the runner. Notes, presets and disabled
	// adapters must not force another video VAE pass.
	var adapters []LoRA
	files := []string{filepath.Join(filepath.Dir(cfg.RunnerPath), "wildimage-runtime.json"), p.VAE}
	for _, adapter := range p.requestLoRAs(r.ReferenceImages) {
		if adapter.Scale != 0 {
			adapter.Description, adapter.Preset = "", ""
			adapters = append(adapters, adapter)
			files = append(files, adapter.Path)
		}
	}
	data, err := json.Marshal([]any{h.Prefix, p.Width, p.Height, p.VAETiling, p.FlashAttention,
		p.OffloadToCPU, p.CPUThreads, mode, cfg.cudaCC, historyEncoderSettings(cmd.Env), adapters})
	if err != nil {
		return nil
	}
	hash := sha256.New()
	hash.Write(data)
	// Check the small manifest and weight identities first. A missing
	// dependency should not force a full read of the decoded RGB tail.
	files = append(files, filepath.Join(cmd.Dir, "history.rgb"))
	var memo conditioningDigestMemo
	for i, path := range files {
		s, err := memo.fileIdentity(ctx, path, i == 0 || i == len(files)-1)
		if err != nil || s == "" {
			return nil
		}
		hash.Write([]byte{0})
		hash.Write([]byte(s))
	}
	if ctx.Err() != nil {
		return nil
	}
	slot := c.lease(h.ID, [32]byte(hash.Sum(nil)), size)
	if slot == nil {
		return nil
	}
	slot.memory.pass(cmd, "WILDLLAMA_H3_HISTORY_CACHE")
	return func() { c.done(slot) }
}
