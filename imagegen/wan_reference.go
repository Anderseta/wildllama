package imagegen

import (
	"errors"
	"os"
	"os/exec"
	"strconv"
	"sync"
)

// Only successive GPU attempts of the same job can access these exact VAE latents.
type wanReference struct {
	size  int64
	name  string
	file  *os.File
	close func()
	view  func(int, func([]byte) error) error
}

func newWanReference(size int64) wanReference {
	if size <= 0 {
		return wanReference{}
	}
	return openWanReference(size, false)
}

// Checkpoints and cache leases copy references by value. All copies must
// stop using the handle before the OS can assign it to another mapping.
// Only the fixed-size preview mailbox keeps a view between callbacks.
func (m wanReference) withViews(keepView bool, mapView func(int) ([]byte, error), unmapView func([]byte) error) wanReference {
	var mu sync.RWMutex
	var shared []byte
	closeMapping, size := m.close, m.size
	m.close = func() {
		mu.Lock()
		defer mu.Unlock()
		if closeMapping != nil {
			if shared != nil {
				_ = unmapView(shared)
				shared = nil
			}
			closeMapping()
			closeMapping = nil
		}
	}
	m.view = func(length int, use func([]byte) error) (err error) {
		// On Linux mmap can succeed even past the end of the memfd.
		if length <= 0 || int64(length) > size || use == nil {
			return os.ErrInvalid
		}
		if keepView {
			mu.Lock()
			defer mu.Unlock()
			if closeMapping == nil {
				return os.ErrClosed
			}
			if shared == nil {
				data, err := mapView(int(size))
				if err != nil {
					return err
				}
				shared = data
			}
			return use(shared[:length:length])
		}
		mu.RLock()
		defer mu.RUnlock()
		if closeMapping == nil {
			return os.ErrClosed
		}
		data, err := mapView(length)
		if err != nil {
			return err
		}
		defer func() {
			if unmapErr := unmapView(data); unmapErr != nil {
				err = errors.Join(err, unmapErr)
			}
		}()
		return use(data)
	}
	return m
}

func (m *wanReference) release() {
	if m.close != nil {
		m.close()
		*m = wanReference{}
	}
}

// Prioritize a resumable step over caching the VAE reference. Optional recovery
// buffers must leave room for the native RGB clip within an explicit job cap.
func (s RunnerStatus) prepareWanRecovery(p Profile, r Request) (reference, checkpoint wanReference, err error) {
	// A different step count or window overlap can keep the same buffer
	// size. Reject incompatible state before the runner takes ownership
	// and its cleanup can discard the original job's committed step.
	if step := r.VideoCheckpoint.Step(); step > 0 && (r.Video == nil || step > r.Video.CheckpointUnits(p.Steps) ||
		r.VideoCheckpoint.memory.publishedStep(step) != step) {
		return reference, checkpoint, errors.New("O passo salvo é incompatível com os parâmetros do vídeo.")
	}
	if r.Video.LongResume() {
		return s.prepareLongRecovery(p, r)
	}
	resuming := r.VideoCheckpoint.Step() > 0
	if r.Video == nil || r.CPUOnly || !p.OffloadToCPU || p.ModelID != WanRapidI2V {
		if resuming {
			return reference, checkpoint, errors.New("O perfil precisa permitir a retomada deste vídeo na GPU.")
		}
		return reference, checkpoint, nil
	}
	latent := WanLatentBytes(p.Width, p.Height, r.Video.Frames)
	stepBytes := 16 + 2*latent
	const mib = int64(1 << 20)
	limit := int64(p.MaxRAMMiB) * mib
	budget := 256 * mib
	room := limit
	if limit > 0 {
		rgb := r.Video.RGBFloatBytes(p.Width, p.Height)
		room -= ((rgb + mib - 1) / mib) * mib
		budget = min(budget, limit/16, room)
	}
	if resuming {
		if p.Sampler != "euler_a" || p.Steps <= 1 || r.VideoCheckpoint.size != stepBytes || r.VideoCheckpoint.memory.size != stepBytes {
			return reference, checkpoint, errors.New("O passo salvo é incompatível com os parâmetros do vídeo.")
		}
		if limit > 0 && stepBytes > room {
			return reference, checkpoint, errors.New("O limite de RAM não comporta o passo salvo e o vídeo solicitado.")
		}
		checkpoint = r.VideoCheckpoint.memory
	} else if p.Steps > 1 && p.Sampler == "euler_a" && stepBytes <= budget {
		checkpoint = newWanReference(stepBytes)
	}
	if r.Video.Frames >= 65 && latent+1 <= budget-checkpoint.size {
		reference = newWanReference(latent + 1)
	}
	return reference, checkpoint, nil
}

func (m wanReference) pass(cmd *exec.Cmd, key string) {
	name := m.name
	if m.file != nil {
		name = "fd:" + strconv.Itoa(3+len(cmd.ExtraFiles))
		cmd.ExtraFiles = append(cmd.ExtraFiles, m.file)
	}
	if name != "" {
		cmd.Env = append(cmd.Env, key+"="+name)
	}
}
