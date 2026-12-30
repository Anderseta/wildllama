package imagegen

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"sync/atomic"
	"unsafe"

	"github.com/ollama/ollama/internal/filesnapshot"
)

// The job owns the mapping. Its asynchronous writer borrows a read-only
// view of the published slot and joins before the mapping is reused or closed.
type VideoCheckpoint struct {
	memory wanReference
	step   int
	size   int64
	seed   int64
}

func (c *VideoCheckpoint) Step() int {
	if c == nil {
		return 0
	}
	return c.step
}

// Seed identifies the generation that produced a committed checkpoint.
func (c *VideoCheckpoint) Seed() int64 {
	if c.Step() == 0 {
		return -1
	}
	return c.seed
}

func (c *VideoCheckpoint) Close() {
	if c != nil && c.memory.close != nil {
		c.memory.close()
		*c = VideoCheckpoint{}
	}
}

func WanLatentBytes(width, height, frames int) int64 {
	return int64(width/8) * int64(height/8) * int64(1+(frames-1)/4) * 16 * 4
}

// Paired with the native InterlockedExchange / release store. The mapping
// starts at a page boundary. The producer always writes the other slot first.
func publication(data []byte) uint32 {
	return atomic.LoadUint32((*uint32)(unsafe.Pointer(&data[0])))
}

func (m wanReference) publishedStep(limit int) int {
	var n int
	if limit > 0 && m.view != nil {
		_ = m.view(4, func(data []byte) error {
			step := publication(data)
			if step > 0 && uint64(step) <= uint64(limit) {
				n = int(step)
			}
			return nil
		})
	}
	return n
}

// Notices are hints, never the source of truth. If storage is slow, keep
// just one pending wakeup and read the latest committed slot when ready.
func (m wanReference) startVideoWriter(seed int64, limit int, save func(*VideoCheckpoint)) (chan<- struct{}, func()) {
	wake := make(chan struct{}, 1)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			_, running := <-wake
			for n := m.publishedStep(limit); n > 0; {
				save(&VideoCheckpoint{memory: m, step: n, size: m.size, seed: seed})
				// SaveLatest guards the payload read. A later publication
				// during Sync or rename can still lose its notice. Catch up
				// here so each new save gets its own disk budget check.
				if !running || n == limit || len(wake) != 0 {
					break
				}
				next := m.publishedStep(limit)
				if next <= n {
					break
				}
				n = next
			}
			// Recheck after child exit even if it died before logging its commit.
			if !running {
				return
			}
		}
	}()
	return wake, func() { close(wake); <-done }
}

const checkpointMagic = "WANSTEP1"

type checkpointHeader struct {
	Magic                            [8]byte
	Seed                             int64
	Step, Signature, Bytes, Checksum uint32
}

var errVideoCheckpointAdvanced = errors.New("o gerador publicou um estado mais recente durante a gravação")

// SaveLatest is for the single live writer only. A slow write can lose a
// race with the next publication even if its progress notification never
// arrives. Follow strictly newer, in-range units without mutating the caller's
// snapshot. A disk error or an invalid publication is never retried here.
func (c *VideoCheckpoint) SaveLatest(path string, limit int) (int, error) {
	if c.Step() <= 0 || c.Step() > limit {
		return 0, errors.New("passo de vídeo fora do intervalo previsto")
	}
	pending := *c
	for {
		err := pending.Save(path)
		if err == nil {
			return pending.step, nil
		}
		// A joined error includes a failed close, unmap or cleanup.
		if err != errVideoCheckpointAdvanced {
			return 0, err
		}
		step := pending.memory.publishedStep(limit)
		if step <= pending.step {
			return 0, err
		}
		pending.step = step
	}
}

// The mapping always reserves two slots for the runner. Go only needs a
// view through the end of the selected slot, which halves the payload range
// mapped for even steps. Callers validate the checkpoint size and step first.
func (c *VideoCheckpoint) viewSlot(use func(header, payload []byte) error) error {
	if c.memory.size > 0 && c.memory.size < c.size {
		return io.ErrUnexpectedEOF
	}
	size := int((c.size - 16) / 2)
	offset := 16 + (c.step%2)*size
	end := offset + size
	return c.memory.view(end, func(data []byte) error {
		if len(data) != end {
			return io.ErrUnexpectedEOF
		}
		return use(data[:16:16], data[offset:end:end])
	})
}

func (c *VideoCheckpoint) Save(path string) error {
	if c.Step() <= 0 || c.memory.view == nil {
		return errors.New("nenhum passo completo para salvar")
	}
	if c.seed < 0 || c.size <= 16 || c.size > 16+2*(128<<20) || c.size%2 != 0 {
		return errors.New("estado de retomada do vídeo inválido")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	// One writer per job. A power failure may leave this file behind. Its
	// exact name lets recovery remove only this job's unpublished payload.
	var f *os.File
	err := c.viewSlot(func(data, payload []byte) error {
		order := binary.LittleEndian
		n := int(publication(data))
		if n > c.step {
			return errVideoCheckpointAdvanced
		}
		if n != c.step {
			return errors.New("passo de vídeo inconsistente")
		}
		// Avoid creating and immediately deleting an empty partial on
		// every superseded wake-up.
		var err error
		f, err = os.OpenFile(path+".partial", os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if err != nil {
			return err
		}
		h := checkpointHeader{Seed: c.seed, Step: uint32(n), Signature: order.Uint32(data[4:]), Bytes: uint32(len(payload))}
		copy(h.Magic[:], checkpointMagic)
		// The partial file is private until Sync + rename. Reserve the
		// header, then hash each block just before its write instead of
		// sweeping up to 128 MiB and revisiting cold pages a second time.
		if _, err := f.Seek(int64(binary.Size(h)), io.SeekStart); err != nil {
			return err
		}
		h.Checksum = checkpointCRC(h, nil)
		for len(payload) > 0 {
			if publication(data) != h.Step {
				return errVideoCheckpointAdvanced
			}
			chunk := payload[:min(len(payload), 1<<20)]
			h.Checksum = crc32.Update(h.Checksum, crc32.IEEETable, chunk)
			if _, err := f.Write(chunk); err != nil {
				return err
			}
			payload = payload[len(chunk):]
		}
		// No third latent buffer and no blocking the GPU. If a newer unit
		// was published during the read, this slot may already be recycled.
		// Never replace the previous durable file with a mixed payload.
		if order.Uint32(data[4:]) != h.Signature {
			return errors.New("a assinatura de retomada do vídeo mudou durante a gravação")
		}
		if publication(data) != uint32(n) {
			return errVideoCheckpointAdvanced
		}
		if _, err := f.Seek(0, io.SeekStart); err != nil {
			return err
		}
		return binary.Write(f, order, h)
	})
	if f == nil {
		return err
	}
	return filesnapshot.CommitPartial(f, path, (c.size-16)/2+int64(binary.Size(checkpointHeader{})), err)
}

// Include the seed and schedule metadata in the checksum as well as the payload.
func checkpointCRC(h checkpointHeader, payload []byte) uint32 {
	h.Checksum = 0
	var header [32]byte
	encoded, _ := binary.Append(header[:0], binary.LittleEndian, h)
	return crc32.Update(crc32.ChecksumIEEE(encoded), crc32.IEEETable, payload)
}

// Retain the handle identity from before the header read. A second Stat
// afterwards could accept a change between reading the header and payload.
type checkpointReader struct {
	*os.File
	opened os.FileInfo
}

func openVideoCheckpoint(path string, size int64, steps int) (*checkpointReader, checkpointHeader, error) {
	var h checkpointHeader
	// Discovery runs during startup and under the queue lock. Reject pipes
	// before opening them, and never admit a link to another job's file.
	before, err := os.Lstat(path)
	if err != nil {
		return nil, h, err
	}
	if !before.Mode().IsRegular() || size <= 0 || size > 128<<20 || before.Size() != size+int64(binary.Size(h)) {
		return nil, h, errors.New("tamanho inválido do passo de vídeo salvo")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, h, err
	}
	info, err := f.Stat()
	if err == nil && !filesnapshot.Same(info, before) {
		err = errors.New("o arquivo de retomada mudou durante a verificação")
	}
	if err == nil {
		err = binary.Read(f, binary.LittleEndian, &h)
	}
	if err == nil && (string(h.Magic[:]) != checkpointMagic || h.Seed < 0 || h.Step == 0 || int64(h.Step) > int64(steps) || int64(h.Bytes) != size) {
		err = errors.New("passo de vídeo incompatível com o perfil original")
	}
	if err != nil {
		f.Close()
		return nil, h, err
	}
	return &checkpointReader{File: f, opened: info}, h, nil
}

func SavedVideoStep(path string, size int64, steps int) (int, error) {
	return SavedVideoStepForSeed(path, size, steps, -1)
}

// SavedVideoStepForSeed checks only the header for queue admission. A negative
// seed preserves discovery of older jobs that did not persist a resolved seed.
func SavedVideoStepForSeed(path string, size int64, steps int, seed int64) (int, error) {
	f, h, err := openVideoCheckpoint(path, size, steps)
	if err != nil {
		return 0, err
	}
	if err := f.Close(); err != nil {
		return 0, err
	}
	if seed >= 0 && h.Seed != seed {
		return 0, errors.New("a seed do passo salvo não corresponde à geração original")
	}
	return int(h.Step), nil
}

// VerifySaved checks the last durable copy before dropping the live
// mapping. The writer must have joined. A step number alone cannot identify
// a generation or detect a damaged payload. Avoid a second latent mapping.
func (c *VideoCheckpoint) VerifySaved(path string, size int64, steps int) error {
	f, h, err := openVideoCheckpoint(path, size, steps)
	if err != nil {
		return err
	}
	defer f.Close()
	if c.Step() != int(h.Step) || c.seed != h.Seed || c.size != 16+2*size || c.memory.view == nil {
		return errors.New("o passo salvo ou a seed não corresponde à geração original")
	}
	return c.viewSlot(func(data, payload []byte) error {
		if publication(data) != h.Step || binary.LittleEndian.Uint32(data[4:]) != h.Signature {
			return errors.New("o estado salvo do vídeo difere da etapa em memória")
		}
		// The exact byte comparison and the checksum share one sequential
		// scan. Never release the mapped copy on a checksum-only match.
		crc := checkpointCRC(h, nil)
		buf := make([]byte, min(len(payload), 64<<10))
		for len(payload) > 0 {
			chunk := buf[:min(len(buf), len(payload))]
			if _, err := io.ReadFull(f, chunk); err != nil {
				return err
			}
			if !bytes.Equal(chunk, payload[:len(chunk)]) {
				return errors.New("o passo de vídeo salvo está corrompido")
			}
			crc = crc32.Update(crc, crc32.IEEETable, chunk)
			payload = payload[len(chunk):]
		}
		if crc != h.Checksum || publication(data) != h.Step || binary.LittleEndian.Uint32(data[4:]) != h.Signature {
			return errors.New("o estado salvo do vídeo difere da etapa em memória")
		}
		// The validated handle can outlive its name. Do not discard a RAM
		// fallback if the saved file was swapped or removed during the read.
		return f.checkIdentity()
	})
}

func (f *checkpointReader) checkIdentity() error {
	current, err := os.Lstat(f.Name())
	if err != nil {
		return err
	}
	if !filesnapshot.Same(f.opened, current) {
		return errors.New("o arquivo de retomada mudou durante a verificação")
	}
	return nil
}

func LoadVideoCheckpoint(path string, size int64, steps int) (*VideoCheckpoint, error) {
	return LoadVideoCheckpointForJob(context.Background(), path, size, steps, 0, -1)
}

// LoadVideoCheckpointForJob validates the job before reserving both latent slots.
// A zero expected step or a negative seed skips that check for legacy callers.
func LoadVideoCheckpointForJob(ctx context.Context, path string, size int64, steps, expectedStep int, seed int64) (*VideoCheckpoint, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	f, h, err := openVideoCheckpoint(path, size, steps)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if expectedStep != 0 && int(h.Step) != expectedStep || seed >= 0 && h.Seed != seed {
		return nil, errors.New("o passo salvo ou a seed não corresponde à geração original")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	mapped := 16 + 2*size
	m := newWanReference(mapped)
	if m.view == nil {
		return nil, errors.New("RAM indisponível para carregar o passo do vídeo")
	}
	c := &VideoCheckpoint{memory: m, step: int(h.Step), size: mapped, seed: h.Seed}
	err = c.viewSlot(func(data, payload []byte) error {
		// Update the checksum while bytes are still hot and bound the work
		// left on cancellation to one chunk. Read straight into the final slot.
		crc := checkpointCRC(h, nil)
		for len(payload) > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
			chunk := payload[:min(len(payload), 1<<20)]
			if _, err := io.ReadFull(f, chunk); err != nil {
				return err
			}
			crc = crc32.Update(crc, crc32.IEEETable, chunk)
			payload = payload[len(chunk):]
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := f.checkIdentity(); err != nil {
			return err
		}
		if crc != h.Checksum {
			return errors.New("o passo de vídeo salvo está corrompido")
		}
		binary.LittleEndian.PutUint32(data[4:], h.Signature)
		binary.LittleEndian.PutUint32(data, h.Step)
		return nil
	})
	if err != nil {
		m.close()
		return nil, err
	}
	return c, nil
}
