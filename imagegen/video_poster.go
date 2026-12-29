package imagegen

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"sync"

	"github.com/ollama/ollama/internal/filesnapshot"
)

// A seek hint, never a copy of a frame or a handle to a user's video.
// Use the file identity and change time, even across renames. Limit the
// index to recent clips and let every reader work on its own open file.
type videoPacket struct {
	offset, size int64
}

var videoPosters struct {
	sync.Mutex
	next   int
	recent [128]struct {
		stamp  string
		frames int
		packet videoPacket
	}
}

func (p videoPacket) fits(length int64) bool {
	return p.offset > 0 && p.size >= videoKeyframeHeaderBytes && p.size <= 32<<20 && p.offset <= length-p.size
}

func (p videoPacket) remember(stamp string, frames int) {
	if stamp == "" || frames <= 0 {
		return
	}
	videoPosters.Lock()
	defer videoPosters.Unlock()
	for i := range videoPosters.recent {
		entry := &videoPosters.recent[i]
		if entry.stamp == stamp && entry.frames == frames {
			entry.packet = p
			return
		}
	}
	entry := &videoPosters.recent[videoPosters.next]
	entry.stamp, entry.frames, entry.packet = stamp, frames, p
	videoPosters.next = (videoPosters.next + 1) % len(videoPosters.recent)
}

func posterPacket(stamp string, frames int) (videoPacket, bool) {
	if stamp != "" {
		videoPosters.Lock()
		defer videoPosters.Unlock()
		for i := range videoPosters.recent {
			entry := &videoPosters.recent[i]
			if entry.stamp == stamp && entry.frames == frames {
				return entry.packet, true
			}
		}
	}
	return videoPacket{}, false
}

// Publication can change the file's change time. Record the new stamp
// only after confirming this is the same file whose packets were checked.
func (p videoPacket) rememberPublished(path string, scanned os.FileInfo, frames int) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	info, err := f.Stat()
	if err == nil && filesnapshot.Same(scanned, info) && p.fits(info.Size()) {
		if stamp, ok := conditioningFileStamp(f, info); ok {
			p.remember(stamp, frames)
		}
	}
}

func (p videoPacket) webp(ctx context.Context, f *os.File, length int64) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !p.fits(length) {
		return nil, errors.New("invalid VP8 frame size")
	}
	poster := make([]byte, 20+p.size+(p.size&1))
	copy(poster, "RIFF")
	binary.LittleEndian.PutUint32(poster[4:], uint32(len(poster)-8))
	copy(poster[8:], "WEBPVP8 ")
	binary.LittleEndian.PutUint32(poster[16:], uint32(p.size))
	for offset := int64(0); offset < p.size; {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		n, err := f.ReadAt(poster[20+offset:20+min(offset+(1<<20), p.size)], p.offset+offset)
		if err != nil {
			return nil, err
		}
		if n == 0 {
			return nil, io.ErrUnexpectedEOF
		}
		offset += int64(n)
	}
	if poster[20]&1 != 0 || string(poster[23:26]) != "\x9d\x01\x2a" {
		return nil, errors.New("middle frame is not a VP8 keyframe")
	}
	return poster, ctx.Err()
}
