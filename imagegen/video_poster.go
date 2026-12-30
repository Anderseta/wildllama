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

// Use one snapshot for the packet scan and the extraction. Recheck the open
// file after both cached and uncached reads before returning a poster.
func readVideoPoster(ctx context.Context, file *os.File, frames int, read func(videoPacket, int64) error) error {
	if frames < 1 {
		return errors.New("invalid frame count")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	before, err := snapshotOpenVideo(file)
	if err != nil {
		return err
	}
	info, stamp := before.info, before.stamp
	var packet videoPacket
	var hit bool
	if stamp != "" && conditioningStampCanReuse(stamp) {
		packet, hit = posterPacket(stamp, frames)
		if hit && read(packet, info.Size()) != nil {
			// A bad hint must not make a readable video unavailable.
			hit = false
		}
	}
	if !hit {
		_, err := inspectVideoPackets(ctx, file, info.Size(), frames, 0, 0, false, func(offset, size int64) error {
			packet = videoPacket{offset, size}
			return nil
		}, nil, false)
		if err != nil {
			return err
		}
		if packet.size == 0 {
			return errors.New("middle frame unavailable")
		}
		if err := read(packet, info.Size()); err != nil {
			return err
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	after, err := snapshotOpenVideo(file)
	if err != nil {
		return err
	}
	if !before.same(after) {
		return errors.New("video changed during poster extraction")
	}
	if !hit {
		packet.remember(stamp, frames)
	}
	return ctx.Err()
}

// MiddleVideoWebPSizeContext validates the same VP8 header as a full poster
// request without loading its compressed payload for HTTP HEAD.
func MiddleVideoWebPSizeContext(ctx context.Context, file *os.File, frames int) (int64, error) {
	var size int64
	err := readVideoPoster(ctx, file, frames, func(packet videoPacket, length int64) error {
		var err error
		size, err = packet.webpSize(file, length)
		return err
	})
	if err != nil {
		return 0, err
	}
	return size, nil
}

func (p videoPacket) webpLength() int64 {
	// RIFF header, VP8 chunk header, payload and padding to an even size.
	return 20 + p.size + (p.size & 1)
}

func checkPosterHeader(header []byte) error {
	if header[0]&1 != 0 || string(header[3:6]) != "\x9d\x01\x2a" {
		return errors.New("middle frame is not a VP8 keyframe")
	}
	return nil
}

func (p videoPacket) webpSize(f io.ReaderAt, length int64) (int64, error) {
	if !p.fits(length) {
		return 0, errors.New("invalid VP8 frame size")
	}
	var header [videoKeyframeHeaderBytes]byte
	if _, err := f.ReadAt(header[:], p.offset); err != nil {
		return 0, err
	}
	if err := checkPosterHeader(header[:]); err != nil {
		return 0, err
	}
	return p.webpLength(), nil
}

func (p videoPacket) webp(ctx context.Context, f *os.File, length int64) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !p.fits(length) {
		return nil, errors.New("invalid VP8 frame size")
	}
	poster := make([]byte, p.webpLength())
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
	if err := checkPosterHeader(poster[20:]); err != nil {
		return nil, err
	}
	return poster, ctx.Err()
}
