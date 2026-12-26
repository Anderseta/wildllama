// Package wav reads the PCM payload of WAV files without copying samples.
package wav

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

type File struct {
	Format               uint16
	Channels, Rate, Bits int
	PCM                  []byte
}

// Parse accepts a single audio stream. Streamed WAVs from /v1/audio/speech
// and FFmpeg can use unknown RIFF and data sizes. A finite size must never
// be silently shortened to fit an interrupted download.
func Parse(data []byte) (File, error) {
	if len(data) < 12 || string(data[:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return File{}, errors.New("unrecognized audio format")
	}
	le := binary.LittleEndian
	riffSize := le.Uint32(data[4:])
	var f File
	foundFmt := false
	for rest := data[12:]; len(rest) > 0; {
		if len(rest) < 8 {
			return File{}, errors.New("wav: truncated chunk header")
		}
		id := string(rest[:4])
		size := le.Uint32(rest[4:])
		rest = rest[8:]
		n := len(rest)
		if id != "data" || size != math.MaxUint32 {
			if uint64(size) > uint64(n) {
				return File{}, fmt.Errorf("wav: truncated %q chunk", id)
			}
			n = int(size)
		}
		body := rest[:n]
		rest = rest[n:]
		if n%2 != 0 && len(rest) > 0 {
			rest = rest[1:] // Chunks are word-aligned.
		}
		switch id {
		case "fmt ":
			if foundFmt || len(body) < 16 {
				return File{}, errors.New("wav: invalid fmt chunk")
			}
			foundFmt = true
			f.Format = le.Uint16(body)
			f.Channels = int(le.Uint16(body[2:]))
			f.Rate = int(le.Uint32(body[4:]))
			f.Bits = int(le.Uint16(body[14:]))
			// WAVE_FORMAT_EXTENSIBLE stores the format in the subformat GUID.
			if f.Format == 0xfffe {
				if len(body) < 40 || le.Uint16(body[16:]) < 22 || int(le.Uint16(body[16:])) > len(body)-18 {
					return File{}, errors.New("wav: invalid extensible fmt chunk")
				}
				f.Format = le.Uint16(body[24:])
			}
			if (f.Format == 1 || f.Format == 3) && f.Bits > 0 && f.Bits%8 == 0 {
				frame := f.Channels * (f.Bits / 8)
				if int(le.Uint16(body[12:])) != frame || uint64(le.Uint32(body[8:])) != uint64(f.Rate)*uint64(frame) {
					return File{}, errors.New("wav: inconsistent PCM alignment or byte rate")
				}
			}
		case "data":
			if f.PCM != nil {
				return File{}, errors.New("wav: multiple data chunks")
			}
			f.PCM = body
		}
	}
	if !foundFmt {
		return File{}, errors.New("wav: no fmt chunk")
	}
	if f.PCM == nil {
		return File{}, errors.New("wav: no data chunk")
	}
	if riffSize != math.MaxUint32 && uint64(riffSize) != uint64(len(data)-8) {
		return File{}, errors.New("wav: inconsistent RIFF size")
	}
	if f.Channels < 1 || f.Rate < 1 {
		return File{}, fmt.Errorf("wav: invalid fmt: %d channels at %d Hz", f.Channels, f.Rate)
	}
	if len(f.PCM) == 0 {
		return File{}, errors.New("wav: empty data chunk")
	}
	if (f.Format == 1 || f.Format == 3) && f.Bits > 0 && f.Bits%8 == 0 && len(f.PCM)%(f.Bits/8*f.Channels) != 0 {
		return File{}, errors.New("wav: incomplete audio frame")
	}
	return f, nil
}

const SpeechRate = 24000
const SpeechHeaderSize = 44

// SpeechHeader describes 16-bit mono PCM of unknown length, as streamed WAV is.
func SpeechHeader() []byte {
	h := make([]byte, SpeechHeaderSize)
	copy(h[0:], "RIFF")
	binary.LittleEndian.PutUint32(h[4:], math.MaxUint32)
	copy(h[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(h[16:], 16)
	binary.LittleEndian.PutUint16(h[20:], 1)
	binary.LittleEndian.PutUint16(h[22:], 1)
	binary.LittleEndian.PutUint32(h[24:], SpeechRate)
	binary.LittleEndian.PutUint32(h[28:], SpeechRate*2)
	binary.LittleEndian.PutUint16(h[32:], 2)
	binary.LittleEndian.PutUint16(h[34:], 16)
	copy(h[36:], "data")
	binary.LittleEndian.PutUint32(h[40:], math.MaxUint32)
	return h
}
