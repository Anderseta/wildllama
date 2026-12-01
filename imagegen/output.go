package imagegen

import (
	"compress/zlib"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"image"
	"image/png"
	"io"
	"os"
)

// Always check the complete file. Compositing also needs decoded pixels.
func readOutputPNG(path string, width, height int, needPixels bool) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, errors.New("image output is not a regular file")
	}
	config, format, err := image.DecodeConfig(f)
	if err != nil || format != "png" || config.Width != width || config.Height != height {
		return nil, errors.New("invalid PNG header or unexpected dimensions")
	}
	if width < 64 || width > 4096 || height < 64 || height > 4096 {
		return nil, errors.New("PNG dimensions exceed the image profile bounds")
	}
	var decoded image.Image
	checked := false
	if !needPixels {
		checked, err = checkRunnerPNG(f, info.Size(), width, height)
		if err != nil {
			return nil, err
		}
	}
	if !checked {
		if _, err := f.Seek(0, io.SeekStart); err != nil {
			return nil, err
		}
		if decoded, err = png.Decode(f); err != nil {
			return nil, err
		}
	}
	after, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if after.Size() != info.Size() || !after.ModTime().Equal(info.ModTime()) {
		return nil, errors.New("PNG changed during validation")
	}
	return decoded, nil
}

// After DecodeConfig has validated IHDR, recognize the native writer's layout.
// For non-interlaced 8-bit RGB(A), any pixel byte is legal for filters 0..4.
// Verifying rows and checksums needs one scanline, without applying filters
// or converting RGB into a full RGBA image. Other layouts use image/png.
func checkRunnerPNG(f *os.File, size int64, width, height int) (bool, error) {
	var format [5]byte
	if _, err := f.ReadAt(format[:], 24); err != nil {
		return false, err
	}
	channels := 3
	switch format {
	case [5]byte{8, 2, 0, 0, 0}:
	case [5]byte{8, 6, 0, 0, 0}:
		channels = 4
	default:
		return false, nil
	}
	var header [8]byte
	offset := int64(33)
	for {
		if _, err := f.ReadAt(header[:], offset); err != nil {
			return false, err
		}
		length := int64(binary.BigEndian.Uint32(header[:4]))
		if length > 1<<31-1 {
			return false, png.FormatError("chunk length overflow")
		}
		end := offset + 12 + length
		if end > size {
			return false, io.ErrUnexpectedEOF
		}
		kind := string(header[4:])
		if kind != "tEXt" && kind != "IDAT" {
			return false, nil
		}
		if kind == "IDAT" {
			// Identify the single-IDAT layout before decompressing. In
			// particular, let image/png handle streams split across chunks.
			var tail [12]byte
			if _, err := f.ReadAt(tail[:], end); err != nil {
				return false, err
			}
			if string(tail[:]) != "\x00\x00\x00\x00IEND\xaeB\x60\x82" {
				return false, nil
			}
		}
		checksum := crc32.NewIEEE()
		checksum.Write(header[4:])
		payload := io.NewSectionReader(f, offset+8, length)
		data := io.TeeReader(payload, checksum)
		if kind == "tEXt" {
			if _, err := io.Copy(io.Discard, data); err != nil {
				return false, err
			}
		} else {
			if err := checkPNGRows(data, width*channels+1, height); err != nil {
				return false, err
			}
			// A nonstandard stream with trailing compressed data is left
			// to the standard decoder for its normal acceptance rules.
			if consumed, _ := payload.Seek(0, io.SeekCurrent); consumed != length {
				return false, nil
			}
		}
		var stored [4]byte
		if _, err := f.ReadAt(stored[:], end-4); err != nil {
			return false, err
		}
		if binary.BigEndian.Uint32(stored[:]) != checksum.Sum32() {
			return false, png.FormatError("invalid checksum")
		}
		if kind == "IDAT" {
			return true, nil
		}
		offset = end
	}
}

func checkPNGRows(data io.Reader, rowBytes, height int) error {
	r, err := zlib.NewReader(data)
	if err != nil {
		return err
	}
	defer r.Close()
	row := make([]byte, rowBytes)
	for range height {
		if _, err := io.ReadFull(r, row); err != nil {
			return err
		}
		if row[0] > 4 {
			return png.FormatError("invalid filter type")
		}
	}
	// Reading to EOF verifies the Adler-32 of the uncompressed bytes.
	if n, err := io.ReadFull(r, row[:1]); n != 0 || err != io.EOF {
		if err != nil {
			return err
		}
		return png.FormatError("too much pixel data")
	}
	return nil
}
