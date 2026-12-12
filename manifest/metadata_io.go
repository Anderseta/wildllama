package manifest

import (
	"errors"
	"io"
	"os"
)

// MaxMetadataBytes covers the manifest and the small model configuration.
// It does not apply to tensor files, tokenizers or other model payloads.
// Resolving a digest can point to any blob, including multi-GiB weights.
const MaxMetadataBytes = 64 << 20

var ErrMetadataTooLarge = errors.New("model metadata exceeds 64 MiB")

// ReadMetadata bounds the actual bytes even for chunked or growing sources.
func ReadMetadata(r io.Reader, size int64) ([]byte, error) {
	return readMetadataLimit(r, size, MaxMetadataBytes)
}

func readMetadataLimit(r io.Reader, size, limit int64) ([]byte, error) {
	if size > limit {
		return nil, ErrMetadataTooLarge
	}
	data, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, ErrMetadataTooLarge
	}
	return data, nil
}

func openMetadataFile(path string) (*os.File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	fi, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	if fi.Size() > MaxMetadataBytes {
		f.Close()
		return nil, ErrMetadataTooLarge
	}
	return f, nil
}

func ReadMetadataFile(path string) ([]byte, error) {
	f, err := openMetadataFile(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return ReadMetadata(f, -1)
}
