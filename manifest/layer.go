package manifest

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"time"
)

type Layer struct {
	MediaType string `json:"mediaType"`
	Digest    string `json:"digest"`
	Size      int64  `json:"size"`
	From      string `json:"from,omitempty"`
	Name      string `json:"name,omitempty"` // tensor name, e.g., "text_encoder/model.embed_tokens.weight"
	Status    string `json:"-"`
}

const (
	MediaTypeImageTensor = "application/vnd.ollama.image.tensor"
	MediaTypeImageJSON   = "application/vnd.ollama.image.json"
	MediaTypeImageDraft  = "application/vnd.ollama.image.draft"

	MediaTypeImageModel     = "application/vnd.ollama.image.model"
	MediaTypeImageProjector = "application/vnd.ollama.image.projector"
	MediaTypeImageAdapter   = "application/vnd.ollama.image.adapter"
	MediaTypeImageEmbed     = "application/vnd.ollama.image.embed"
	MediaTypeImageTemplate  = "application/vnd.ollama.image.template"
	MediaTypeImageSystem    = "application/vnd.ollama.image.system"
	MediaTypeImageLicense   = "application/vnd.ollama.image.license"
	MediaTypeImageParams    = "application/vnd.ollama.image.params"
	MediaTypeImageMessages  = "application/vnd.ollama.image.messages"

	MediaTypeImageConfig = "application/vnd.docker.container.image.v1+json"
)

func NewLayer(r io.Reader, mediatype string) (Layer, error) {
	return newLayer(r, mediatype, "")
}

var ErrLayerDigestMismatch = errors.New("digest mismatch")

// ImportLayer publishes a missing or damaged blob only after the new bytes
// match the requested digest. Never remove a mismatched upload by digest:
// that name may already be shared by unrelated models.
func ImportLayer(r io.Reader, mediatype, expected string) (Layer, error) {
	if err := ValidateDigest(expected); err != nil {
		return Layer{}, err
	}
	return newLayer(r, mediatype, NormalizeDigest(expected))
}

func newLayer(r io.Reader, mediatype, expected string) (Layer, error) {
	blobs, err := BlobsPath("")
	if err != nil {
		return Layer{}, err
	}

	temp, err := os.CreateTemp(blobs, "sha256-")
	if err != nil {
		return Layer{}, err
	}
	defer os.Remove(temp.Name())
	defer temp.Close() // Windows requires the handle to close before removing a failed download or import.

	sha256sum := sha256.New()
	n, err := io.Copy(io.MultiWriter(temp, sha256sum), r)
	if err != nil {
		return Layer{}, err
	}

	if err := temp.Close(); err != nil {
		return Layer{}, err
	}

	digest := fmt.Sprintf("sha256:%x", sha256sum.Sum(nil))
	if expected != "" && digest != expected {
		return Layer{}, fmt.Errorf("%w, expected %q, got %q", ErrLayerDigestMismatch, expected, digest)
	}
	return publishLayer(temp.Name(), mediatype, digest, n, expected != "")
}

func NewLayerFromFile(path, mediatype string) (Layer, error) {
	f, err := os.Open(path)
	if err != nil {
		return Layer{}, err
	}

	sha256sum := sha256.New()
	n, err := io.Copy(sha256sum, f)
	if err != nil {
		f.Close()
		return Layer{}, err
	}
	if err := f.Close(); err != nil {
		return Layer{}, err
	}

	digest := fmt.Sprintf("sha256:%x", sha256sum.Sum(nil))
	return publishLayer(path, mediatype, digest, n, false)
}

func publishLayer(path, mediatype, digest string, size int64, replace bool) (Layer, error) {
	blob, err := BlobsPath(digest)
	if err != nil {
		return Layer{}, err
	}

	fi, err := os.Stat(blob)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return Layer{}, err
	}
	if err == nil && !fi.Mode().IsRegular() {
		return Layer{}, fmt.Errorf("layer %s is not a regular file", digest)
	}
	status := "using existing layer"
	// A previous file may be corrupt even when its length is correct. Only
	// deduplicate a fresh import after checking the existing bytes too.
	replace = replace || err != nil || fi.Size() != size
	if !replace {
		err = checkBlobDigest(blob, digest)
		if err != nil && !errors.Is(err, ErrLayerDigestMismatch) && !errors.Is(err, os.ErrNotExist) {
			return Layer{}, err
		}
		replace = err != nil
	}
	if replace {
		status = "creating new layer"
		if err := os.Rename(path, blob); err != nil {
			return Layer{}, err
		}
		if err := os.Chmod(blob, 0o644); err != nil {
			return Layer{}, err
		}
	}
	if err := touchLayer(blob); err != nil {
		return Layer{}, err
	}

	return Layer{
		MediaType: mediatype,
		Digest:    digest,
		Size:      size,
		Status:    fmt.Sprintf("%s %s", status, digest),
	}, nil
}

// LayerTouchInterval coalesces references to immutable GGUF weights.
// Pruning must allow this interval in addition to its publication grace.
const LayerTouchInterval = time.Minute

func NewLayerFromLayer(digest, mediatype, from string) (Layer, error) {
	if digest == "" {
		return Layer{}, errors.New("creating new layer from layer with empty digest")
	}

	blob, err := BlobsPath(digest)
	if err != nil {
		return Layer{}, err
	}

	fi, err := os.Stat(blob)
	if err != nil {
		return Layer{}, err
	}
	if !fi.Mode().IsRegular() {
		return Layer{}, fmt.Errorf("layer %s is not a regular file", digest)
	}
	// Changing mtime on every profile save invalidates the validated GGUF
	// header and draft identity even though the content is unchanged.
	weight := mediatype == MediaTypeImageModel || mediatype == MediaTypeImageDraft || mediatype == MediaTypeImageProjector
	if age := time.Since(fi.ModTime()); !weight || age < 0 || age >= LayerTouchInterval {
		if err := touchLayer(blob); err != nil {
			return Layer{}, err
		}
	}

	return Layer{
		MediaType: mediatype,
		Digest:    digest,
		Size:      fi.Size(),
		From:      from,
		Status:    fmt.Sprintf("using existing layer %s", digest),
	}, nil
}

func touchLayer(path string) error {
	now := time.Now()
	return os.Chtimes(path, now, now)
}

func (l *Layer) Open() (io.ReadSeekCloser, error) {
	if l.Digest == "" {
		return nil, errors.New("opening layer with empty digest")
	}

	blob, err := BlobsPath(l.Digest)
	if err != nil {
		return nil, err
	}

	return os.Open(blob)
}

// DecodeJSON reads one complete metadata document. Close the file here so
// callers walking many layers do not hold every handle until the walk ends.
func (l *Layer) DecodeJSON(dst any) (err error) {
	f, err := l.Open()
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := f.Close(); err == nil {
			err = closeErr
		}
	}()
	dec := json.NewDecoder(f)
	if err := dec.Decode(dst); err != nil {
		return err
	}
	// Token checks for more input without decoding a second full document.
	if _, err := dec.Token(); err != io.EOF {
		return errors.New("unexpected data after layer JSON")
	}
	return nil
}

func (l *Layer) Remove() error {
	if l.Digest == "" {
		return nil
	}

	_, err := RemoveUnreferencedBlobs(l.Digest)
	return err
}
