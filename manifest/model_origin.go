package manifest

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/types/model"
)

func modelOriginPath(name model.Name) string {
	key := sha256.Sum256([]byte(strings.ToLower(name.LocalName().String())))
	return filepath.Join(envconfig.Models(), "metadata", fmt.Sprintf("model-origin-%x.json", key))
}

type ModelOriginRecord struct {
	Source       string                      `json:"source"`
	DownloadedAt time.Time                   `json:"downloaded_at,omitzero"`
	HuggingFace  *model.HuggingFaceSelection `json:"hugging_face,omitempty"`
}

// Allow three full paths including JSON escaping, without reading unbounded metadata.
const maxModelOriginBytes = 32 << 10

// ReadModelOrigin returns the provenance associated with the local model name.
func ReadModelOrigin(name model.Name) ModelOriginRecord {
	file, err := os.Open(modelOriginPath(name))
	if err != nil {
		return ModelOriginRecord{}
	}
	defer file.Close()
	var record ModelOriginRecord
	data, err := io.ReadAll(io.LimitReader(file, maxModelOriginBytes+1))
	if err != nil || len(data) > maxModelOriginBytes || json.Unmarshal(data, &record) != nil {
		return ModelOriginRecord{}
	}
	source := model.ParseName(record.Source)
	if !source.IsValid() || !source.LocalName().EqualFold(name.LocalName()) {
		return ModelOriginRecord{}
	}
	return record
}

// ModelOrigin is download provenance, never the local model's name.
func ModelOrigin(name model.Name) string {
	return ReadModelOrigin(name).Source
}

func SetModelOrigin(name model.Name, record ModelOriginRecord) error {
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	return setModelOriginLocked(name, record)
}

func setModelOriginLocked(name model.Name, record ModelOriginRecord) error {
	origin := model.ParseName(record.Source)
	if !name.IsValid() || !origin.IsValid() || !origin.LocalName().EqualFold(name.LocalName()) {
		return errors.New("invalid model origin")
	}
	data, err := json.Marshal(record)
	if err != nil {
		return err
	}
	if len(data) > maxModelOriginBytes {
		return errors.New("model origin is too large")
	}
	path := modelOriginPath(name)
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	file, err := os.CreateTemp(filepath.Dir(path), ".model-origin-*")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	if _, err := file.Write(data); err != nil {
		file.Close()
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	return os.Rename(file.Name(), path)
}

func ReleaseModelOrigin(name model.Name) error {
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	err := os.Remove(modelOriginPath(name))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

// LocalizeModelNames moves only manifest references; model blobs are untouched.
// Conflicting names are left intact and reported rather than overwritten.
func LocalizeModelNames() (int, error) {
	all, err := Manifests(false)
	if err != nil {
		return 0, err
	}
	count := 0
	for source := range all {
		target := source.LocalName()
		if SameLogicalName(source, target) {
			continue
		}
		if err := localizeModelName(source, target); err != nil {
			return count, err
		}
		count++
	}
	return count, nil
}

func localizeModelName(source, target model.Name) error {
	// Recheck both names under the same lock as publication and removal.
	// Otherwise a concurrent pull can be overwritten or unlinked.
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	data, _, err := readManifestSourceLocked(source)
	if err != nil {
		return err
	}
	existing, _, err := readManifestSourceLocked(target)
	switch {
	case errors.Is(err, os.ErrNotExist):
		if err := writeManifestDataLocked(target, data, true); err != nil {
			return err
		}
	case err != nil:
		return err
	case !bytes.Equal(data, existing):
		return fmt.Errorf("local model name conflict: %s", target.DisplayShortest())
	}
	// An identical tag may already have a downgrade anchor and a more
	// specific download origin. Both names share the local origin key.
	record := ReadModelOrigin(target)
	if record.Source == "" || existing == nil {
		record.Source = source.DisplayShortest()
		if err := setModelOriginLocked(target, record); err != nil {
			return err
		}
	}
	return removeNamedManifestPaths(source)
}
