package manifest

import (
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/ollama/ollama/types/model"
)

type DownloadCleanup struct {
	RemovedFiles     int      `json:"removed_files"`
	RemovedBytes     int64    `json:"removed_bytes"`
	RetainedBlobs    int      `json:"retained_blobs"`
	DiscardedDigests []string `json:"-"`
}

// A crash can also leave the numeric temporary file used to atomically
// replace a part checkpoint. Do not match arbitrary .tmp suffixes.
var downloadPartSuffix = regexp.MustCompile(`^(?:-partial(?:-[0-9]+(?:\.[0-9]{1,10}\.tmp)?)?|\.tmp)$`)

// BlobArtifact identifies only files owned by a model download. An empty
// digest means the file is unrelated and must be left alone by cleanup.
func BlobArtifact(filename string) (digest string, partial bool) {
	const n = len("sha256-") + 64
	if len(filename) < n || !blobFilenamePattern.MatchString(filename[:n]) {
		return "", false
	}
	if len(filename) > n && !downloadPartSuffix.MatchString(filename[n:]) {
		return "", false
	}
	return NormalizeDigest(filename[:n]), len(filename) > n
}

// DiscardDownload removes only files recorded by this download's pin. The caller
// must exclude active downloads/imports until this operation returns.
func DiscardDownload(name model.Name) (result DownloadCleanup, err error) {
	if !name.IsFullyQualified() || !name.IsValid() {
		return result, errors.New("invalid model download name")
	}
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	name, info, err := findDownloadPinLocked(name)
	if err != nil || info == nil {
		return result, err
	}
	pinPath := downloadPinPath(name)
	if !info.Mode().IsRegular() || info.Size() > maxDownloadPinBytes {
		return result, errors.New("invalid download metadata")
	}
	file, err := os.Open(pinPath)
	if err != nil {
		return result, err
	}
	data, err := io.ReadAll(io.LimitReader(file, maxDownloadPinBytes+1))
	file.Close()
	if err != nil {
		return result, err
	}
	var pin downloadPin
	if len(data) > maxDownloadPinBytes || json.Unmarshal(data, &pin) != nil || len(pin.Digests) > 4096 || !strings.EqualFold(pin.Model, name.String()) {
		return result, errors.New("invalid download metadata")
	}
	digests := []string{}
	seen := map[string]bool{}
	for _, digest := range pin.Digests {
		if err := ValidateDigest(digest); err != nil {
			return result, err
		}
		digest = NormalizeDigest(digest)
		if !seen[digest] {
			digests = append(digests, digest)
			seen[digest] = true
		}
	}
	pin.Digests = digests
	retained, err := downloadPinnedBlobsLocked(name)
	if err != nil {
		return result, err
	}
	type candidate struct {
		path  string
		bytes int64
	}
	// Another download may need both the blob and its resume data. An
	// installed manifest only needs the published blob and its metadata.
	files := map[string][]candidate{}
	for _, digest := range pin.Digests {
		if _, pending := retained[digest]; !pending {
			files[digest] = nil
		}
	}
	if err := retainManifestBlobsLocked(retained); err != nil {
		return result, err
	}
	for _, digest := range pin.Digests {
		if _, used := retained[digest]; used {
			result.RetainedBlobs++
		}
	}
	// Look up artifacts for all unshared shards in one directory pass.
	// The store path is literal and filenames must match the pin exactly.
	if len(files) > 0 {
		root, err := BlobsPath("")
		if err != nil {
			return result, err
		}
		entries, err := os.ReadDir(root)
		if err != nil {
			return result, err
		}
		for _, entry := range entries {
			digest, partial := BlobArtifact(entry.Name())
			if _, owned := files[digest]; !owned {
				continue
			}
			if _, installed := retained[digest]; installed && !partial {
				continue
			}
			info, err := entry.Info()
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil {
				return result, err
			}
			if !info.Mode().IsRegular() {
				return result, errors.New("download artifact is not a regular file")
			}
			files[digest] = append(files[digest], candidate{filepath.Join(root, entry.Name()), info.Size()})
		}
	}
	for digest, candidates := range files {
		for _, candidate := range candidates {
			if err := os.Remove(candidate.path); errors.Is(err, os.ErrNotExist) {
				continue
			} else if err != nil {
				return result, err
			}
			result.RemovedFiles++
			result.RemovedBytes += candidate.bytes
		}
		if _, installed := retained[digest]; !installed {
			result.DiscardedDigests = append(result.DiscardedDigests, digest)
		}
	}
	if err := os.Remove(pinPath); err != nil && !errors.Is(err, os.ErrNotExist) {
		return result, err
	}
	return result, nil
}
