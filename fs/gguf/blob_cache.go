package gguf

import (
	"os"
	"reflect"
	"strconv"
	"strings"
	"sync"

	"golang.org/x/sync/singleflight"
)

// BlobCache reuses validated metadata for content-addressed, immutable GGUF
// files. It holds no handles, weights or full tokenizer tables. Its zero value
// is ready to use. Ordinary mutable paths must use ReadModel instead.
type BlobCache struct {
	flights singleflight.Group
	mu      sync.Mutex
	recent  [8]*blobHeader // enough for two targets, projectors and drafters
}

type blobHeader struct {
	key     string
	model   *Model
	sources []os.FileInfo
}

// ReadModel checks all parts, in order, even on a cache hit. A replaced
// secondary shard must invalidate the complete logical model.
func (c *BlobCache) ReadModel(path string, limit int, shards ...string) (*Model, error) {
	if limit == 0 {
		limit = defaultMetadataArraySize
	}
	if limit < 0 || limit > defaultMetadataArraySize || len(shards) >= 64 {
		return ReadModel(path, limit, shards...)
	}
	paths := append([]string{path}, shards...)
	for _, p := range paths {
		if strings.IndexByte(p, 0) >= 0 {
			return nil, os.ErrInvalid
		}
	}
	key := strconv.Itoa(limit) + "\x00" + strings.Join(paths, "\x00")
	return c.lookup(key, paths, func(sources []os.FileInfo) (*Model, error) {
		return readModel(paths, limit, sources)
	})
}

// ReadFileMetadata is the physical-file counterpart to ReadModel for
// importers assembling arbitrary shard orders. A valid part is not a valid
// standalone model, so never satisfy a logical model lookup with this entry.
func (c *BlobCache) ReadFileMetadata(path string, limit int) (*Metadata, error) {
	if limit == 0 {
		limit = defaultMetadataArraySize
	}
	if limit < 0 || limit > defaultMetadataArraySize {
		return ReadFileMetadata(path, limit)
	}
	if strings.IndexByte(path, 0) >= 0 {
		return nil, os.ErrInvalid
	}
	key := "part\x00" + strconv.Itoa(limit) + "\x00" + path
	m, err := c.lookup(key, []string{path}, func(sources []os.FileInfo) (*Model, error) {
		md, err := ReadFileMetadata(path, limit)
		if err != nil {
			return nil, err
		}
		sources[0] = md.fileInfo
		return &Model{files: []string{path}, kv: md, tensors: Tensors{items: md.tensors, size: md.tensorBytes}, fileSize: uint64(md.fileInfo.Size())}, nil
	})
	if err != nil {
		return nil, err
	}
	return m.kv, nil
}

func (c *BlobCache) lookup(key string, paths []string, read func([]os.FileInfo) (*Model, error)) (*Model, error) {
	result, err, _ := c.flights.Do(key, func() (any, error) {
		entry := c.take(key)
		if entry == nil || !entry.current() {
			entry = &blobHeader{key: key, sources: make([]os.FileInfo, len(paths))}
			m, err := read(entry.sources)
			if err != nil {
				return nil, err
			}
			if !cacheableHeader(m, len(key)) {
				return m, nil
			}
			entry.model = m
		}
		c.mu.Lock()
		copy(c.recent[1:], c.recent[:])
		c.recent[0] = entry
		c.mu.Unlock()
		return entry.model, nil
	})
	if err != nil {
		return nil, err
	}
	return result.(*Model).privateView(), nil
}

// Singleflight serializes one key. Leave the lock free for other models
// while validating or reading the files.
func (c *BlobCache) take(key string) *blobHeader {
	c.mu.Lock()
	defer c.mu.Unlock()
	for i, e := range c.recent {
		if e != nil && e.key == key {
			copy(c.recent[i:], c.recent[i+1:])
			c.recent[len(c.recent)-1] = nil
			return e
		}
	}
	return nil
}

func (e *blobHeader) current() bool {
	for i, old := range e.sources {
		// Stat the open handle as on the initial read. In particular Windows
		// path-based Stat can defer looking up a file ID until after a rename.
		f, err := os.Open(e.model.files[i])
		if err != nil {
			return false
		}
		info, err := f.Stat()
		if f.Close() != nil || err != nil || !info.Mode().IsRegular() ||
			info.Size() != old.Size() || !info.ModTime().Equal(old.ModTime()) || !os.SameFile(info, old) {
			return false
		}
	}
	return true
}

// Conservatively charge descriptor storage, maps and primitive arrays. Skip
// oversized headers rather than keeping megabytes of templates or names.
func cacheableHeader(m *Model, keyLen int) bool {
	const budget = 512 << 10
	cost := 2*int64(keyLen) + 512*int64(len(m.files)) + 128*int64(cap(m.tensors.items)) + 192*int64(len(m.kv.values))
	for _, t := range m.tensors.items {
		cost += int64(len(t.Name))
	}
	for name, v := range m.kv.values {
		cost += int64(len(name))
		switch val := v.value.(type) {
		case string:
			cost += int64(len(val))
		case []string:
			cost += 16 * int64(cap(val))
			for _, s := range val {
				cost += int64(len(s))
			}
		default:
			if r := reflect.ValueOf(val); r.Kind() == reflect.Slice {
				cost += 8 * int64(r.Cap())
			}
		}
		if cost > budget {
			return false
		}
	}
	return cost <= budget
}

// Tensor accessors already return copies. Values and KeyValue.Any expose
// primitive slices, so each caller must have its own arrays.
func (m *Model) privateView() *Model {
	view, kv := *m, *m.kv
	view.kv = &kv
	kv.values = make(map[string]Value, len(m.kv.values))
	for k, v := range m.kv.values {
		if r := reflect.ValueOf(v.value); r.Kind() == reflect.Slice {
			cloned := reflect.MakeSlice(r.Type(), r.Len(), r.Len())
			reflect.Copy(cloned, r)
			v.value = cloned.Interface()
		}
		kv.values[k] = v
	}
	return &view
}
