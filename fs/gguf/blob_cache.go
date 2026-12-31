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
	recent  [32]*blobHeader
}

// Share the previous eight 512 KiB slots. A catalog with more than eight
// small targets, projectors and drafters otherwise misses on every pass.
const blobHeaderBudget = 4 << 20

type blobHeader struct {
	key   string
	model *Model
	cost  int64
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
	return c.lookup(key, func() (*Model, error) {
		return readModel(paths, limit)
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
	m, err := c.lookup(key, func() (*Model, error) {
		md, err := ReadFileMetadata(path, limit)
		if err != nil {
			return nil, err
		}
		return &Model{
			files: []string{path}, sources: SourceSnapshot{parts: []os.FileInfo{md.fileInfo}},
			kv: md, tensors: Tensors{items: md.tensors, size: md.tensorBytes}, fileSize: uint64(md.fileInfo.Size()),
		}, nil
	})
	if err != nil {
		return nil, err
	}
	return m.kv, nil
}

func (c *BlobCache) lookup(key string, read func() (*Model, error)) (*Model, error) {
	result, err, _ := c.flights.Do(key, func() (any, error) {
		entry := c.take(key)
		if entry == nil || !entry.current() {
			m, err := read()
			if err != nil {
				return nil, err
			}
			cost := blobHeaderCost(m, len(key))
			if cost == 0 {
				return m, nil
			}
			entry = &blobHeader{key: key, model: m, cost: cost}
		}
		c.remember(entry)
		return entry.model, nil
	})
	if err != nil {
		return nil, err
	}
	return result.(*Model).privateView(), nil
}

func (c *BlobCache) remember(entry *blobHeader) {
	c.mu.Lock()
	defer c.mu.Unlock()
	remaining := blobHeaderBudget - entry.cost
	n := 0
	for n < len(c.recent)-1 && c.recent[n] != nil && c.recent[n].cost <= remaining {
		remaining -= c.recent[n].cost
		n++
	}
	copy(c.recent[1:], c.recent[:n])
	c.recent[0] = entry
	clear(c.recent[n+1:])
}

// Singleflight serializes one key. Leave the lock free for other models
// while validating or reading the files.
func (c *BlobCache) take(key string) *blobHeader {
	c.mu.Lock()
	defer c.mu.Unlock()
	for i, e := range c.recent {
		if e == nil {
			break
		}
		if e.key == key {
			copy(c.recent[i:], c.recent[i+1:])
			c.recent[len(c.recent)-1] = nil
			return e
		}
	}
	return nil
}

func (e *blobHeader) current() bool {
	for i, old := range e.model.sources.parts {
		// Stat the open handle as on the initial read. In particular Windows
		// path-based Stat can defer looking up a file ID until after a rename.
		f, err := os.Open(e.model.files[i])
		if err != nil {
			return false
		}
		info, err := f.Stat()
		if f.Close() != nil || err != nil || !info.Mode().IsRegular() || !sameSource(info, old) {
			return false
		}
	}
	return true
}

// Keep the old limit on keys, templates and arrays. Only descriptor-heavy
// models can use more, and no single entry may occupy over half the cache.
func blobHeaderCost(m *Model, keyLen int) int64 {
	cost := 2*int64(keyLen) + 512*int64(len(m.files)) + 192*int64(len(m.kv.values))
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
		if cost > 512<<10 {
			return 0
		}
	}
	if cost > 512<<10 {
		return 0
	}
	cost += 128 * int64(cap(m.tensors.items))
	if cost > blobHeaderBudget/2 {
		return 0
	}
	for i := range m.tensors.items {
		cost += int64(len(m.tensors.items[i].Name))
		if cost > blobHeaderBudget/2 {
			return 0
		}
	}
	return cost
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
