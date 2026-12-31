package gguf

import (
	"maps"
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
	key    string
	model  *Model
	cost   int64
	limits arrayLimits
	// Cold admissions left before a reused header loses priority. Only
	// accessed under BlobCache.mu.
	priority uint8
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
	return c.lookup("model", strings.Join(paths, "\x00"), limit, func() (*Model, error) {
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
	m, err := c.lookup("part", path, limit, func() (*Model, error) {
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

func (c *BlobCache) lookup(kind, paths string, limit int, read func() (*Model, error)) (*Model, error) {
	// A cold read cannot know yet which other limits it can satisfy.
	// Keep the limit in the flight key only, sharing the same string.
	prefix := strconv.Itoa(limit)
	flightKey := prefix + "\x00" + kind + "\x00" + paths
	key := flightKey[len(prefix)+1:]
	result, err, _ := c.flights.Do(flightKey, func() (any, error) {
		if entry := c.touch(key, limit); entry != nil {
			if entry.current() {
				return entry.model, nil
			}
			c.discard(entry)
		}
		m, err := read()
		if err != nil {
			return nil, err
		}
		if cost := blobHeaderCost(m, len(flightKey)); cost > 0 {
			c.remember(&blobHeader{key: key, model: m, cost: cost, limits: m.kv.limits})
		}
		return m, nil
	})
	if err != nil {
		return nil, err
	}
	return result.(*Model).privateView(), nil
}

func (c *BlobCache) remember(entry *blobHeader) {
	c.mu.Lock()
	defer c.mu.Unlock()

	// A new header and the protected segment each cost at most half
	// the cache. Fill spare space from the most recent cold entries.
	older := c.recent
	c.recent[0] = entry
	remaining := blobHeaderBudget - entry.cost
	n, cold := 1, 0
	for _, old := range older {
		if old == nil {
			break
		}
		// Concurrent cold reads at different limits can produce the same
		// view. Charge and retain it only once.
		if old.key == entry.key && old.limits == entry.limits {
			continue
		}
		if old.priority > 0 {
			old.priority--
		}
		if old.priority > 0 {
			remaining -= old.cost
			c.recent[n] = old
			n++
		} else {
			older[cold] = old
			cold++
		}
	}
	for _, old := range older[:cold] {
		if n == len(c.recent) {
			break
		}
		if old.cost <= remaining {
			remaining -= old.cost
			c.recent[n] = old
			n++
		}
	}
	clear(c.recent[n:])
}

// Promote a reused header in place. Equivalent array limits have different
// singleflight keys and should still see it while a reader checks the files.
// Every reader validates the file identities outside the lock.
func (c *BlobCache) touch(key string, limit int) *blobHeader {
	c.mu.Lock()
	defer c.mu.Unlock()
	for i, e := range c.recent[:] {
		if e == nil {
			break
		}
		if e.key == key && e.limits.matches(limit) {
			copy(c.recent[1:i+1], c.recent[:i])
			c.recent[0] = e
			// Bound the protected segment on promotion. Age priority on
			// cold admissions to let a changed working set take over.
			if e.priority == 0 {
				slots, budget := len(c.recent)/2-1, blobHeaderBudget/2-e.cost
				for _, other := range c.recent[1:] {
					if other == nil {
						break
					}
					if other.priority == 0 {
						continue
					}
					if slots == 0 || other.cost > budget {
						other.priority = 0
						continue
					}
					slots--
					budget -= other.cost
				}
			}
			e.priority = uint8(2 * len(c.recent))
			return e
		}
	}
	return nil
}

func (c *BlobCache) discard(stale *blobHeader) {
	c.mu.Lock()
	defer c.mu.Unlock()
	// A concurrent lookup may already have replaced this exact entry.
	for i, entry := range c.recent[:] {
		if entry == stale {
			copy(c.recent[i:], c.recent[i+1:])
			c.recent[len(c.recent)-1] = nil
			return
		}
	}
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
	// Scalar values and zero-capacity empty arrays are immutable. Values()
	// builds its own map, so no caller can change the shared key table.
	if kv.limits.retained == 0 {
		return &view
	}
	kv.values = maps.Clone(m.kv.values)
	for k, v := range m.kv.values {
		if r := reflect.ValueOf(v.value); r.Kind() == reflect.Slice {
			cloned := reflect.MakeSlice(r.Type(), r.Len(), r.Len())
			reflect.Copy(cloned, r)
			v.value = cloned.Interface()
			kv.values[k] = v
		}
	}
	return &view
}
