package server

import (
	"slices"
	"sync"
)

// Cache parsing, not reads. An exact match on the file contents also handles
// in-place repairs with identical timestamps, aliases and shared projectors.
// No file handle, model configuration or weight data is retained here.
const ggufMetadataBudget = 2 << 20

var recentGGUFMetadata ggufMetadataCache

type ggufMetadataCache struct {
	mu    sync.RWMutex
	items map[string]ggufMetadata
	queue [32]struct {
		key  string
		cost int
	}
	first, used int
}

func (c *ggufMetadataCache) decode(data []byte) (ggufMetadata, error) {
	// Tiny descriptors are cheap to parse. Large files and deeply nested
	// values use the ordinary decoder without taking over the cache.
	if len(data) < 1024 || len(data) > ggufMetadataBudget/8 {
		return decodeGGUFMetadata(data)
	}
	c.mu.RLock()
	md, hit := c.items[string(data)]
	c.mu.RUnlock()
	if !hit {
		decoded, err := decodeGGUFMetadata(data)
		if err != nil {
			return ggufMetadata{}, err
		}
		overhead := len(data) + 256
		cost, fits := metadataValueBytes(&decoded, ggufMetadataBudget/4-overhead)
		if !fits {
			return decoded, nil
		}
		c.store(data, decoded, cost+overhead)
		md = decoded
	}
	// Every caller gets its own mutable maps, arrays and omitted-key list.
	md.KV = cloneAnyMap(md.KV)
	md.Omitted = slices.Clone(md.Omitted)
	return md, nil
}

func (c *ggufMetadataCache) store(data []byte, md ggufMetadata, cost int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, ok := c.items[string(data)]; ok {
		return
	}
	if c.items == nil {
		c.items = make(map[string]ggufMetadata)
	}
	for len(c.items) == len(c.queue) || c.used+cost > ggufMetadataBudget {
		old := &c.queue[c.first]
		delete(c.items, old.key)
		c.used -= old.cost
		old.key, old.cost = "", 0
		c.first = (c.first + 1) % len(c.queue)
	}
	key := string(data)
	entry := &c.queue[(c.first+len(c.items))%len(c.queue)]
	entry.key, entry.cost = key, cost
	c.items[key] = md
	c.used += cost
}
