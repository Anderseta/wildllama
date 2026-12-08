package qwen4_exp

import (
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// The raw history owns the prefix snapshots. A pooled block is derived state
// and is valid only while every raw position in the block is unchanged.
type qsaCache struct {
	*cache.KVCache
	scope  *mlx.Scope
	pooled *mlx.Array
	groups int
	ratio  int
}

func newQSACache(ratio int32) *qsaCache {
	return &qsaCache{KVCache: cache.NewKVCache(), scope: mlx.NewScope(), ratio: int(ratio)}
}

func (c *qsaCache) compressedKeys(h *nn.KVHistory, indexer *attentionIndexer, rope *qsaRotary) *mlx.Array {
	end := c.Offset() / c.ratio
	if end == 0 {
		return qsaCompressedKeys(h.K(), h.V(), indexer, rope, 0)
	}
	if end > c.groups {
		fresh := qsaCompressedKeys(h.K(), h.V(), indexer, rope, c.groups)
		if c.pooled == nil || end > c.pooled.Dim(2) {
			const step = 256
			capacity := ((end + step - 1) / step) * step
			if c.pooled == nil {
				c.pooled = mlx.Zeros(fresh.DType(), fresh.Dim(0), fresh.Dim(1), capacity, fresh.Dim(3))
				c.scope.Attach(c.pooled)
			} else {
				more := mlx.Zeros(fresh.DType(), fresh.Dim(0), fresh.Dim(1), capacity-c.pooled.Dim(2), fresh.Dim(3))
				c.pooled.Set(c.pooled.Concatenate(2, more))
			}
		}
		c.pooled.Set(c.pooled.SliceUpdate(fresh, mlx.Slice(), mlx.Slice(), mlx.Slice(c.groups, end), mlx.Slice()))
		c.groups = end
	}
	return c.pooled.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, end), mlx.Slice())
}

func (c *qsaCache) State() []*mlx.Array {
	state := c.KVCache.State()
	if c.pooled != nil {
		state = append(state, c.pooled)
	}
	return state
}

func (c *qsaCache) Restore(snapshot cache.Snapshot, target int) bool {
	if !c.KVCache.Restore(snapshot, target) {
		return false
	}
	if snapshot == nil {
		c.groups = min(c.groups, target/c.ratio)
	} else {
		// Restoring a branch may replace rows even at the same offset.
		c.groups = 0
	}
	return true
}

func (c *qsaCache) Free() {
	c.KVCache.Free()
	c.scope.Close()
	c.pooled = nil
	c.groups = 0
}
