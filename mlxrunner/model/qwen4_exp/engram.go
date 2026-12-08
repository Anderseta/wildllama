package qwen4_exp

import (
	"math"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/nn"
)

var weightedStreamRMSNorm = mlx.Compile3("Qwen4StreamRMSNorm", func(x, weight, eps *mlx.Array) *mlx.Array {
	values := x.AsType(mlx.DTypeFloat32)
	meanSquare := mlx.Mean(mlx.Mul(values, values), -1, true)
	invRMS := mlx.Div(mlx.NewScalarArray(1), mlx.Add(meanSquare, eps).Sqrt())
	return mlx.Mul(mlx.Mul(values, invRMS), weight.AsType(mlx.DTypeFloat32)).AsType(x.DType())
}, mlx.Shapeless())

func (n *streamRMSNorm) Forward(x *mlx.Array, eps float32) *mlx.Array {
	originalShape := x.Dims()
	if originalShape[len(originalShape)-1] == n.Weight.Size() {
		shape := append([]int(nil), originalShape[:len(originalShape)-1]...)
		shape = append(shape, n.Weight.Dim(0), n.Weight.Dim(1))
		x = x.Reshape(shape...)
	}
	normalized := weightedStreamRMSNorm(x, n.Weight, mlx.FromValue(eps))
	return normalized.Reshape(originalShape...)
}

func (p *PLE) hashes(b *batch.Batch, history *mlx.Array, cfg *Config) (*mlx.Array, *mlx.Array) {
	tokens := b.InputIDs.AsType(mlx.DTypeInt64)
	joined := mlx.Concatenate([]*mlx.Array{history, tokens}, 1)
	length := b.InputIDs.Dim(1)
	shifts := make([]*mlx.Array, cfg.NGramSize)
	eos := mlx.FromValues([]int64{cfg.EOSTokenID}, 1)
	for k := range cfg.NGramSize {
		start := int(cfg.NGramSize - 1 - k)
		shifts[k] = mlx.SliceStartStop(joined,
			[]int32{0, int32(start)},
			[]int32{int32(joined.Dim(0)), int32(start + length)},
		)
		for previous := int32(1); previous <= k; previous++ {
			boundary := mlx.SliceStartStop(joined,
				[]int32{0, cfg.NGramSize - 1 - previous},
				[]int32{int32(joined.Dim(0)), cfg.NGramSize - 1 - previous + int32(length)},
			)
			shifts[k] = mlx.Where(boundary.Equal(eos), eos, shifts[k])
		}
	}

	terms := mlx.Mul(mlx.Stack(shifts, 2), p.LayerMultipliers)
	mixes := make([]*mlx.Array, 0, cfg.NGramSize-1)
	mix := terms.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(0, 1))
	for ngram := int32(2); ngram <= cfg.NGramSize; ngram++ {
		k := int(ngram - 1)
		mix = mix.BitwiseXor(terms.Slice(mlx.Slice(), mlx.Slice(), mlx.Slice(k, k+1)))
		mixes = append(mixes, mix)
	}
	grouped := mlx.Stack(mixes, 2)
	moduli := p.HeadVocabSizes.Reshape(int(cfg.NGramSize-1), int(cfg.HeadsPerNGram))
	hashes := grouped.Remainder(moduli).Reshape(tokens.Dim(0), length, p.HeadVocabSizes.Size())
	return mlx.Add(hashes, p.HeadOffsets), joined
}

func (p *PLE) lookup(globalIDs *mlx.Array) *mlx.Array {
	if len(p.EmbeddingShards) == 1 {
		return p.EmbeddingShards[0].Forward(globalIDs)
	}
	if mlx.GPUIsAvailable() {
		if rows := p.gatherShards(globalIDs); rows != nil {
			return rows
		}
	}
	rows := mlx.FromValues([]int64{int64(p.ShardRows)}, 1)
	shardIDs := globalIDs.FloorDivide(rows)
	localIDs := globalIDs.Remainder(rows)
	zeroID := mlx.FromValues([]int64{0}, 1)

	// Portable fallback for CPU or independently quantized shard formats.
	var result *mlx.Array
	for i, embedding := range p.EmbeddingShards {
		mask := shardIDs.Equal(mlx.FromValues([]int64{int64(i)}, 1))
		indices := mlx.Where(mask, localIDs, zeroID)
		values := embedding.Forward(indices)
		values = mlx.Mul(values, mlx.ExpandDims(mask, -1).AsType(values.DType()))
		if result == nil {
			result = values
		} else {
			result = mlx.Add(result, values)
		}
	}
	return result
}

func (p *PLE) gatherShards(ids *mlx.Array) *mlx.Array {
	weights := make([]*mlx.Array, 0, len(p.EmbeddingShards))
	switch first := p.EmbeddingShards[0].(type) {
	case *nn.Embedding:
		for _, shard := range p.EmbeddingShards {
			e, ok := shard.(*nn.Embedding)
			if !ok {
				return nil
			}
			weights = append(weights, e.Weight)
		}
		return mlx.TryGatherSplitRows(ids, weights)
	case *nn.QuantizedEmbedding:
		scales := make([]*mlx.Array, 0, len(p.EmbeddingShards))
		var biases []*mlx.Array
		for _, shard := range p.EmbeddingShards {
			e, ok := shard.(*nn.QuantizedEmbedding)
			if !ok || e.Mode != first.Mode || e.Bits != first.Bits || e.GroupSize != first.GroupSize ||
				e.GlobalScale != first.GlobalScale || (e.QBiases == nil) != (first.QBiases == nil) {
				return nil
			}
			weights = append(weights, e.Weight)
			scales = append(scales, e.Scales)
			if e.QBiases != nil {
				biases = append(biases, e.QBiases)
			}
		}
		w, s := mlx.TryGatherSplitRows(ids, weights), mlx.TryGatherSplitRows(ids, scales)
		if w == nil || s == nil {
			return nil
		}
		var b *mlx.Array
		if len(biases) > 0 {
			b = mlx.TryGatherSplitRows(ids, biases)
			if b == nil {
				return nil
			}
		}
		return mlx.Dequantize(w, s, b, first.GroupSize, first.Bits, first.Mode, first.GlobalScale)
	default:
		return nil
	}
}

// Forward implements the published Engram dataflow against the checkpoint's
// fused four-stream projections and split embedding table.
func (p *PLE) Forward(hidden *mlx.Array, b *batch.Batch, tokens *engramCache, cfg *Config) *mlx.Array {
	dims := hidden.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	streams := mlx.Reshape(hidden, B, L, cfg.HCCount, cfg.HiddenSize)

	hashes, tokenWindow := p.hashes(b, tokens.get(b), cfg)
	embeddings := p.lookup(hashes)
	embeddings = mlx.Reshape(embeddings, B, L, cfg.HiddenSize)

	key := mlx.Reshape(p.KeyProj.Forward(embeddings), B, L, cfg.HCCount, cfg.HiddenSize)
	key = p.NormKey.Forward(key, cfg.RMSNormEps)
	query := p.NormQuery.Forward(streams, cfg.RMSNormEps)
	gate := mlx.DivScalar(mlx.Sum(mlx.Mul(key, query), -1, false), float32(math.Sqrt(float64(cfg.HiddenSize))))
	gate = mlx.Mul(mlx.Maximum(gate.Abs(), mlx.NewScalarArray(1e-6)).Sqrt(), gate.Sign())
	gate = mlx.ExpandDims(mlx.Sigmoid(gate), -1)

	value := mlx.ExpandDims(p.ValueProj.Forward(embeddings), 2)
	value = mlx.Mul(gate, value)
	convInput := p.NormConv.Forward(value, cfg.RMSNormEps)
	convInput = mlx.Reshape(convInput, B, L, cfg.HCCount*cfg.HiddenSize)
	convHistory := tokens.getConvHistory(b, convInput.DType())
	convWindow := convHistory.Concatenate(1, convInput)
	conv := p.Conv.Forward(convWindow)
	conv = mlx.Reshape(mlx.SiLU(conv), B, L, cfg.HCCount, cfg.HiddenSize)

	tokens.put(b, tokenWindow, convWindow)
	return mlx.Reshape(mlx.Add(value, conv), B, L, cfg.HCCount*cfg.HiddenSize).AsType(hidden.DType())
}
