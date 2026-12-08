package mlx

import (
	"fmt"
	"strings"
	"sync"
)

var splitRowKernels sync.Map

func splitRowKernel(count int) *gpuKernel {
	if compiled, ok := splitRowKernels.Load(count); ok {
		return compiled.(*gpuKernel)
	}
	inputs := []string{"indices"}
	var cases strings.Builder
	for shard := range count {
		name := fmt.Sprintf("rows%d", shard)
		inputs = append(inputs, name)
		fmt.Fprintf(&cases, "case %d: out[i] = %s[local]; return;\n", shard, name)
	}
	body := `
if (i >= N * WIDTH) return;
auto id = indices[i / WIDTH];
auto local = (id % ROWS) * WIDTH + i % WIDTH;
switch (id < 0 ? -1 : id / ROWS) {
` + cases.String() + `
default: out[i] = static_cast<T>(0);
}
`
	kernel := &gpuKernel{
		name: fmt.Sprintf("gather_split_rows_%d", count), inputs: inputs, outputs: []string{"out"},
		metal: gpuSource{source: "auto i = thread_position_in_grid.x;\n" + body},
		cuda:  gpuSource{source: "auto i = blockIdx.x * blockDim.x + threadIdx.x;\n" + body},
	}
	stored, _ := splitRowKernels.LoadOrStore(count, kernel)
	return stored.(*gpuKernel)
}

// TryGatherSplitRows reads equally sized, row-major embedding shards without
// concatenating their weights. The caller owns the portable fallback.
func TryGatherSplitRows(indices *Array, shards []*Array) *Array {
	if len(shards) < 2 || len(shards) > 32 || indices.Size() == 0 || !GPUIsAvailable() {
		return nil
	}
	first := shards[0]
	if first == nil || first.NumDims() != 2 || first.Dim(0) == 0 || first.Dim(1) == 0 {
		return nil
	}
	rows, width := first.Dim(0), first.Dim(1)
	for _, s := range shards {
		if s == nil || s.NumDims() != 2 || s.Dim(0) != rows || s.Dim(1) != width || s.DType() != first.DType() {
			return nil
		}
	}
	const maxElements = 1<<31 - 1
	if indices.Size() > maxElements/width || rows > maxElements/width {
		return nil
	}
	size := indices.Size() * width
	shape := make([]int32, indices.NumDims()+1)
	for i, dim := range indices.Dims() {
		shape[i] = int32(dim)
	}
	shape[len(shape)-1] = int32(width)
	args := gpuLaunch{
		dtypes:  []gpuDTypeArg{{"T", first.DType()}},
		inputs:  append([]*Array{indices.AsType(DTypeInt64)}, shards...),
		ints:    []gpuIntArg{{"N", indices.Size()}, {"WIDTH", width}, {"ROWS", rows}},
		outputs: []gpuOutputSpec{{"out", shape, first.DType()}},
		grid:    [3]int{size, 1, 1}, threadGroup: [3]int{min(size, 256), 1, 1},
	}
	kernel := splitRowKernel(len(shards))
	if out, ok := kernel.applyCUDA(args); ok {
		return out[0]
	}
	if out, ok := kernel.applyMetal(args); ok {
		return out[0]
	}
	return nil
}
