package gguf

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"iter"
	"math"
	"os"
	"reflect"
	"slices"
	"strings"
)

// Model is the metadata view of a logical GGUF model. A model may span
// multiple files, but callers see one set of key-values and tensors.
type Model struct {
	files    []string
	sources  SourceSnapshot
	fileSize uint64
	kv       *Metadata
	tensors  Tensors
}

// SourceSnapshot identifies the ordered files whose headers were validated.
// Retaining a snapshot keeps neither file handles nor tensor tables alive.
type SourceSnapshot struct {
	parts []os.FileInfo
}

// Sources returns a snapshot taken from the open handles at metadata read time.
func (m *Model) Sources() SourceSnapshot {
	if m == nil {
		return SourceSnapshot{}
	}
	return m.sources
}

// Equal requires the same file identity, size and modification time per part.
func (s SourceSnapshot) Equal(other SourceSnapshot) bool {
	return len(s.parts) != 0 && slices.EqualFunc(s.parts, other.parts, sameSource)
}

func sameSource(a, b os.FileInfo) bool {
	return a.Size() == b.Size() && a.ModTime().Equal(b.ModTime()) && os.SameFile(a, b)
}

// SplitLayout checks global model properties repeated by GGUF splitters.
// Parts with no architecture or only split metadata are valid. Remember each
// value independently, even when it first appears after the primary file.
type SplitLayout struct {
	architecture string
	kind         string
	fileType     FileType
	hasType      bool
	expertLayers map[string]expertShape
	tables       [len(splitLayers)]*layerSignature
	fields       [len(splitFields)]struct {
		value uint64
		set   bool
	}
}

const (
	expertCountField = iota
	expertGroupField
	expertGroupUsedField
)

var splitFields = [...]string{
	expertCountField:     "expert_count",
	expertGroupField:     "expert_group_count",
	expertGroupUsedField: "expert_group_used_count",
	"block_count", "embedding_length", "expert_shared_count", "expert_shared_feed_forward_length", "expert_latent_length",
	"context_length", "full_attention_interval", "nextn_predict_layers", "attention.sliding_window",
	"attention.indexer.key_length", "attention.indexer.top_k", "attention.indexer.head_count",
	"hyper_connection.count", "hyper_connection.low_rank",
	"attention.kv_lora_rank", "rope.dimension_count", "attention.key_length_mla", "attention.value_length_mla",
	"ssm.conv_kernel", "ssm.inner_size", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank",
	"ple.conv_kernel", "ple.ngram_size", "ple.heads_per_ngram", "embedding_length_per_layer_input",
}

// These values determine routing, KV and recurrent allocations. Splitters commonly
// omit them in secondary parts, but a repeated declaration must agree with
// the primary even when the caller did not request the full layer tables.
const expertRoutingIndex = 0

var splitLayers = [...]string{
	expertRoutingIndex: "expert_used_count",
	"attention.head_count", "attention.head_count_kv",
	"attention.key_length", "attention.value_length",
	"attention.compress_ratios", "attention.recurrent_layers", "attention.sliding_window_pattern",
	"feed_forward_length", "expert_feed_forward_length",
}

const maxSignatureLayers = 4096

func needsLayerSignature(key string) bool {
	for _, name := range splitLayers {
		if strings.HasSuffix(key, "."+name) {
			return true
		}
	}
	return false
}

// A scalar applies to every layer. Normalize integer widths and signedness
// so an equivalent constant table can match it, while preserving order for
// heterogeneous MoE layers. No tokenizer or tensor payload is hashed.
type layerSignature struct {
	layers    uint64 // zero for scalar declarations
	low, high uint64
	digest    [sha256.Size]byte
}

func (s *layerSignature) matches(other *layerSignature) bool {
	return s.low == other.low && s.high == other.high &&
		(s.layers == 0 || other.layers == 0 || *s == *other)
}

func summarizeLayers(v Value, key string) *layerSignature {
	if skipped, ok := v.Any().(skippedArray); ok {
		return skipped.signature
	}
	// Both masks accept booleans and integer flags. A sliding window can
	// also declare an integer period instead of a per-layer mask.
	recurrent := strings.HasSuffix(key, "attention.recurrent_layers")
	mask := recurrent || strings.HasSuffix(key, "attention.sliding_window_pattern")
	read := func(i, layers uint64) (uint64, bool) {
		if mask {
			switch values := v.Any().(type) {
			case bool:
				if values {
					return 1, true
				}
				return 0, true
			case []bool:
				if values[i] {
					return 1, true
				}
				return 0, true
			}
		}
		n, ok := v.LayerUint(i, layers)
		return n, ok && (!recurrent || n <= 1)
	}
	r := reflect.ValueOf(v.Any())
	if r.Kind() != reflect.Slice {
		n, ok := read(0, 1)
		if !ok {
			return nil
		}
		return &layerSignature{low: n, high: n}
	}
	n := uint64(r.Len())
	if n == 0 || n > maxSignatureLayers {
		return nil
	}
	table := &layerSignature{layers: n, low: math.MaxUint64}
	data := make([]byte, 0, n*8)
	for i := range n {
		used, ok := read(i, n)
		if !ok {
			return nil
		}
		table.low, table.high = min(table.low, used), max(table.high, used)
		data = binary.LittleEndian.AppendUint64(data, used)
	}
	table.digest = sha256.Sum256(data)
	return table
}

func (s *SplitLayout) Check(m *Metadata) error {
	if arch := m.Architecture(); arch != "unknown" && arch != "" {
		if s.architecture != "" && arch != s.architecture {
			return fmt.Errorf("architecture %q does not match %q", arch, s.architecture)
		}
		s.architecture = arch
	}
	if kind := m.Kind(); kind != "unknown" && kind != "" {
		if s.kind != "" && s.kind != kind {
			return fmt.Errorf("general.type %q does not match %q", kind, s.kind)
		}
		s.kind = kind
	}
	if ft := m.FileType(); ft != FileTypeUnknown {
		if s.hasType && ft != s.fileType {
			return fmt.Errorf("file type %s does not match %s", ft, s.fileType)
		}
		s.fileType, s.hasType = ft, true
	}
	// A secondary file may repeat architecture-qualified keys without
	// repeating general.architecture. Use the known model prefix in that case.
	if s.architecture != "" {
		if err := m.checkSplitAliases(s.architecture); err != nil {
			return err
		}
	}
	field := func(key string) KeyValue {
		if s.architecture != "" {
			return m.ExactKeyValue(s.architecture + "." + key)
		}
		return m.KeyValue(key)
	}
	parts := m.Uint("split.count")
	split := parts > 1
	for i, key := range splitLayers {
		if !split && i != expertRoutingIndex {
			continue
		}
		decl := field(key)
		if !decl.Valid() {
			continue
		}
		table := summarizeLayers(decl.Value, key)
		if table == nil {
			return fmt.Errorf("invalid %s", key)
		}
		old := s.tables[i]
		if old != nil && !old.matches(table) {
			return fmt.Errorf("%s differs between shards", key)
		}
		if old == nil || table.layers > 0 {
			s.tables[i] = table
		}
	}
	for i, key := range splitFields {
		if !split && i > expertGroupUsedField && key != "block_count" && key != "embedding_length" {
			continue
		}
		declaration := field(key)
		f := &s.fields[i]
		if declaration.Valid() {
			value, ok := declaration.nonnegativeUint()
			if !ok {
				return fmt.Errorf("invalid %s", key)
			}
			if f.set && f.value != value {
				return fmt.Errorf("%s %d does not match %d", key, value, f.value)
			}
			f.value, f.set = value, true
		}
		if !f.set {
			continue
		}
		switch key {
		case "block_count":
			// A table and the block count can arrive in either order.
			for i, table := range s.tables {
				if table != nil && table.layers != 0 && table.layers != f.value {
					return fmt.Errorf("%s has %d entries for %d layers", splitLayers[i], table.layers, f.value)
				}
			}
		case "expert_count":
			if r := s.tables[expertRoutingIndex]; r != nil && r.high > f.value {
				return fmt.Errorf("expert_used_count %d exceeds expert_count %d", r.high, f.value)
			}
		}
	}
	// Match the native loader's grouped routing constraints. Partial shards
	// can supply the group count and active group count independently.
	experts, groups, used := s.fields[expertCountField], s.fields[expertGroupField], s.fields[expertGroupUsedField]
	if groups.value > 0 && experts.set && (groups.value >= experts.value || experts.value%groups.value != 0) {
		return fmt.Errorf("invalid expert_group_count %d for expert_count %d", groups.value, experts.value)
	}
	// Import and launch both check ordered parts. A late header can
	// supply counts for a router or bank stored in an earlier part.
	last := !split || m.Uint("split.no") == parts-1
	requireActive := last && experts.set && s.architecture == "nemochonk"
	if groups.value > 1 && (used.set || requireActive) && (used.value == 0 || used.value >= groups.value) {
		return fmt.Errorf("invalid expert_group_used_count %d for expert_group_count %d", used.value, groups.value)
	}
	if s.kind != "adapter" && (split || experts.value > 0) {
		if err := s.checkExpertTensors(m.tensors); err != nil {
			return err
		}
		if last && experts.set {
			// Pruned Nemotron layers may each retain a different subset.
			pruned := s.architecture == "nemotron_h" || s.architecture == "nemotron_h_moe"
			for layer, shape := range s.expertLayers {
				if shape.count > experts.value || !pruned && shape.count != experts.value {
					return fmt.Errorf("%s.ffn has %d experts, incompatible with expert_count %d", layer, shape.count, experts.value)
				}
				if routes := s.tables[expertRoutingIndex]; routes != nil && shape.count < routes.low {
					return fmt.Errorf("%s.ffn has %d experts, below minimum expert_used_count %d", layer, shape.count, routes.low)
				}
			}
		}
	}
	return nil
}

type expertShape struct {
	count, input, hidden uint64
}

// Check only native packed banks with a known orientation. Each layer can
// span files, use a different intermediate width or project the input to a
// latent space. The router's input dimension need not match the bank's.
func (s *SplitLayout) checkExpertTensors(tensors []TensorInfo) error {
	switch s.architecture {
	case "qwen3moe", "qwen3vlmoe", "qwen3next", "qwen35moe", "qwen4exp", "nemochonk", "muse-spark", "nemotron_h", "nemotron_h_moe":
	default:
		return nil
	}
	for i := range tensors {
		t := &tensors[i]
		if len(t.Shape) < 2 || !strings.HasPrefix(t.Name, "blk.") {
			continue
		}
		layer, projection, ok := strings.Cut(t.Name, ".ffn_")
		if !ok {
			continue
		}
		var shape expertShape
		switch {
		case projection == "gate_inp.weight" && len(t.Shape) == 2:
			shape.count = t.Shape[1]
		case len(t.Shape) == 3:
			shape.input, shape.hidden, shape.count = t.Shape[0], t.Shape[1], t.Shape[2]
			switch projection {
			case "down_exps.weight":
				shape.input, shape.hidden = shape.hidden, shape.input
			case "gate_up_exps.weight":
				if shape.hidden%2 != 0 {
					return fmt.Errorf("%s has odd fused gate/up width %d", t.Name, shape.hidden)
				}
				shape.hidden /= 2
			case "gate_exps.weight", "up_exps.weight":
			default:
				continue
			}
		default:
			continue
		}
		if s.expertLayers == nil {
			// Estimate the number of banks from a projection actually present
			// in this file, independent of an untrusted block_count. Only
			// inspect names; other projections still undergo all checks below.
			capacity := 0
			if len(tensors) >= tensorIndexThreshold {
				suffix := t.Name[len(layer):]
				for j := i; j < len(tensors) && capacity < maxSignatureLayers; j++ {
					if strings.HasSuffix(tensors[j].Name, suffix) {
						capacity++
					}
				}
			}
			s.expertLayers = make(map[string]expertShape, capacity)
		}
		if old, found := s.expertLayers[layer]; found {
			if old.count != shape.count || old.input != 0 && shape.input != 0 && old != shape {
				return fmt.Errorf("%s conflicts with another expert projection or router in %s", t.Name, layer)
			}
			if shape.input == 0 || old.input != 0 {
				continue // Only replace a router with its first full projection.
			}
		}
		s.expertLayers[layer] = shape
	}
	return nil
}

func (m *Metadata) checkSplitAliases(architecture string) error {
	// Older writers qualified split keys with the architecture. A canonical
	// declaration must not hide a contradictory or malformed legacy one.
	for _, key := range [...]string{"split.count", "split.no", "split.tensors.count"} {
		current := m.ExactKeyValue(key)
		if !current.Valid() {
			continue
		}
		legacy := m.ExactKeyValue(architecture + "." + key)
		if legacy.Valid() {
			a, aOK := current.nonnegativeUint()
			b, bOK := legacy.nonnegativeUint()
			if !aOK || !bOK || a != b {
				return fmt.Errorf("conflicting GGUF keys %s and %s", key, legacy.Key)
			}
		}
	}
	return nil
}

// SplitCount distinguishes an absent split declaration from a malformed one.
// A standalone file may omit the split fields or declare zero or one part.
// Multi-part callers also check the index against the order of their files.
func (m *Metadata) SplitCount() (uint64, error) {
	if err := m.checkSplitAliases(m.Architecture()); err != nil {
		return 0, err
	}
	count, ok := m.UintOK("split.count")
	if (!ok && m.Has("split.count")) || count > math.MaxUint16 {
		return 0, fmt.Errorf("invalid split.count, expected an integer from 0 through %d", math.MaxUint16)
	}
	if count <= 1 && m.Has("split.no") {
		if index, ok := m.UintOK("split.no"); !ok || index != 0 {
			return 0, fmt.Errorf("invalid split.no for a standalone file")
		}
	}
	// Standalone files bypass grouping even when split.count is zero or
	// absent. Any declared total must match the complete descriptor table.
	if count <= 1 && m.Has("split.tensors.count") {
		if total, ok := m.UintOK("split.tensors.count"); !ok || total != uint64(m.NumTensors()) {
			return 0, fmt.Errorf("invalid split.tensors.count for a single part with %d tensors", m.NumTensors())
		}
	}
	return count, nil
}

// ReadModel reads a GGUF model and any additional shard files. The first file
// supplies the model key-values; tensor metadata and derived counts are
// aggregated across all files.
func ReadModel(path string, maxArraySize int, shards ...string) (*Model, error) {
	paths := make([]string, 1, len(shards)+1)
	paths[0] = path
	paths = append(paths, shards...)
	return readModel(paths, maxArraySize)
}

func readModel(paths []string, maxArraySize int) (*Model, error) {
	sources := SourceSnapshot{parts: make([]os.FileInfo, len(paths))}
	var kv *Metadata
	var fileSize, parameterCount, tensorBytes uint64
	var shards *shardScan
	if len(paths) > 1 {
		shards = &shardScan{}
	}
	var layout SplitLayout
	var expectedTensors uint64
	var split, hasTensorCount bool

	for i, path := range paths {
		limit := maxArraySize
		if i > 0 {
			// Only the primary supplies KV arrays. Still parse every record,
			// scalar layout field and tensor descriptor in the other parts.
			limit = 1
		}
		metadata, err := readFileMetadata(path, limit, shards)
		if err != nil {
			return nil, fmt.Errorf("read GGUF metadata %q: %w", path, err)
		}
		// The runner synthesizes numbered links in exactly this order. A
		// missing or permuted shard must fail before estimating placement.
		// Legacy callers can still aggregate files with no split metadata.
		count, err := metadata.SplitCount()
		if err != nil {
			return nil, fmt.Errorf("%w GGUF shard %q: %w", ErrUnsupported, path, err)
		}
		if i == 0 {
			split = count > 1
		}
		if count == 1 && len(paths) > 1 {
			return nil, fmt.Errorf("%w GGUF file %q declares a single part, received %d", ErrUnsupported, path, len(paths))
		}
		if split || count > 1 {
			if !split || count != uint64(len(paths)) {
				return nil, fmt.Errorf("%w GGUF shard %q declares %d parts, received %d", ErrUnsupported, path, count, len(paths))
			}
			if index, ok := metadata.UintOK("split.no"); !ok || index != uint64(i) {
				return nil, fmt.Errorf("%w GGUF shard %q has missing or unexpected split.no, expected %d", ErrUnsupported, path, i)
			}
			if metadata.Has("split.tensors.count") {
				total, ok := metadata.UintOK("split.tensors.count")
				if !ok || (hasTensorCount && total != expectedTensors) {
					return nil, fmt.Errorf("%w GGUF shard %q has inconsistent tensor count", ErrUnsupported, path)
				}
				expectedTensors, hasTensorCount = total, true
			}
		}
		// Keep the size from the same open handle used to validate ranges.
		sources.parts[i] = metadata.fileInfo
		size := uint64(metadata.fileInfo.Size())
		if size > math.MaxUint64-fileSize {
			return nil, fmt.Errorf("%w GGUF file sizes overflow", ErrUnsupported)
		}
		fileSize += size
		if metadata.tensorBytes > math.MaxUint64-tensorBytes {
			return nil, fmt.Errorf("%w GGUF tensor sizes overflow", ErrUnsupported)
		}
		tensorBytes += metadata.tensorBytes
		if len(paths) > 1 {
			if err := layout.Check(metadata); err != nil {
				return nil, fmt.Errorf("%w GGUF shard %q: %w", ErrUnsupported, path, err)
			}
		}
		if i == 0 {
			kv = metadata
			if shards != nil {
				// The shared table can move as later parts arrive. Do not
				// retain the first allocation through the primary metadata.
				kv.tensors = nil
			}
		}

		if metadata.parameterCount > math.MaxUint64-parameterCount {
			return nil, fmt.Errorf("%w GGUF parameter count overflows", ErrUnsupported)
		}
		parameterCount += metadata.parameterCount
	}

	tensors := kv.tensors
	if shards != nil {
		tensors = shards.items
	}
	if hasTensorCount && expectedTensors != uint64(len(tensors)) {
		return nil, fmt.Errorf("%w split GGUF contains %d tensors, expected %d", ErrUnsupported, len(tensors), expectedTensors)
	}
	kv.parameterCount = parameterCount
	kv.tensorBytes = tensorBytes
	kv.tensors = tensors
	kv.values["general.parameter_count"] = Value{value: parameterCount}
	return &Model{
		files:    paths,
		sources:  sources,
		fileSize: fileSize,
		kv:       kv,
		tensors:  Tensors{items: tensors, size: tensorBytes},
	}, nil
}

// Files returns the GGUF files that make up the model, with the primary file first.
func (m *Model) Files() []string {
	if m == nil {
		return nil
	}
	return slices.Clone(m.files)
}

// FileSize returns the aggregate size of the model's GGUF files.
func (m *Model) FileSize() uint64 {
	if m == nil {
		return 0
	}
	return m.fileSize
}

// KV returns the model key-values.
func (m *Model) KV() *Metadata {
	if m == nil {
		return nil
	}
	return m.kv
}

// Tensors returns the model tensor metadata.
func (m *Model) Tensors() Tensors {
	if m == nil {
		return Tensors{}
	}
	return m.tensors
}

// Tensors is a read-only view of tensor metadata.
type Tensors struct {
	items []TensorInfo
	size  uint64
}

// Has checks the exact name across all shards without cloning descriptors.
func (t Tensors) Has(name string) bool {
	for i := range t.items {
		if t.items[i].Name == name {
			return true
		}
	}
	return false
}

// HasPrefix reports whether a matching tensor exists without copying its shape.
func (t Tensors) HasPrefix(prefix string) bool {
	for i := range t.items {
		if tensorHasPrefix(t.items[i].Name, prefix) {
			return true
		}
	}
	return false
}

// Most tensors start with blk. For a layer prefix like blk.17. check
// the last layer digit first. For an auxiliary name check the first byte.
func tensorHasPrefix(name, prefix string) bool {
	n := len(prefix)
	if n == 0 {
		return true
	}
	if len(name) < n {
		return false
	}
	i := 0
	if n > 1 && prefix[n-1] == '.' {
		i = n - 2
	}
	return name[i] == prefix[i] && strings.HasPrefix(name, prefix)
}

// Items returns all tensors, or tensors whose names start with prefix.
func (t Tensors) Items(prefix ...string) []TensorInfo {
	if len(prefix) == 0 {
		return cloneTensorInfos(t.items)
	}

	return cloneTensorPrefix(t.items, prefix[0])
}

// Size returns the total tensor data size. When prefixes are supplied, each
// tensor whose name starts with any prefix is counted once.
func (t Tensors) Size(prefixes ...string) uint64 {
	if len(prefixes) == 0 {
		return t.size
	}

	var size uint64
	for i := range t.items {
		for _, prefix := range prefixes {
			if tensorHasPrefix(t.items[i].Name, prefix) {
				size += uint64(t.items[i].NumBytes())
				break
			}
		}
	}
	return size
}

func (t Tensors) Len() int { return len(t.items) }

// Bound retention if a caller keeps just one expert descriptor.
const tensorShapeGroup = 256

type shapeSlab []uint64

func newShapeSlab(group []TensorInfo) shapeSlab {
	width := 0
	for i := range group {
		width += len(group[i].Shape)
	}
	return make(shapeSlab, width)
}

func (s *shapeSlab) clone(src []uint64) []uint64 {
	if src == nil {
		return nil
	}
	n := copy(*s, src)
	dst := (*s)[:n:n] // isolate appends from the next shape
	*s = (*s)[n:]
	return dst
}

// All yields caller-owned descriptors in file order. Shapes never alias
// model metadata, even when the consumer mutates or appends to one.
func (t Tensors) All() iter.Seq2[int, TensorInfo] {
	return func(yield func(int, TensorInfo) bool) {
		tensors := t.items
		for first := 0; first < len(tensors); first += tensorShapeGroup {
			group := tensors[first:min(first+tensorShapeGroup, len(tensors))]
			shapes := newShapeSlab(group)
			for i, tensor := range group {
				tensor.Shape = shapes.clone(tensor.Shape)
				if !yield(first+i, tensor) {
					return
				}
			}
		}
	}
}

func cloneTensorInfos(tensors []TensorInfo) []TensorInfo {
	cloned := make([]TensorInfo, len(tensors))
	copy(cloned, tensors)
	cloneShapes(cloned)
	return cloned
}

// A prefix often identifies a contiguous block. Count matches without
// copying descriptors, then share the same bounded slabs as a full snapshot.
func cloneTensorPrefix(tensors []TensorInfo, prefix string) []TensorInfo {
	first, last, count := -1, 0, 0
	for i := range tensors {
		if tensorHasPrefix(tensors[i].Name, prefix) {
			if first < 0 {
				first = i
			}
			last, count = i+1, count+1
		}
	}
	if count == 0 {
		return nil
	}
	span := tensors[first:last]
	if len(span) == count {
		return cloneTensorInfos(span)
	}
	cloned := make([]TensorInfo, 0, count)
	for i := range span {
		if tensorHasPrefix(span[i].Name, prefix) {
			cloned = append(cloned, span[i])
		}
	}
	cloneShapes(cloned)
	return cloned
}

func cloneShapes(cloned []TensorInfo) {
	for group := range slices.Chunk(cloned, tensorShapeGroup) {
		shapes := newShapeSlab(group)
		for i := range group {
			group[i].Shape = shapes.clone(group[i].Shape)
		}
	}
}

func cloneTensorInfo(tensor TensorInfo) TensorInfo {
	tensor.Shape = slices.Clone(tensor.Shape)
	return tensor
}
