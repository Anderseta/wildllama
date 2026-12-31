package gguf

import (
	"fmt"
	"iter"
	"math"
	"os"
	"slices"
	"strings"
)

const defaultMetadataArraySize = 1024

// Metadata contains the GGUF key-values and tensor descriptors needed after
// the underlying file has been closed.
type Metadata struct {
	values         map[string]Value
	tensors        []TensorInfo
	omitted        []string
	limits         arrayLimits
	parameterCount uint64
	fileInfo       os.FileInfo
	tensorBytes    uint64
}

// Every positive limit from the largest retained array up to (but not
// including) the smallest omitted array gives exactly the same metadata.
// Zero means no array on that side. Only the primary supplies arrays to a
// logical model, since secondary shards always use a fixed limit.
type arrayLimits struct {
	retained, omitted int
}

func (a arrayLimits) matches(limit int) bool {
	return limit >= a.retained && (a.omitted == 0 || limit < a.omitted)
}

// TensorTypes iterates names and storage types in file order without exposing
// mutable tensor shapes or allocating a copy of the descriptor table.
func (m *Metadata) TensorTypes() iter.Seq2[string, TensorType] {
	return func(yield func(string, TensorType) bool) {
		if m != nil {
			for i := range m.tensors {
				if !yield(m.tensors[i].Name, m.tensors[i].Type) {
					return
				}
			}
		}
	}
}

// ReadFileMetadata reads one GGUF file without retaining array values larger
// than maxArraySize. Zero uses the runtime default and a negative value retains
// all arrays.
func ReadFileMetadata(path string, maxArraySize int) (*Metadata, error) {
	return readFileMetadata(path, maxArraySize, nil)
}

// Shards are scanned sequentially. Reuse the input window and decode each
// part into the tail of the final table, keeping offsets local to that part.
type shardScan struct {
	reader *bufferedReader
	index  tensorNameIndex
	names  map[string]struct{}
	items  []TensorInfo
	total  uint64
}

func (s *shardScan) indexNames(start int) {
	if s.names != nil || s.index.extend(s.items, start, cap(s.items)) {
		return
	}
	// Beyond the compact index range, seed the fallback set with the
	// already validated prefix. Validation inserts the current part.
	s.index = tensorNameIndex{}
	s.names = make(map[string]struct{}, len(s.items))
	for i := range start {
		s.names[s.items[i].Name] = struct{}{}
	}
}

func readFileMetadata(path string, maxArraySize int, shards *shardScan) (_ *Metadata, err error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() {
		if closeErr := file.Close(); err == nil {
			err = closeErr
		}
	}()

	return readMetadataFromFile(file, maxArraySize, shards, false)
}

// ReadMetadataFromFile consumes the GGUF header from a regular file positioned
// at its start. The caller retains ownership of the file.
func ReadMetadataFromFile(file *os.File, maxArraySize int) (*Metadata, error) {
	return readMetadataFromFile(file, maxArraySize, nil, false)
}

// ReadDiffusionMetadata inspects diffusion and VAE components, including 5D
// convolution filters. Like ReadMetadataFromFile it does not own the file.
func ReadDiffusionMetadata(file *os.File, maxArraySize int) (*Metadata, error) {
	return readMetadataFromFile(file, maxArraySize, nil, true)
}

func readMetadataFromFile(file *os.File, maxArraySize int, shards *shardScan, media bool) (*Metadata, error) {
	if maxArraySize == 0 {
		maxArraySize = defaultMetadataArraySize
	}
	f := &File{file: file, maxArraySize: maxArraySize, media: media}
	if shards != nil {
		f.reader = shards.reader
	}
	defer f.stopReading()
	if err := f.readHeader(); err != nil {
		return nil, err
	}
	// This path always consumes the whole header. Decode into the final
	// map without also accumulating the lazy reader's replay slice.
	m := &Metadata{values: make(map[string]Value, min(f.NumKeyValues(), 128))}
	for i := range f.NumKeyValues() {
		kv, err := f.readKeyValue()
		if err != nil {
			return nil, fmt.Errorf("error reading GGUF item %d: %w", i, err)
		}
		// Match the native reader. Silently taking the last value would
		// disagree with lazy lookups, which return the first declaration.
		if _, exists := m.values[kv.Key]; exists {
			return nil, fmt.Errorf("%w duplicate GGUF metadata key %q", ErrUnsupported, kv.Key)
		}
		m.values[kv.Key] = kv.Value
		if skipped, ok := kv.Value.value.(skippedArray); ok {
			m.omitted = append(m.omitted, kv.Key)
			if m.limits.omitted == 0 || skipped.size < m.limits.omitted {
				m.limits.omitted = skipped.size
			}
		} else if n, ok := kv.ArrayLen(); ok {
			m.limits.retained = max(m.limits.retained, n)
		}
	}
	// Both the scheduler and the runner convert the training context to int.
	// Keep a malformed or overflowing value from becoming a negative limit.
	if declared := m.KeyValue("context_length"); declared.Valid() {
		if n, ok := declared.nonnegativeUint(); !ok || n > uint64(maxInt()) {
			return nil, fmt.Errorf("%w invalid GGUF context_length, expected an integer from 0 through %d", ErrUnsupported, maxInt())
		}
	}
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if info.Size() < 0 {
		return nil, fmt.Errorf("%w negative file size", ErrUnsupported)
	}
	m.fileInfo = info
	var items []TensorInfo
	total := f.tensors.count
	capacity := f.tensorCapacity(info.Size())
	if shards != nil {
		if shards.reader == nil {
			// split.tensors.count is a hint, not a trusted allocation size.
			// Limit even a well-formed hint to the usual descriptor budget.
			if total, ok := m.ExactKeyValue("split.tensors.count").nonnegativeUint(); ok && capacity > 0 {
				capacity = max(capacity, int(min(total, 4096)))
				shards.total = total
			}
		}
		shards.reader = f.reader
		items, total = shards.items, shards.total
	}
	// Append directly to the combined table, even when a single shard is
	// larger than the initial reservation. Grow only after decoding another
	// descriptor, at most doubling the proven prefix across all parts.
	if cap(items) == 0 && capacity > 0 {
		items = make([]TensorInfo, 0, capacity)
	}
	start := len(items)
	for i := range f.NumTensors() {
		tensor, err := f.readTensor()
		if err != nil {
			return nil, fmt.Errorf("error reading GGUF item %d: %w", i, err)
		}
		if n := len(items); n == cap(items) && n >= 128 && total > uint64(n) {
			next := make([]TensorInfo, n, min(total, 2*uint64(n)))
			copy(next, items)
			items = next
		}
		items = append(items, tensor)
	}
	f.tensors.values = items[start:]
	if err := f.finishTensorData(m.KeyValue("general.alignment")); err != nil {
		return nil, err
	}
	// The file is private to this call. Its fully parsed table remains valid
	// after Close and can be owned directly by Metadata.
	m.tensors = f.tensors.values
	if shards != nil {
		shards.items = items
	}
	m.tensorBytes, m.parameterCount, err = f.validateTensorTable(info.Size(), shards)
	if err != nil {
		return nil, err
	}
	// Standalone models bypass shard grouping. Check both routing metadata
	// and the packed expert descriptors before memory planning.
	if (m.Has("expert_used_count") || m.Has("expert_count") || m.Has("expert_group_count")) && m.Uint("split.count") <= 1 {
		var layout SplitLayout
		if err := layout.Check(m); err != nil {
			return nil, fmt.Errorf("%w GGUF expert layout: %w", ErrUnsupported, err)
		}
	}
	return m, nil
}

// Native GGUF requires each tensor to start immediately after the previous
// aligned payload. Names are unique across shards, offsets restart per file.
// Padding after the last tensor is optional and never counts as weight data.
func (f *File) validateTensorTable(fileSize int64, shards *shardScan) (uint64, uint64, error) {
	var names map[string]struct{}
	index, start := &f.fullIndex, 0
	if shards != nil {
		start = len(shards.items) - len(f.tensors.values)
		shards.indexNames(start)
		index, names = &shards.index, shards.names
	} else {
		// Single-file validation can reuse its uniqueness check for later named reads.
		if len(f.tensors.values) >= tensorIndexThreshold {
			f.indexOnce.Do(f.indexCompleteTable)
		}
		if f.fullIndex.slots == nil && len(f.tensorIndex) != len(f.tensors.values) {
			names = make(map[string]struct{}, len(f.tensors.values))
		}
	}
	var next, tensorBytes, parameterCount uint64
	mask := f.dataAlignment - 1
	for i, tensor := range f.tensors.values {
		if names != nil {
			before := len(names)
			names[tensor.Name] = struct{}{}
			if len(names) == before {
				return 0, 0, fmt.Errorf("%w GGUF contains duplicate tensor %q", ErrUnsupported, tensor.Name)
			}
		} else if index.duplicate != 0 && start+i == index.duplicate {
			return 0, 0, fmt.Errorf("%w GGUF contains duplicate tensor %q", ErrUnsupported, tensor.Name)
		}
		if tensor.Offset != next {
			return 0, 0, fmt.Errorf("%w GGUF tensor %q has offset %d, expected %d", ErrUnsupported, tensor.Name, tensor.Offset, next)
		}
		n, ok := tensor.numValues()
		if !ok || uint64(n) > math.MaxUint64-parameterCount {
			return 0, 0, fmt.Errorf("%w parameter count overflows", ErrUnsupported)
		}
		_, size, err := f.tensorRange(tensor, n, fileSize)
		if err != nil {
			return 0, 0, err
		}
		// tensorRange has bounded the end by the signed file size. Adding
		// a uint32 alignment mask and summing disjoint sizes fit in uint64.
		next = (next + uint64(size) + mask) &^ mask
		tensorBytes += uint64(size)
		parameterCount += uint64(n)
	}
	return tensorBytes, parameterCount, nil
}

// ExactKeyValue returns a key without architecture qualification.
func (m *Metadata) ExactKeyValue(key string) KeyValue {
	if m == nil {
		return KeyValue{}
	}
	value, ok := m.values[key]
	if !ok {
		return KeyValue{}
	}
	return KeyValue{Key: key, Value: value}
}

func (m *Metadata) KeyValue(key string) KeyValue {
	if m == nil {
		return KeyValue{}
	}
	if strings.HasPrefix(key, "split.") || strings.HasPrefix(key, "adapter.") {
		if value := m.ExactKeyValue(key); value.Valid() {
			return value
		}
	}
	if !strings.HasPrefix(key, "general.") && !strings.HasPrefix(key, "tokenizer.") {
		key = m.Architecture() + "." + key
	}
	value, ok := m.values[key]
	if !ok {
		return KeyValue{}
	}
	return KeyValue{Key: key, Value: value}
}

func (m *Metadata) Has(key string) bool {
	return m.KeyValue(key).Valid()
}

func (m *Metadata) NumTensors() int {
	if m == nil {
		return 0
	}
	return len(m.tensors)
}

func (m *Metadata) String(key string, defaultValue ...string) string {
	value := m.KeyValue(key)
	if !value.Valid() && len(defaultValue) > 0 {
		return defaultValue[0]
	}
	return value.String()
}

func (m *Metadata) Uint(key string, defaultValue ...uint64) uint64 {
	if n, ok := m.UintOK(key); ok {
		return n
	}
	if len(defaultValue) > 0 {
		return defaultValue[0]
	}
	return 0
}

// UintOK returns a non-negative integer value as uint64.
func (m *Metadata) UintOK(key string) (uint64, bool) {
	return m.KeyValue(key).nonnegativeUint()
}

func (value Value) nonnegativeUint() (uint64, bool) {
	if n, ok := value.UintOK(); ok {
		return n, true
	}
	if n, ok := value.IntOK(); ok && n >= 0 {
		return uint64(n), true
	}
	return 0, false
}

func (m *Metadata) Bool(key string, defaultValue ...bool) bool {
	value := m.KeyValue(key)
	if _, ok := value.Any().(bool); ok {
		return value.Bool()
	}
	if len(defaultValue) > 0 {
		return defaultValue[0]
	}
	return false
}

func (m *Metadata) Architecture() string {
	return m.String("general.architecture", "unknown")
}

func (m *Metadata) Kind() string {
	return m.String("general.type", "unknown")
}

func (m *Metadata) FileType() FileType {
	n := m.Uint("general.file_type", uint64(FileTypeUnknown))
	if n > math.MaxUint32 {
		return FileTypeUnknown
	}
	return FileType(n)
}

// The scheduler queries the same dimensions for each layer. Keep the
// qualified key local to the lookup when the caller only needs its value.
func (m *Metadata) architectureValue(key string) Value {
	if m == nil {
		return Value{}
	}
	return m.values[m.Architecture()+"."+key]
}

func (m *Metadata) architectureUint(key string) uint64 {
	n, _ := m.architectureValue(key).nonnegativeUint()
	return n
}

func (m *Metadata) BlockCount() uint64 {
	return m.architectureUint("block_count")
}

func (m *Metadata) ExpertCount() uint64 {
	return m.architectureUint("expert_count")
}

func (m *Metadata) EmbeddingLength() uint64 {
	return m.architectureUint("embedding_length")
}

func (m *Metadata) ContextLength() uint64 {
	return m.architectureUint("context_length")
}

func (m *Metadata) ChatTemplate() string {
	return m.String("tokenizer.chat_template")
}

func (m *Metadata) HeadCountMax() uint64 {
	_, maximum := m.architectureValue("attention.head_count").uintRange(1)
	return maximum
}

func (m *Metadata) HeadCountKVMin() uint64 {
	minimum, _ := m.architectureValue("attention.head_count_kv").uintRange(1)
	return minimum
}

func (m *Metadata) ParameterCount() uint64 {
	if m == nil {
		return 0
	}
	return m.parameterCount
}

// OmittedKeys returns array keys whose values exceeded the requested limit.
func (m *Metadata) OmittedKeys() []string {
	if m == nil {
		return nil
	}
	return slices.Clone(m.omitted)
}

// TensorView exposes a tensor's storage type and dimensions without giving
// callers a mutable slice into the shared metadata cache.
type TensorView struct {
	Type  TensorType
	shape []uint64
}

// MatrixShape returns the two GGUF axes in file order. Leading vectors,
// empty dimensions and higher-rank banks are not matrices. Some writers
// retain trailing unit dimensions for ordinary projections.
func (v TensorView) MatrixShape() [2]uint64 {
	if len(v.shape) < 2 || v.shape[0] == 0 || v.shape[1] == 0 {
		return [2]uint64{}
	}
	for _, d := range v.shape[2:] {
		if d != 1 {
			return [2]uint64{}
		}
	}
	return [2]uint64{v.shape[0], v.shape[1]}
}

// TensorViews visits every descriptor, including non-matrices, in file order.
func (m *Metadata) TensorViews() iter.Seq2[string, TensorView] {
	return func(yield func(string, TensorView) bool) {
		if m != nil {
			for i := range m.tensors {
				t := &m.tensors[i]
				if !yield(t.Name, TensorView{Type: t.Type, shape: t.Shape}) {
					return
				}
			}
		}
	}
}

func (m *Metadata) TensorInfos(prefix ...string) []TensorInfo {
	if m == nil {
		return nil
	}
	if len(prefix) == 0 {
		return cloneTensorInfos(m.tensors)
	}
	return cloneTensorPrefix(m.tensors, prefix[0])
}

func (m *Metadata) Values() map[string]any {
	if m == nil {
		return nil
	}
	values := make(map[string]any, len(m.values))
	for key, value := range m.values {
		if _, ok := value.value.(skippedArray); ok {
			values[key] = []any{}
		} else {
			values[key] = value.Any()
		}
	}
	return values
}
