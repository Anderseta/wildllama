package imagegen

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/buger/jsonparser"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/fs/safetensors"
)

type inspectionKey struct{ path, role, stamp string }

type inspectedComponent struct {
	LocalInspection
	// Diffusion headers also determine how to spell reference slots. A nil
	// decision on a supported diffusion model is a successful no-match.
	adapter *imageReferenceAdapter
}

// A directory-order scan of 65 adapters used to evict every inspection
// before the next scan could reuse it. Keep room for one full library and
// ordinary pipeline reports. No tensor headers or weights are retained.
const maxCachedInspections = maxLoRALibraryEntries + 64

type inspectionCache struct {
	sync.Mutex
	entries map[inspectionKey]inspectedComponent
	order   []inspectionKey
	next    int
}

var inspections = inspectionCache{entries: make(map[inspectionKey]inspectedComponent)}

func (cache *inspectionCache) lookup(key inspectionKey) (inspectedComponent, bool) {
	cache.Lock()
	defer cache.Unlock()
	value, ok := cache.entries[key]
	return value, ok
}

func (cache *inspectionCache) remember(key inspectionKey, value inspectedComponent) {
	cache.Lock()
	defer cache.Unlock()
	if _, ok := cache.entries[key]; ok {
		return
	}
	if len(cache.order) == maxCachedInspections {
		delete(cache.entries, cache.order[cache.next])
		cache.order[cache.next] = key
		cache.next = (cache.next + 1) % maxCachedInspections
	} else {
		cache.order = append(cache.order, key)
	}
	value.DTypes = maps.Clone(value.DTypes)
	cache.entries[key] = value
}

type embeddedVision struct{ patch, merger bool }

// Ignore biases, quantization sidecars and LoRA factors that mention these
// layers but cannot replace the actual weights of an embedded vision tower.
func (v *embeddedVision) observe(name string) {
	if v.patch && v.merger {
		return
	}
	switch {
	case strings.HasPrefix(name, "visual."):
		name = strings.TrimPrefix(name, "visual.")
	default:
		var ok bool
		if _, name, ok = strings.Cut(name, ".visual."); !ok {
			return
		}
	}
	switch strings.TrimSuffix(name, ".weight") {
	case "patch_embed", "patch_embed.proj":
		v.patch = true
	case "merger.linear_fc2", "merger.mlp.2":
		v.merger = true
	}
}

// A factor's partner name is meaningful only for the down (A) projection.
func loRAFactor(name string, moss bool) (partner string, up bool) {
	switch {
	case strings.HasSuffix(name, ".lora_A.default.weight"):
		return strings.TrimSuffix(name, ".lora_A.default.weight") + ".lora_B.default.weight", false
	case strings.HasSuffix(name, ".lora_A.weight"):
		return strings.TrimSuffix(name, ".lora_A.weight") + ".lora_B.weight", false
	case strings.HasSuffix(name, ".lora_down.weight"):
		return strings.TrimSuffix(name, ".lora_down.weight") + ".lora_up.weight", false
	case moss && strings.HasSuffix(name, ".lora_A"):
		return strings.TrimSuffix(name, ".lora_A") + ".lora_B", false
	case strings.HasSuffix(name, ".lora_B.default.weight"), strings.HasSuffix(name, ".lora_B.weight"), strings.HasSuffix(name, ".lora_up.weight"), moss && strings.HasSuffix(name, ".lora_B"):
		return "", true
	}
	return "", false
}

// InspectLocalComponent reads bounded headers and tiny quantization metadata,
// never tensor weight payloads. Compatibility describes the pinned runner's
// recognized storage/key layout, not an empirical full-model generation test.
func InspectLocalComponent(path, role string) (LocalInspection, error) {
	result := LocalInspection{Path: path, Role: role, Compatibility: "unsupported", DTypes: map[string]int{}}
	if role != "diffusion_model" && role != "text_encoder" && role != "vae" && role != "vision_encoder" && role != "lora" {
		return result, errors.New("unknown image component role")
	}
	f, info, err := openModelFile(path)
	if err != nil {
		return result, err
	}
	defer f.Close()
	stamp, reliable := conditioningFileStamp(f, info)
	key := inspectionKey{path, role, stamp}
	if reliable && conditioningStampCanReuse(stamp) {
		if cached, ok := inspections.lookup(key); ok {
			cached.DTypes = maps.Clone(cached.DTypes)
			return cached.LocalInspection, nil
		}
	}
	if err := validateModelHeader(f, info); err != nil {
		return result, err
	}
	report, err := inspectModelHeader(f, info, inspectedComponent{LocalInspection: result})
	result = report.LocalInspection
	if err != nil || !reliable || result.Compatibility != "supported" {
		return result, err
	}
	after, err := f.Stat()
	if err != nil {
		return result, err
	}
	if current, ok := conditioningFileStamp(f, after); !ok || current != stamp {
		return result, errors.New("image component changed during inspection")
	}
	if conditioningStampCanReuse(stamp) {
		inspections.remember(key, report)
	}
	return result, nil
}

func inspectModelHeader(f *os.File, info os.FileInfo, result inspectedComponent) (inspectedComponent, error) {
	role := result.Role
	result.Size = info.Size()
	if strings.EqualFold(filepath.Ext(f.Name()), ".gguf") {
		result.Format = "GGUF"
		read := gguf.ReadMetadataFromFile
		if role == "diffusion_model" || role == "vae" {
			read = gguf.ReadDiffusionMetadata
		}
		metadata, err := read(f, 32)
		if err != nil {
			return result, fmt.Errorf("invalid image GGUF metadata: %w", err)
		}
		parts, err := metadata.SplitCount()
		if err != nil {
			result.Hint = "Invalid GGUF image component: " + err.Error()
			return result, nil
		}
		if metadata.NumTensors() == 0 || parts > 1 {
			result.Hint = "Expected a complete single-file GGUF image component"
			return result, nil
		}
		adapter := metadata.ExactKeyValue("adapter.type").String()
		if role == "lora" && adapter != "lora" {
			result.Hint = "GGUF file does not declare adapter.type=lora"
			return result, nil
		}
		if role != "lora" && (metadata.Kind() == "adapter" || adapter != "") {
			result.Hint = "A GGUF adapter cannot be used as a base image component"
			return result, nil
		}
		var vision embeddedVision
		var names referenceTensorNames
		if role == "diffusion_model" {
			names = newReferenceTensorNames()
		}
		for name, storage := range metadata.TensorTypes() {
			result.TensorCount++
			result.DTypes[storage.String()]++
			if role == "text_encoder" {
				vision.observe(name)
			} else if names != nil {
				names.observe(name)
			}
		}
		if names != nil {
			result.adapter = names.adapter()
		}
		result.SupportsEditing = vision.patch && vision.merger
		result.Compatibility = "supported"
		result.Hint = "GGUF container recognized; the runner validates architecture and tensor shapes when used"
		return result, nil
	}
	var prefix [8]byte
	if _, err := io.ReadFull(f, prefix[:]); err != nil {
		return result, err
	}
	size := binary.LittleEndian.Uint64(prefix[:])
	if size > 16<<20 {
		return result, errors.New("safetensors metadata header exceeds 16 MiB")
	}
	header := make([]byte, int(size))
	if _, err := io.ReadFull(f, header); err != nil {
		return result, err
	}
	tensors, err := safetensors.DecodeHeader(header, info.Size()-8-int64(size))
	if err != nil {
		return result, err
	}
	if len(tensors) > 65536 {
		return result, errors.New("too many safetensors metadata entries")
	}
	if len(tensors) == 0 {
		return result, errors.New("safetensors contains no tensors")
	}
	var vision embeddedVision
	var factors, other bool
	for name, tensor := range tensors {
		result.DTypes[tensor.Dtype]++
		result.TensorCount++
		if role == "text_encoder" {
			vision.observe(name)
		}
		if role != "lora" && !other && !strings.HasSuffix(name, ".alpha") {
			partner, up := loRAFactor(name, true)
			if partner != "" || up {
				factors = true
			} else {
				other = true
			}
		}
	}
	if factors && !other {
		result.Hint = "A safetensors LoRA cannot be used as a base image component"
		return result, nil
	}
	formats := map[string]bool{}
	var sidecars []comfySidecar
	if n := result.DTypes["I8"]; n > 0 {
		sidecars = make([]comfySidecar, 0, n)
	}
	for name, tensor := range tensors {
		switch tensor.Dtype {
		case "F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "I32", "I64", "U8":
		case "I8":
		default:
			result.Hint = "Unsupported safetensors dtype: " + tensor.Dtype
			return result, nil
		}
		if tensor.Dtype == "F8_E4M3" || tensor.Dtype == "F8_E5M2" {
			formats["FP8"] = true
		}
		if tensor.Dtype != "I8" {
			continue
		}
		base := strings.TrimSuffix(name, ".weight")
		meta, ok := tensors[base+".comfy_quant"]
		if !ok || meta.Dtype != "U8" || meta.DataOffsets[1]-meta.DataOffsets[0] > maxComfyQuantBytes || meta.DataOffsets[1] == meta.DataOffsets[0] {
			result.Hint = "I8 weights require recognized Comfy quantization metadata"
			return result, nil
		}
		scale, ok := tensors[base+".weight_scale"]
		if !ok || scale.Dtype != "F32" {
			result.Hint = "Packed I8 weights require F32 weight_scale"
			return result, nil
		}
		var cols int32 = -1
		if len(tensor.Shape) >= 2 {
			cols = tensor.Shape[len(tensor.Shape)-1]
		}
		sidecars = append(sidecars, comfySidecar{meta.DataOffsets[0], meta.DataOffsets[1], cols})
	}
	if len(sidecars) != 0 {
		if hint, err := inspectComfyQuant(f, 8+int64(size), sidecars, formats); err != nil || hint != "" {
			result.Hint = hint
			return result, err
		}
	}
	if role == "lora" {
		var metadata struct {
			AdapterConfig string `json:"adapter_config"`
		}
		var mossConfig struct {
			Format  string                     `json:"format"`
			Version int                        `json:"format_version"`
			Modules map[string]json.RawMessage `json:"modules"`
		}
		raw, _, _, _ := jsonparser.Get(header, "__metadata__")
		result.MOSSEdit = json.Unmarshal(raw, &metadata) == nil &&
			json.Unmarshal([]byte(metadata.AdapterConfig), &mossConfig) == nil &&
			mossConfig.Format == "moss-edit-lora" && mossConfig.Version == 1 && len(mossConfig.Modules) > 0
		pairs, up := 0, 0
		for name, a := range tensors {
			bName, isUp := loRAFactor(name, result.MOSSEdit)
			if isUp {
				up++
			}
			if bName == "" {
				continue
			}
			b, ok := tensors[bName]
			if !ok || len(a.Shape) != 2 || len(b.Shape) != 2 || a.Shape[0] <= 0 || a.Shape[1] <= 0 || b.Shape[0] <= 0 || a.Shape[0] != b.Shape[1] {
				result.Hint = "LoRA factor pair is missing or has incompatible rank"
				return result, nil
			}
			pairs++
		}
		if pairs != up {
			result.Hint = "LoRA has unpaired output factors"
			return result, nil
		}
		if pairs == 0 {
			result.Compatibility = "conversion_required"
			result.Hint = "No verified PEFT/Kohya LoRA factor names found"
			return result, nil
		}
		result.Format = "safetensors LoRA"
		result.Compatibility = "supported"
		result.Hint = "PEFT/Kohya rank pairs recognized; applied at runtime without merging the quantized base"
		return result, nil
	}
	result.Format = "safetensors"
	if role == "diffusion_model" {
		result.adapter = safetensorsReferenceAdapter(tensors)
	}
	result.SupportsEditing = vision.patch && vision.merger
	for _, name := range []string{"FP8", "INT8 ConvRot", "INT8 tensorwise"} {
		if formats[name] {
			result.Format += " · " + name
		}
	}
	result.Compatibility = "supported"
	result.Hint = "Storage and quantization metadata supported by pinned image runner; no weight conversion required"
	return result, nil
}

const maxComfyQuantBytes = 64 << 10

type comfySidecar struct {
	start, end int64
	cols       int32 // -1 for weights with fewer than two dimensions
}

type comfyQuant struct {
	Format  string `json:"format"`
	ConvRot bool   `json:"convrot"`
	Group   int64  `json:"convrot_groupsize"`
}

// Packed encoders often store hundreds of identical JSON records together.
// Read them in file order, never crossing into intervening tensor weights.
func inspectComfyQuant(f io.ReaderAt, base int64, records []comfySidecar, formats map[string]bool) (string, error) {
	slices.SortFunc(records, func(a, b comfySidecar) int { return cmp.Compare(a.start, b.start) })
	var buf, last []byte
	var quant comfyQuant
	for len(records) > 0 {
		start, end := records[0].start, records[0].end
		n := 1
		for n < len(records) && records[n].start == end && records[n].end-start <= maxComfyQuantBytes {
			end = records[n].end
			n++
		}
		if cap(buf) < int(end-start) {
			buf = make([]byte, end-start)
		}
		if _, err := f.ReadAt(buf[:end-start], base+start); err != nil {
			return "", err
		}
		for _, record := range records[:n] {
			data := buf[record.start-start : record.end-start]
			if !bytes.Equal(data, last) {
				quant = comfyQuant{}
				if json.Unmarshal(data, &quant) != nil || quant.Format != "int8_tensorwise" {
					return "Unsupported packed I8 quantization format", nil
				}
				last = append(last[:0], data...)
			}
			// Even byte-identical records describe different matrices.
			if quant.ConvRot {
				g := quant.Group
				for g > 1 && g%4 == 0 {
					g /= 4
				}
				if g != 1 || record.cols < 0 || int64(record.cols)%quant.Group != 0 {
					return "Unsupported ConvRot group shape", nil
				}
				formats["INT8 ConvRot"] = true
			} else {
				formats["INT8 tensorwise"] = true
			}
		}
		records = records[n:]
	}
	return "", nil
}
