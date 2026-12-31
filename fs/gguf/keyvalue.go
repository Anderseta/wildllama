package gguf

import (
	"reflect"
	"slices"
)

type KeyValue struct {
	Key string
	Value
}

func (kv KeyValue) Valid() bool {
	return kv.Key != "" && kv.Value.value != nil
}

type Value struct {
	value any
}

// Any returns Value as stored, without conversion. If it is not set, it returns nil.
func (v Value) Any() any {
	return v.value
}

// ArrayLen returns the original GGUF array length even when the parser
// skipped its contents. Scalars and missing values have no array length.
func (v Value) ArrayLen() (int, bool) {
	if a, ok := v.value.(skippedArray); ok {
		return a.size, true
	}
	if a := reflect.ValueOf(v.value); a.Kind() == reflect.Slice {
		return a.Len(), true
	}
	return 0, false
}

func value[T any](v Value, kinds ...reflect.Kind) (t T) {
	if exact, ok := v.value.(T); ok {
		return exact
	}
	vv := reflect.ValueOf(v.value)
	if slices.Contains(kinds, vv.Kind()) {
		t = vv.Convert(reflect.TypeOf(t)).Interface().(T)
	}
	return
}

func valueOK[T any](v Value, kinds ...reflect.Kind) (t T, ok bool) {
	if exact, ok := v.value.(T); ok {
		return exact, true
	}
	vv := reflect.ValueOf(v.value)
	if !vv.IsValid() || !slices.Contains(kinds, vv.Kind()) {
		return t, false
	}

	return vv.Convert(reflect.TypeOf(t)).Interface().(T), true
}

func values[T any](v Value, kinds ...reflect.Kind) (ts []T) {
	if exact, ok := v.value.([]T); ok {
		return slices.Clone(exact)
	}
	switch vv := reflect.ValueOf(v.value); vv.Kind() {
	case reflect.Slice:
		if slices.Contains(kinds, vv.Type().Elem().Kind()) {
			ts = make([]T, vv.Len())
			for i := range vv.Len() {
				ts[i] = vv.Index(i).Convert(reflect.TypeOf(ts[i])).Interface().(T)
			}
		}
	}
	return
}

// Int returns Value as a signed integer. If it is not a signed integer, it returns 0.
func (v Value) Int() int64 {
	return value[int64](v, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64)
}

// IntOK converts a signed integer value to int64 and reports whether the
// underlying type was signed.
func (v Value) IntOK() (int64, bool) {
	return valueOK[int64](v, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64)
}

// Ints returns Value as a signed integer slice. If it is not a signed integer slice, it returns nil.
func (v Value) Ints() (i64s []int64) {
	return values[int64](v, reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64)
}

// Uint converts an unsigned integer value to uint64. If the value is not a unsigned integer, it returns 0.
func (v Value) Uint() uint64 {
	return value[uint64](v, reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64)
}

// UintOK converts an unsigned integer value to uint64 and reports whether the
// underlying type was unsigned.
func (v Value) UintOK() (uint64, bool) {
	switch n := v.value.(type) {
	case uint32:
		return uint64(n), true
	case uint16:
		return uint64(n), true
	case uint8:
		return uint64(n), true
	}
	return valueOK[uint64](v, reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64)
}

// LayerUint reads one nonnegative GGUF scalar or one entry in a per-layer
// table. Validate the complete shape without converting the whole table.
func (v Value) LayerUint(layer, layers uint64) (uint64, bool) {
	if layer >= layers {
		return 0, false
	}
	// Most layer tables use 32-bit GGUF integers. Keep the reflective
	// fallback for the other widths and named integer types.
	switch n := v.value.(type) {
	case uint32:
		return uint64(n), true
	case uint64:
		return n, true
	case int32:
		if n < 0 {
			return 0, false
		}
		return uint64(n), true
	case []uint32:
		if uint64(len(n)) != layers {
			return 0, false
		}
		return uint64(n[layer]), true
	case []int32:
		if uint64(len(n)) != layers || n[layer] < 0 {
			return 0, false
		}
		return uint64(n[layer]), true
	}
	r := reflect.ValueOf(v.value)
	if r.Kind() == reflect.Slice {
		if uint64(r.Len()) != layers {
			return 0, false
		}
		r = r.Index(int(layer))
	}
	switch r.Kind() {
	case reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uint:
		return r.Uint(), true
	case reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64, reflect.Int:
		if n := r.Int(); n >= 0 {
			return uint64(n), true
		}
	}
	return 0, false
}

// uintRange visits the original table once. Values returned by Uints and
// Ints must otherwise be independently owned, even for read-only queries.
func (v Value) uintRange(fallback uint64) (uint64, uint64) {
	switch a := v.value.(type) {
	case skippedArray:
		if a.signature != nil {
			return a.signature.low, a.signature.high
		}
		return fallback, fallback
	case []uint32:
		return headRange(a, fallback)
	case []int32:
		return headRange(a, fallback)
	}
	layers := uint64(1)
	if r := reflect.ValueOf(v.value); r.Kind() == reflect.Slice {
		layers = uint64(r.Len())
	}
	lo, ok := v.LayerUint(0, layers)
	if !ok {
		return fallback, fallback
	}
	hi := lo
	for i := uint64(1); i < layers; i++ {
		n, ok := v.LayerUint(i, layers)
		if !ok {
			return fallback, fallback
		}
		lo, hi = min(lo, n), max(hi, n)
	}
	return lo, hi
}

// Most model head tables use 32-bit integers. Dispatch once per table,
// preserving the all-or-default behavior for negative or missing entries.
func headRange[T int32 | uint32](a []T, fallback uint64) (uint64, uint64) {
	if len(a) == 0 {
		return fallback, fallback
	}
	lo, hi := a[0], a[0]
	for _, n := range a[1:] {
		lo, hi = min(lo, n), max(hi, n)
	}
	if lo < 0 {
		return fallback, fallback
	}
	return uint64(lo), uint64(hi)
}

// Uints returns Value as a unsigned integer slice. If it is not a unsigned integer slice, it returns nil.
func (v Value) Uints() (u64s []uint64) {
	return values[uint64](v, reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64)
}

// Float returns Value as a float. If it is not a float, it returns 0.
func (v Value) Float() float64 {
	return value[float64](v, reflect.Float32, reflect.Float64)
}

// FloatOK converts a float value to float64 and reports whether the underlying
// type was a float.
func (v Value) FloatOK() (float64, bool) {
	return valueOK[float64](v, reflect.Float32, reflect.Float64)
}

// Floats returns Value as a float slice. If it is not a float slice, it returns nil.
func (v Value) Floats() (f64s []float64) {
	return values[float64](v, reflect.Float32, reflect.Float64)
}

// Bool returns Value as a boolean. If it is not a boolean, it returns false.
func (v Value) Bool() bool {
	return value[bool](v, reflect.Bool)
}

// Bools returns Value as a boolean slice. If it is not a boolean slice, it returns nil.
func (v Value) Bools() (bools []bool) {
	return values[bool](v, reflect.Bool)
}

// String returns Value as a string. If it is not a string, it returns an empty string.
func (v Value) String() string {
	return value[string](v, reflect.String)
}

// Strings returns Value as a string slice. If it is not a string slice, it returns nil.
func (v Value) Strings() (strings []string) {
	return values[string](v, reflect.String)
}
