package server

import (
	"maps"
	"reflect"
	"testing"

	"github.com/ollama/ollama/api"
)

// Any new runner setting must participate in model reuse. Compare against
// the historical semantics for equal copies, absent keys and changed values.
func TestSchedulerRunnerFields(t *testing.T) {
	check := func(t *testing.T, a, b api.Runner) {
		t.Helper()
		want := reflect.DeepEqual(a, b)
		if sameRunnerSettings(&a, &b) != want || sameRunnerSettings(&b, &a) != want {
			t.Fatalf("runner equality disagrees with DeepEqual for %+v and %+v", a, b)
		}
	}
	var zero api.Runner
	typ := reflect.TypeOf(zero)
	for i := range typ.NumField() {
		t.Run(typ.Field(i).Name, func(t *testing.T) {
			var a, b api.Runner
			x, y := reflect.ValueOf(&a).Elem().Field(i), reflect.ValueOf(&b).Elem().Field(i)
			if x.Kind() == reflect.Pointer {
				x.Set(reflect.New(x.Type().Elem()))
				check(t, a, zero)
				y.Set(reflect.New(y.Type().Elem()))
				check(t, a, b)
				x, y = x.Elem(), y.Elem()
			}
			switch x.Kind() {
			case reflect.Int:
				x.SetInt(1)
			case reflect.Bool:
				x.SetBool(true)
			case reflect.String:
				x.SetString("draft-mtp")
			case reflect.Map:
				a.RunnerEnv = map[string]string{}
				check(t, a, zero)
				a.RunnerEnv["LLAMA_ARG_FLASH_ATTN"] = ""
				b.RunnerEnv = map[string]string{"LLAMA_ARG_CACHE_TYPE_K": ""}
				check(t, a, b)
				b.RunnerEnv = maps.Clone(a.RunnerEnv)
				check(t, a, b)
				a.RunnerEnv["LLAMA_ARG_FLASH_ATTN"] = "on"
			default:
				t.Fatalf("add comparison cases for %s", x.Type())
			}
			check(t, a, b)
			y.Set(x)
			check(t, a, b)
		})
	}
}

func BenchmarkSchedulerSettings(b *testing.B) {
	for _, tc := range []struct {
		name string
		env  map[string]string
	}{
		{"defaults", nil},
		{"moe", map[string]string{
			"LLAMA_ARG_FLASH_ATTN": "on", "OLLAMA_NUM_PARALLEL": "1",
			"WILDLLAMA_MOE_FILE_EXPERTS": "warm", "WILDLLAMA_MOE_PINNED_ROUTE": "1",
			"WILDLLAMA_KV_CACHE_PAGING": "1", "WILDLLAMA_FP8_KV": "1",
			"WILDLLAMA_MTP_SELECTIVE_CATCHUP": "1", "WILDLLAMA_MTP_BLOCK_VERIFY": "1",
		}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			settings := func() api.Runner {
				v := api.DefaultOptions().Runner
				if tc.env != nil {
					enable, limit, initial := true, 46080, 4096
					v.RunnerEnv = maps.Clone(tc.env)
					v.MOERuntime, v.MoeRAMLimitMiB = &enable, &limit
					v.KVCacheInitialTokens = &initial
					v.SpeculativeType, v.DraftNumPredict = "draft-mtp", 3
				}
				return v
			}
			existing := settings()
			req := &LlmRequest{opts: api.Options{Runner: settings()}}
			b.ReportAllocs()
			for b.Loop() {
				if !req.canReuseSettings(existing, 0, false, false, false) {
					b.Fatal("unexpected reload")
				}
			}
		})
	}
}
