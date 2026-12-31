package thinking

import (
	"os"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/types/model"
)

func TestJinjaStatementBoundaries(t *testing.T) {
	previous := regexp.MustCompile(`(?s)\{%[-+]?\s*(.*?)\s*[-+]?%\}`)
	for _, body := range []string{"", "-", "+", "  - ", "\vif enable_thinking", "if foo\n\f\r\t", "set nested = '{%'", "\xff", "-%}{%+", "if value == 'x'"} {
		for _, left := range []string{"", "-", "+", " \t", "\f -"} {
			for _, right := range []string{"", "-", "+", " -", "- ", "+\v"} {
				source := "literal {%" + left + body + right + "%}{% endif %}{% unclosed"
				var want []string
				for _, match := range previous.FindAllStringSubmatch(source, -1) {
					want = append(want, match[1])
				}
				if got := slices.Collect(jinjaStatements(source)); !slices.Equal(got, want) {
					t.Fatalf("%q: got %q, want %q", source, got, want)
				}
			}
		}
	}
}

func TestInklingEffortControls(t *testing.T) {
	source := `{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
{%- set num = effort_map[key] -%}{{ "<|message_system|><|content_text|>Thinking effort level:" ~ num }}
{{ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" }}`
	controls := TemplateControls(source)
	if !controls.Valid() || controls.Default != "high" || !controls.Supports("xhigh") || !controls.Supports("none") || controls.Supports(false) {
		t.Fatalf("unexpected Inkling effort controls: %#v", controls)
	}
	if TemplateControls(strings.ReplaceAll(source, "set num = effort_map[key]", "set num = 0.9")) != nil {
		t.Fatal("advertised effort on a fixed-effort template")
	}
}

func TestQwen4EffortControls(t *testing.T) {
	const source = `
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
{{ raise_exception('Unexpected effort') }}
{%- endif -%}
{%- if enable_thinking is none -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
{%- set effort = 'off' -%}
{%- endif -%}
{{ 'Reasoning effort is set to ' + effort }}<think></think>`
	want := &model.Thinking{Values: []any{false, "low", "high", "xhigh"}, Default: "high"}
	if got := TemplateControls(source); !reflect.DeepEqual(got, want) {
		t.Fatalf("controls = %#v, want %#v", got, want)
	}
	for _, suffix := range []string{"{% set effort = 'low' %}", "{% set reasoning_effort = none %}", "{% set enable_thinking = true %}"} {
		if got := TemplateControls(source + suffix); got != nil {
			t.Fatalf("advertised controls after override %q: %#v", suffix, got)
		}
	}
}

func TestTemplateControlsIsolation(t *testing.T) {
	data, err := os.ReadFile("../model/renderers/testdata/qwen38_chat_template.jinja")
	if err != nil {
		t.Fatal(err)
	}
	source := string(data)
	changed := source + "{% set reasoning_effort = 'low' %}"
	for i := range 8 {
		t.Run(string(rune('a'+i)), func(t *testing.T) {
			t.Parallel()
			for range 4 {
				for _, text := range []string{source, source, changed} {
					got := TemplateControls(text)
					if !reflect.DeepEqual(got, parseTemplateControls(text)) {
						t.Fatal("stale or shared controls")
					}
					if got.Valid() {
						got.Values[0], got.Default = "modified", "modified"
					}
				}
			}
		})
	}
}

func TestTemplateControlsPublishedQwenTemplates(t *testing.T) {
	for _, tc := range []struct {
		file string
		want *model.Thinking
	}{
		{"../model/renderers/testdata/qwen38_chat_template.jinja", &model.Thinking{Values: []any{false, "xhigh", "medium", "low"}, Default: "xhigh"}},
		{"../server/testdata/qwen35_chat_template.jinja", &model.Thinking{Values: []any{false, true}, Default: true}},
	} {
		t.Run(tc.file, func(t *testing.T) {
			source, err := os.ReadFile(tc.file)
			if err != nil {
				t.Fatal(err)
			}
			if got := TemplateControls(string(source)); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("controls = %#v, want %#v", got, tc.want)
			}
		})
	}
}

func TestTemplateControlsRequireDeclaredContract(t *testing.T) {
	const contract = `{% set resolved = reasoning_effort | default("deep") %}
{% if resolved not in ["quick", "deep"] %}{{ raise_exception('unsupported') }}{% endif %}
{% if resolved == "deep" %}think carefully{% endif %}<think></think>`
	for _, tc := range []struct {
		name, source string
		want         *model.Thinking
	}{
		{"future names", contract, &model.Thinking{Values: []any{"quick", "deep"}, Default: "deep"}},
		{"future names with toggle", contract + `{% if enable_thinking %}yes{% endif %}`, &model.Thinking{Values: []any{false, "quick", "deep"}, Default: "deep"}},
		{"prompt prose", `reasoning_effort defaults deep and supports quick/deep <think></think>`, nil},
		{"commented contract", "{# " + contract + " #}", nil},
		{"raw example", "{% raw %}" + contract + "{% endraw %}", nil},
		{"no thinking output", strings.ReplaceAll(strings.ReplaceAll(contract, "<think>", ""), "</think>", ""), nil},
		{"dynamic allowlist", strings.ReplaceAll(contract, `["quick", "deep"]`, "allowed_efforts"), nil},
		{"duplicate allowlist", strings.ReplaceAll(contract, `["quick", "deep"]`, `["deep", "deep"]`), nil},
		{"unknown default", strings.ReplaceAll(contract, `default("deep")`, `default("unknown")`), nil},
		{"unused declaration", strings.ReplaceAll(contract, `{% if resolved == "deep" %}think carefully{% endif %}`, ""), nil},
		{"hardcoded effort", `{% set reasoning_effort = 'deep' %}` + contract, nil},
		{"hardcoded thinking on", `{% set enable_thinking = true %}{% if enable_thinking %}` + contract + `{% endif %}`, nil},
		{"hardcoded thinking off", `{% set enable_thinking = false %}{% if enable_thinking %}` + contract + `{% endif %}`, nil},
		{"thinking overrides false", `{% set enable_thinking = enable_thinking|default(true, true) %}{% if enable_thinking %}` + contract + `{% endif %}`, nil},
		{"thinking default respects caller", `{% set enable_thinking = enable_thinking|default(true) %}{% if enable_thinking %}` + contract + `{% endif %}`, &model.Thinking{Values: []any{false, "quick", "deep"}, Default: "deep"}},
		{"overridden alias", contract + `{% set resolved = 'quick' %}`, nil},
		{"overridden earlier alias", `{% set resolved = 'quick' %}` + contract, nil},
		{"ambiguous defaults", contract + `{% set other = reasoning_effort|default('quick') %}`, nil},
		{"oversized template", contract + strings.Repeat(" ", 1<<20), nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := TemplateControls(tc.source); !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("controls = %#v, want %#v", got, tc.want)
			}
		})
	}
}
