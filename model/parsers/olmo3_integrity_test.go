package parsers

import (
	"strings"
	"testing"
)

func TestOlmo3ArgumentsAreLossless(t *testing.T) {
	const call = `<function_calls>edit(path="ação/📚", meta={"a:b": "日,ê", "quote": "use </function_calls> aqui"})</function_calls>`
	const next = `<function_calls>check(q='café')</function_calls>`
	input := "pré" + call + "pós" + next + "fim"
	for i := 0; i <= len(input); i++ {
		p := ParserForName("olmo3")
		p.Init(nil, nil, nil)
		a, _, first, err := p.Add(input[:i], false)
		if err != nil {
			t.Fatalf("prefix %d: %v", i, err)
		}
		b, _, tail, err := p.Add(input[i:], true)
		calls := append(first, tail...)
		if err != nil || a+b != "prépósfim" || len(calls) != 2 || calls[0].Function.Index != 0 || calls[1].Function.Index != 1 {
			t.Fatalf("split %d: text=%q, calls=%d err=%v", i, a+b, len(calls), err)
		}
		path, _ := calls[0].Function.Arguments.Get("path")
		raw, _ := calls[0].Function.Arguments.Get("meta")
		meta, _ := raw.(map[string]any)
		q, _ := calls[1].Function.Arguments.Get("q")
		if path != "ação/📚" || meta["a:b"] != "日,ê" || meta["quote"] != "use </function_calls> aqui" || q != "café" {
			t.Fatalf("split %d: path=%q, meta=%#v, q=%q", i, path, meta, q)
		}
	}
	value, err := parseOlmo3Value("\"São 👋\\n\x00\\\\n\"")
	if err != nil || value != "São 👋\n\x00\\n" {
		t.Errorf("changed escapes: %q, %v", value, err)
	}
}

func TestOlmo3RejectsInvalidBatch(t *testing.T) {
	for _, args := range []string{`q="`, `q='`, `q=`, `q=2,q=3`, `q={"n":1,"n":2}`, `q={"x":}`, `q=[]]`, `q=[[(])`, `q=NaN`, `q=1e999`, `q=2,,next=3`, `q=[]text`, `q="x" "y"`, `q="a`, `q={'x':1`, `q=` + strings.Repeat("[", 257) + strings.Repeat("]", 257)} {
		t.Run(args[:min(len(args), 40)], func(t *testing.T) {
			p := ParserForName("olmo3")
			p.Init(nil, nil, nil)
			_, _, calls, err := p.Add("<function_calls>first()\nsecond("+args+")</function_calls>", true)
			if err == nil || len(calls) != 0 {
				t.Fatalf("invalid batch: %d calls, err=%v", len(calls), err)
			}
		})
	}
}

func TestOlmo3QuotedUnicode(t *testing.T) {
	f, err := parseOlmo3SingleFunctionCall(`lookup(q="ação 🚀")`)
	value, _ := f.Function.Arguments.Get("q")
	if err != nil || value != "ação 🚀" {
		t.Fatalf("argument %q, err=%v", value, err)
	}
}
