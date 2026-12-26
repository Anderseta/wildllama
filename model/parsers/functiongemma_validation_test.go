package parsers

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/stretchr/testify/require"
)

func TestFunctionGemmaRejectsMalformedCalls(t *testing.T) {
	for _, body := range []string{
		"", "not a call", "call:{}", "call:   {}", "prefix call:run{}", "call:run{} suffix",
		"call:run{}call:other{}", "call:run{missing}", "call:run{x:1,missing}",
		"call:run{:1}", "call:run{x:}", "call:run{x:1,,y:2}", "call:run{x:1,x:2}", "call:run{x:1 y:2}",
		"call:run{x:{a:1,oops}}", "call:run{x:[1,,2]}", "call:run{x:[1,2}}",
		"call:run{x:<escape>unfinished}", "call:run{x:<escape>ok<escape>extra}",
	} {
		t.Run(body, func(t *testing.T) {
			p := &FunctionGemmaParser{}
			p.Init(nil, nil, nil)
			_, err := p.parseToolCall(body)
			require.Error(t, err)
			// Never publish an earlier sibling from the same malformed batch.
			good := functionGemmaFunctionCallOpen + "call:first{}" + functionGemmaFunctionCallClose
			_, _, calls, err := p.Add(good+functionGemmaFunctionCallOpen+body+functionGemmaFunctionCallClose, true)
			require.Error(t, err)
			require.Empty(t, calls)
		})
	}
}

func TestFunctionGemmaEscapedDelimitersAndNewlines(t *testing.T) {
	value := "  a,b:{c}\r\n日本語 " + functionGemmaFunctionCallClose + functionGemmaFunctionCallOpen + "call:literal{}" + functionGemmaFunctionCallClose + "\n "
	input := "before" + functionGemmaFunctionCallOpen + "call:write{\n data: [{text: <escape>" + value + "<escape>,ok: true},[]], empty: <escape><escape>\n}" + functionGemmaFunctionCallClose + "after"
	for _, size := range []int{1, 7, len(input)} {
		p := &FunctionGemmaParser{}
		p.Init(nil, nil, nil)
		var text strings.Builder
		var calls []api.ToolCall
		for start := 0; start < len(input); start += size {
			end := min(len(input), start+size)
			content, _, parsed, err := p.Add(input[start:end], false)
			require.NoError(t, err)
			text.WriteString(content)
			calls = append(calls, parsed...)
		}
		require.Equal(t, FunctionGemmaCollectingContent, p.state)
		require.Equal(t, "beforeafter", text.String())
		require.Len(t, calls, 1)
		require.Equal(t, "write", calls[0].Function.Name)
		require.Equal(t, map[string]any{
			"data":  []any{map[string]any{"text": value, "ok": true}, []any{}},
			"empty": "",
		}, calls[0].Function.Arguments.ToMap())
		require.Contains(t, p.PreservedTokens(), "<escape>")
	}
}

func TestFunctionGemmaWholeArguments(t *testing.T) {
	p := &FunctionGemmaParser{}
	p.Init(nil, nil, nil)
	body := "call:lookup{id:123abc,date:2026-01-10,time:12:30,url:https://example.invalid,seed:18446744073709551615,x:-1.5e-4,labels:[],raw:<escape>0012<escape>,word:NaN}"
	_, _, calls, err := p.Add(functionGemmaFunctionCallOpen+body+functionGemmaFunctionCallClose, true)
	require.NoError(t, err)
	require.Len(t, calls, 1)
	args := calls[0].Function.Arguments
	require.Equal(t, map[string]any{
		"id": "123abc", "date": "2026-01-10", "time": "12:30", "url": "https://example.invalid",
		"seed": ^uint64(0), "x": -1.5e-4,
		"labels": []any{}, "raw": "0012", "word": "NaN",
	}, args.ToMap())
	_, err = json.Marshal(args)
	require.NoError(t, err)
}

func TestFunctionGemmaLiteralEscapeAndReuse(t *testing.T) {
	p := &FunctionGemmaParser{}
	p.Init(nil, nil, nil)
	prefix := functionGemmaFunctionCallOpen + "call:write{message:<escape>"
	_, _, calls, err := p.Add(prefix+"abandoned"+functionGemmaFunctionCallClose, false)
	require.NoError(t, err)
	require.Empty(t, calls)
	require.Equal(t, FunctionGemmaCollectingToolCalls, p.state)

	// FunctionGemmaRenderer surrounds a string with markers without
	// rewriting literal marker text inside the string.
	for _, value := range []string{"<escape>", "use <escape> to quote text", "}" + functionGemmaFunctionCallClose} {
		p.Init(nil, nil, nil)
		_, _, calls, err = p.Add(prefix+value+"<escape>,meta:{}}"+functionGemmaFunctionCallClose, false)
		require.NoError(t, err)
		require.Len(t, calls, 1)
		require.Equal(t, 0, calls[0].Function.Index)
		require.Equal(t, map[string]any{"message": value, "meta": map[string]any{}}, calls[0].Function.Arguments.ToMap())
	}
}

func TestFunctionGemmaFinalContentAndIncompleteCall(t *testing.T) {
	p := &FunctionGemmaParser{}
	p.Init(nil, nil, nil)
	first, _, _, err := p.Add("plain <start_function", false)
	require.NoError(t, err)
	last, _, calls, err := p.Add("", true)
	require.NoError(t, err)
	require.Equal(t, "plain <start_function", first+last)
	require.Empty(t, calls)
	for _, body := range []string{"", "call:write{", "call:write{}"} {
		p.Init(nil, nil, nil)
		_, _, calls, err = p.Add(functionGemmaFunctionCallOpen+body, false)
		require.NoError(t, err)
		require.Empty(t, calls)
		require.Equal(t, FunctionGemmaCollectingToolCalls, p.state)
		_, _, calls, err = p.Add("", true)
		require.Error(t, err)
		require.Empty(t, calls)
	}
}
