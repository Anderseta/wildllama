package server

import (
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

// Group alternatives and synthesized byte IDs by frame, never across
// requests. A native token may contain only part of a UTF-8 character.
// Explicit bytes (including an empty slice) always take precedence.
func toAPILogprobs(logprobs []llm.Logprob) []api.Logprob {
	result := make([]api.Logprob, len(logprobs))
	if len(logprobs) == 0 {
		return result
	}
	if len(logprobs) == 1 && len(logprobs[0].TopLogprobs) == 0 {
		t := logprobs[0].TokenLogprob
		if t.Bytes == nil {
			t.Bytes = stringToByteInts(t.Token)
		}
		result[0].TokenLogprob = api.TokenLogprob{Token: t.Token, Logprob: t.Logprob, Bytes: t.Bytes}
		return result
	}
	var alternatives, missing int
	for i := range logprobs {
		lp := &logprobs[i]
		alternatives += len(lp.TopLogprobs)
		if lp.Bytes == nil {
			missing += len(lp.Token)
		}
		for j := range lp.TopLogprobs {
			if alt := &lp.TopLogprobs[j]; alt.Bytes == nil {
				missing += len(alt.Token)
			}
		}
	}
	top := make([]api.TokenLogprob, alternatives)
	ids := make([]int, missing)
	convert := func(token llm.TokenLogprob) api.TokenLogprob {
		raw := token.Bytes
		if n := len(token.Token); raw == nil && n != 0 {
			raw, ids = ids[:n:n], ids[n:]
			for i := range n {
				raw[i] = int(token.Token[i])
			}
		}
		return api.TokenLogprob{Token: token.Token, Logprob: token.Logprob, Bytes: raw}
	}
	for i := range logprobs {
		lp := &logprobs[i]
		result[i].TokenLogprob = convert(lp.TokenLogprob)
		if n := len(lp.TopLogprobs); n > 0 {
			result[i].TopLogprobs, top = top[:n:n], top[n:]
			for j, alt := range lp.TopLogprobs {
				result[i].TopLogprobs[j] = convert(alt)
			}
		}
	}
	return result
}

func stringToByteInts(s string) []int {
	if s == "" {
		return nil
	}
	ints := make([]int, len(s))
	for i := range len(s) {
		ints[i] = int(s[i])
	}
	return ints
}
