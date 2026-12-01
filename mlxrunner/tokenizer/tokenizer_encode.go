package tokenizer

import (
	"runtime"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

const (
	encodeParallelMinInputBytes      = 4 * 1024
	encodeParallelMinChunksPerWorker = 8
)

type encodeChunk struct {
	text      string
	isSpecial bool
}

func (t *Tokenizer) normalize(s string) string {
	if t.normalizeNFC {
		s = norm.NFC.String(s)
	}
	if t.normalizeSpaces {
		s = strings.ReplaceAll(s, " ", "▁")
	}
	return s
}

func (t *Tokenizer) forEachPartChunk(part string, fn func(encodeChunk)) {
	if t.pretokenizer == nil {
		if t.metaspace != nil && t.metaspace.Split {
			start := 0
			for i, r := range part {
				if i > 0 && r == '▁' {
					fn(encodeChunk{text: part[start:i]})
					start = i
				}
			}
			fn(encodeChunk{text: part[start:]})
			return
		}
		fn(encodeChunk{text: part, isSpecial: false})
		return
	}

	if len(t.pretokenizer) == 0 {
		fn(encodeChunk{text: part})
		return
	}
	parts := t.pretokenizer[0].split(part)
	for _, stage := range t.pretokenizer[1:] {
		var next []string
		for _, text := range parts {
			next = append(next, stage.split(text)...)
		}
		parts = next
	}
	for _, text := range parts {
		fn(encodeChunk{text: text})
	}
}

func (t *Tokenizer) appendEncodedChunk(ids []int32, c encodeChunk) []int32 {
	if c.isSpecial {
		if id, ok := t.specialTokens[c.text]; ok {
			return append(ids, id)
		}
		return ids
	}

	return t.encodeChunkInto(c.text, ids)
}

// Encode tokenizes text to token IDs.
// Parallel encoding is used only for very large inputs with enough chunks per worker.
func (t *Tokenizer) Encode(s string, addBOS bool) []int32 {
	// Match normalized=false tokens first so normalization cannot change their
	// identity. Normalized tokens match anywhere in the remaining text, before
	// pretokenizer prefixes are inserted.
	parts := t.specialTokenMatcher.split(s)
	for i := range parts {
		if !parts[i].isSpecial {
			parts[i].text = t.normalize(parts[i].text)
		}
	}
	if len(t.normalizedTokenMatcher.children) > 0 {
		var normalized []encodeChunk
		for _, part := range parts {
			if part.isSpecial {
				normalized = append(normalized, part)
			} else {
				normalized = append(normalized, t.normalizedTokenMatcher.split(part.text)...)
			}
		}
		parts = normalized
	}
	if t.metaspace != nil {
		for i, part := range parts {
			if part.isSpecial {
				continue
			}
			part.text = strings.ReplaceAll(part.text, " ", "▁")
			if (t.metaspace.PrependScheme == "always" || (t.metaspace.PrependScheme == "first" && i == 0)) && !strings.HasPrefix(part.text, "▁") {
				part.text = "▁" + part.text
			}
			parts[i] = part
		}
	}

	var ids []int32
	if addBOS && t.vocab.BOS >= 0 {
		ids = append(ids, t.vocab.BOS)
	}
	// Fast path: encode sequentially without materializing chunk slices.
	if len(s) < encodeParallelMinInputBytes || runtime.GOMAXPROCS(0) == 1 {
		for _, part := range parts {
			if part.isSpecial {
				ids = t.appendEncodedChunk(ids, part)
				continue
			}
			t.forEachPartChunk(part.text, func(c encodeChunk) {
				ids = t.appendEncodedChunk(ids, c)
			})
		}

		return ids
	}

	// For large inputs collect chunks to enable parallel processing.
	var allChunks []encodeChunk
	for _, part := range parts {
		if part.isSpecial {
			allChunks = append(allChunks, part)
			continue
		}
		t.forEachPartChunk(part.text, func(c encodeChunk) {
			allChunks = append(allChunks, c)
		})
	}

	// Encode chunks. Use the parallel path only when the chunk count is
	// large enough to amortize goroutine/synchronization overhead.
	useParallel := true
	numWorkers := runtime.GOMAXPROCS(0)
	if numWorkers > len(allChunks) {
		numWorkers = len(allChunks)
	}
	if numWorkers < 2 || len(allChunks) < numWorkers*encodeParallelMinChunksPerWorker {
		useParallel = false
	}

	if !useParallel {
		for _, c := range allChunks {
			ids = t.appendEncodedChunk(ids, c)
		}
	} else {
		chunksPer := (len(allChunks) + numWorkers - 1) / numWorkers
		results := make([][]int32, numWorkers)
		var wg sync.WaitGroup

		for i := range numWorkers {
			start := i * chunksPer
			end := start + chunksPer
			if end > len(allChunks) {
				end = len(allChunks)
			}
			if start >= end {
				continue
			}

			wg.Add(1)
			go func(i int, chunks []encodeChunk) {
				defer wg.Done()
				var r []int32
				for _, c := range chunks {
					r = t.appendEncodedChunk(r, c)
				}
				results[i] = r
			}(i, allChunks[start:end])
		}
		wg.Wait()

		var tokens int
		for _, r := range results {
			tokens += len(r)
		}
		ids = slices.Grow(ids, tokens)
		for _, r := range results {
			ids = append(ids, r...)
		}
	}

	return ids
}

// encodeChunkInto appends encoded tokens to ids and returns the extended slice.
// Uses BPE merge algorithm for both BPE and SentencePiece tokenization.
func (t *Tokenizer) encodeChunkInto(s string, ids []int32) []int32 {
	if s == "" {
		return ids
	}

	// Apply encoding transformation
	// SentencePiece: replace space with ▁
	// BPE: convert bytes using precomputed table (GPT-2 byte-level encoding)
	encoded := s
	if t.typ == TokenizerSentencePiece {
		encoded = strings.ReplaceAll(s, " ", "▁")
	} else {
		for i := range len(s) {
			if s[i] >= '!' && s[i] <= '~' {
				continue
			}
			// Printable ASCII is unchanged in GPT-2's byte alphabet.
			// Most code identifiers and punctuation need no copy.
			var sb strings.Builder
			sb.Grow(len(s) + (len(s) - i))
			sb.WriteString(s[:i])
			for j := i; j < len(s); j++ {
				sb.WriteRune(byteToRune[s[j]])
			}
			encoded = sb.String()
			break
		}
	}

	// A whole-vocabulary match can bypass ranked merges only when the model
	// requests it. Otherwise a higher-priority pair may split that same word.
	_, firstSize := utf8.DecodeRuneInString(encoded)
	if t.ignoreMerges || firstSize == len(encoded) {
		if id, ok := t.vocab.Reverse[encoded]; ok {
			return append(ids, id)
		}
	}

	return t.encodeBPEMerge(encoded, ids)
}
