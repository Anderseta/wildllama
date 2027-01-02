package llm

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCheckpointSelectsEditedBranchBeforeReadingState(t *testing.T) {
	c := chatCheckpoint{directory: t.TempDir(), owner: strings.Repeat("1", 64), runtime: strings.Repeat("2", 64), maxFile: 65536}
	encode := func(tokens []int) []byte {
		var data []byte
		for _, v := range []uint32{0x67677371, 4, uint32(len(tokens) + 4), 0xffffffff, 1, uint32(len(tokens))} {
			data = binary.LittleEndian.AppendUint32(data, v)
		}
		for _, v := range tokens {
			data = binary.LittleEndian.AppendUint32(data, uint32(v))
		}
		return binary.LittleEndian.AppendUint32(data, 0)
	}
	save := func(b []byte) checkpointFile {
		name := fmt.Sprintf("%s%x.slot", c.prefix(), sha256.Sum256(b))
		if err := os.WriteFile(filepath.Join(c.directory, name), b, 0600); err != nil {
			t.Fatal(err)
		}
		return checkpointFile{name: name, size: int64(len(b))}
	}
	first := make([]int, 600)
	for i := range first {
		first[i] = i % 70
	}
	old := save(encode(first))
	changed := append([]int{}, first...)
	changed[330] = 99
	raw := encode(changed)
	delta := append([]byte(deltaMagic+old.name[130:194]), 1)
	delta = binary.LittleEndian.AppendUint32(delta, uint32(len(raw)))
	recent := save(append(append(delta, raw...), 0))
	for _, test := range []struct {
		prompt []int
		want   string
	}{{first, old.name}, {changed, recent.name}, {[]int{99, 88}, ""}} {
		candidates := c.restoreCandidates([]checkpointFile{recent, old}, func() ([]int, error) { return test.prompt, nil })
		if test.want == "" {
			if len(candidates) != 0 {
				t.Fatal("restoring unrelated history")
			}
		} else if len(candidates) == 0 || candidates[0].name != test.want {
			t.Fatalf("wrong branch: %v", candidates)
		}
	}
	// A third edit shares the same prefix with both branches. Prefer
	// the shorter state regardless of encoded size or modification order.
	short := save(encode(first[:340]))
	edited := append([]int{}, first...)
	edited[330] = 88
	for _, order := range [][]checkpointFile{{recent, old, short}, {old, short, recent}} {
		got := c.restoreCandidates(order, func() ([]int, error) { return edited, nil })
		if len(got) != 3 || got[0].name != short.name || got[1].name != order[0].name {
			t.Fatalf("unstable suffix preference: %v", got)
		}
	}
	other := c
	other.owner = strings.Repeat("3", 64)
	if files := other.restoreCandidates([]checkpointFile{old}, func() ([]int, error) { t.Fatal("tokenized unrelated chat"); return nil, nil }); len(files) != 0 {
		t.Fatal(files)
	}
	matched, full, err := checkpointMatch(bytes.NewReader(encode(first)[:100]), first, nil)
	if err == nil || full || matched != 0 {
		t.Fatal("accepted truncated token list")
	}
}

func TestCheckpointPrefixAtBufferBoundary(t *testing.T) {
	const count = 2048
	prompt := make([]int, count)
	for _, extended := range []bool{true, false} {
		header := []uint32{0x67677371, 4, count}
		if extended {
			header = []uint32{0x67677371, 4, count + 4, 0xffffffff, 1, count}
		}
		var data []byte
		for _, v := range header {
			data = binary.LittleEndian.AppendUint32(data, v)
		}
		start := len(data)
		data = append(data, make([]byte, 4*count)...)
		firstAfterRefill := (4096 - start) / 4
		for _, i := range []int{0, firstAfterRefill - 1, firstAfterRefill, count - 1} {
			// A mismatch is decidable even if later bytes are missing.
			binary.LittleEndian.PutUint32(data[start+4*i:], 0xfffffffe)
			matched, full, err := checkpointMatch(bytes.NewReader(data[:start+4*(i+1)]), prompt, nil)
			if err != nil || full || matched != i {
				t.Fatalf("extended=%v, token %d: got %d, %v, %v", extended, i, matched, full, err)
			}
			binary.LittleEndian.PutUint32(data[start+4*i:], 0)
		}
	}
}

func BenchmarkCheckpointTokenPrefix(b *testing.B) {
	for _, count := range []int{256, 59392} {
		prompt := make([]int, count)
		var data []byte
		for _, v := range []uint32{0x67677371, 4, uint32(count + 4), 0xffffffff, 1, uint32(count)} {
			data = binary.LittleEndian.AppendUint32(data, v)
		}
		for i := range prompt {
			prompt[i] = i % 31000
			data = binary.LittleEndian.AppendUint32(data, uint32(prompt[i]))
		}
		b.Run(fmt.Sprint(count), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				n, full, err := checkpointMatch(bytes.NewReader(data), prompt, nil)
				if err != nil || !full || n != count {
					b.Fatal(n, full, err)
				}
			}
		})
	}
}

func TestCheckpointUsesPreparedWireTokens(t *testing.T) {
	const key = "checkpoint-key-1234"
	// A prepared ChatRequest no longer owns its messages, tool schema or template parameters.
	wire := []byte(`{"messages":[{"role":"user","content":"edited"}],"tools":[{"type":"function"}],"count_tokens":true}`)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil || !bytes.Equal(body, wire) || r.URL.Path != "/apply-template" ||
			r.Header.Get("X-WildLlama-Checkpoint-Tokens") != "1" || r.Header.Get(preparedChatHeader) != key ||
			r.Header.Get("X-Wildllama-Chat-Token-Limit") != "" {
			t.Errorf("incorrect checkpoint template request: %s", body)
		}
		fmt.Fprint(w, `{"tokens":[1,2,3]}`)
	}))
	defer server.Close()
	runner := llamaServerRunner{port: server.Listener.Addr().(*net.TCPAddr).Port}
	tokens, err := runner.checkpointPromptTokens(context.Background(), nativeChatWire{wire}, key)
	if err != nil || len(tokens) != 3 || tokens[2] != 3 {
		t.Fatal(tokens, err)
	}
}

func TestCheckpointUsesCappedChatBody(t *testing.T) {
	runner := &llamaServerRunner{}
	data, err := runner.llamaServerChatRequest(nativeBudgetRequest(1024, true), true)
	if err != nil {
		t.Fatal(err)
	}
	data.CountTokens = true
	counted, err := encodeLlamaServerChatRequest(data)
	if err != nil {
		t.Fatal(err)
	}
	wire := cappedPreparedBody(counted.Bytes(), data.NPredict, 173)
	data.NPredict, data.CountTokens = 173, false
	want, err := encodeLlamaServerChatRequest(data)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got, err := io.ReadAll(r.Body)
		if err != nil || !bytes.Equal(got, want.Bytes()) || r.ContentLength != int64(want.Len()) || len(r.TransferEncoding) != 0 ||
			r.Header.Get(preparedChatHeader) != "" {
			t.Errorf("checkpoint body changed across HTTP, length=%d read=%d error=%v", r.ContentLength, len(got), err)
		}
		fmt.Fprint(w, `{"tokens":[1,2,3]}`)
	}))
	defer srv.Close()
	runner.port = srv.Listener.Addr().(*net.TCPAddr).Port
	for range 2 {
		tokens, err := runner.checkpointPromptTokens(t.Context(), wire, "")
		if err != nil || len(tokens) != 3 {
			t.Fatal(tokens, err)
		}
	}
}

func BenchmarkCheckpointPromptReply(b *testing.B) {
	for _, count := range []int{128, 32768} {
		ids := make([]int, count)
		for i := range ids {
			ids[i] = (i * 73) % 151000
		}
		wire, err := json.Marshal(map[string][]int{"tokens": ids})
		if err != nil {
			b.Fatal(err)
		}
		runner := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(wire)}}
		b.Run(fmt.Sprint(count), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				tokens, err := runner.checkpointPromptTokens(b.Context(), nativeChatWire{[]byte("{}")}, "")
				if err != nil || len(tokens) != count || tokens[count-1] != ids[count-1] {
					b.Fatal(len(tokens), err)
				}
			}
		})
	}
}
