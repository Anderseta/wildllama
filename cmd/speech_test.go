package cmd

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"testing/iotest"
	"time"
)

func TestSpeechCut(t *testing.T) {
	long := strings.Repeat("This sentence is long enough to say. ", 3)
	for _, tc := range []struct {
		text string
		want int
	}{
		{"Too short to say yet. ", 0},
		{"Heading\n\nBody", 7},
		{long + "And then", len(long) - 1},
		{"no sentence end yet " + strings.Repeat("words ", 20), 0},
	} {
		if got := speechCut(tc.text); got != tc.want {
			t.Errorf("speechCut(%q) = %d, want %d", tc.text, got, tc.want)
		}
	}
}

// Speech starts once a few sentences arrive, before the input ends.
func TestSpeechPiecesStream(t *testing.T) {
	r, w := io.Pipe()
	pieces := speechPieces(t.Context(), r)
	go w.Write([]byte(strings.Repeat("This sentence is long enough to say. ", 3) + "Unfinished"))
	select {
	case p := <-pieces:
		if p.err != nil || !strings.HasSuffix(p.text, "to say.") {
			t.Errorf("first piece = %+v", p)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("speech waited for the end of the input")
	}
	go func() {
		w.Write([]byte(" tail"))
		w.Close()
	}()
	var rest []string
	for p := range pieces {
		if p.err != nil {
			t.Fatal(p.err)
		}
		rest = append(rest, p.text)
	}
	if !slices.Equal(rest, []string{"Unfinished tail"}) {
		t.Errorf("rest = %q", rest)
	}
}

func TestSpeechInterruptedPipe(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(speechTestWAV())
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)
	var out bytes.Buffer
	r := io.MultiReader(strings.NewReader("part one\r\n\r\nunfinished"), iotest.ErrReader(io.ErrUnexpectedEOF))
	if err := speakTo(t.Context(), "fixture", "", r, &out); !errors.Is(err, io.ErrUnexpectedEOF) || out.Len() != 0 {
		t.Fatalf("interrupted pipe produced %d bytes, error %v", out.Len(), err)
	}
	reader, writer := io.Pipe()
	defer writer.Close()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- speakTo(ctx, "fixture", "", reader, &out) }()
	if _, err := io.WriteString(writer, "waiting"); err != nil {
		t.Fatal(err)
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("lost cancellation: %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("cancellation waited for EOF")
	}
}

func TestSpeechJoinsCompleteWAV(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write(speechTestWAV())
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)
	var out bytes.Buffer
	err := speakTo(t.Context(), "fixture", "", strings.NewReader("one\r\n\r\ntwo"), &out)
	want := append(speechTestWAV(), 1, 0, 2, 0)
	setWAVSizes(want)
	if err != nil || !bytes.Equal(out.Bytes(), want) {
		t.Fatalf("joined WAV: %x, %v", out.Bytes(), err)
	}
}

func TestSpeechPipeBoundedBeforeEOF(t *testing.T) {
	reader, writer := io.Pipe()
	defer reader.Close()
	defer writer.Close()
	pieces := speechPieces(t.Context(), reader)
	text := strings.Repeat("x", maxSpeechInput-1) + "🦆"
	go func() {
		_, _ = io.WriteString(writer, text[:len(text)-1])
		_, _ = io.WriteString(writer, text[len(text)-1:]+"fim")
	}()
	select {
	case p := <-pieces:
		if p.err != nil || p.text != text {
			t.Fatalf("split UTF-8 character or lost input: %+v", p)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("long unpunctuated input waited for EOF")
	}
	writer.Close()
	if p := <-pieces; p.err != nil || p.text != "fim" {
		t.Fatalf("tail = %+v", p)
	}
}

func TestSpeechChunks(t *testing.T) {
	for _, tc := range []struct {
		text  string
		limit int
		want  []string
	}{
		{"Hello.", 100, []string{"Hello."}},
		{"One.\n\n Two.\r\n\r\nThree.", 100, []string{"One.", "Two.", "Three."}},
		{"One two. Three four. Five six.", 21, []string{"One two. Three four.", "Five six."}},
		{"one two three four", 10, []string{"one two", "three four"}},
		{"abcdefghijkl", 5, []string{"abcde", "fghij", "kl"}},
		{"ééééé", 2, []string{"éé", "éé", "é"}},
		{" \n\n ", 100, nil},
	} {
		if got := speechChunks(tc.text, tc.limit); !slices.Equal(got, tc.want) {
			t.Errorf("speechChunks(%q, %d) = %q, want %q", tc.text, tc.limit, got, tc.want)
		}
	}
}

func speechTestWAV() []byte {
	return []byte("RIFF\xff\xff\xff\xffWAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\xc0\x5d\x00\x00\x80\xbb\x00\x00\x02\x00\x10\x00data\xff\xff\xff\xff\x01\x00\x02\x00")
}

func TestSynthesizeChecksWAVBeforeResizing(t *testing.T) {
	fixed := speechTestWAV()
	setWAVSizes(fixed)
	withMetadata := append([]byte{}, fixed[:36]...)
	withMetadata = append(withMetadata, "JUNK\x03\x00\x00\x00abc\x00"...)
	withMetadata = append(withMetadata, fixed[36:]...)
	binary.LittleEndian.PutUint32(withMetadata[4:], uint32(len(withMetadata)-8))
	wrongRate := speechTestWAV()
	binary.LittleEndian.PutUint32(wrongRate[24:], 16000)
	for _, tc := range []struct {
		name  string
		data  []byte
		valid bool
	}{
		{"streamed", speechTestWAV(), true},
		{"known sizes", fixed, true},
		{"metadata and padding", withMetadata, true},
		{"not a WAV", bytes.Repeat([]byte("x"), 64), false},
		{"truncated by a sample", fixed[:46], false},
		{"streamed partial sample", speechTestWAV()[:47], false},
		{"wrong sample rate", wrongRate, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = w.Write(tc.data)
			}))
			defer srv.Close()
			t.Setenv("OLLAMA_HOST", srv.URL)
			wav, err := synthesize(t.Context(), "fixture", "", "olá")
			if tc.valid && (err != nil || !bytes.Equal(wav, fixed)) {
				t.Fatalf("got %x, %v, want a normalized WAV", wav, err)
			}
			if !tc.valid && (err == nil || wav != nil) {
				t.Fatalf("returned invalid audio: %x, %v", wav, err)
			}
		})
	}
}

func TestSynthesize(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct{ Input, Voice string }
		if r.URL.Path != "/v1/audio/speech" || json.NewDecoder(r.Body).Decode(&req) != nil || req.Input == "" || req.Voice != "Toby" {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":{"message":"input is required"}}`))
			return
		}
		w.Write(speechTestWAV())
	}))
	defer srv.Close()
	t.Setenv("OLLAMA_HOST", srv.URL)

	wav, err := synthesize(t.Context(), "phonon", "Toby", "hello")
	if err != nil || binary.LittleEndian.Uint32(wav[4:]) != 40 || binary.LittleEndian.Uint32(wav[40:]) != 4 {
		t.Fatalf("WAV lengths not recorded: %x, %v", wav, err)
	}
	if _, err := synthesize(t.Context(), "phonon", "Toby", ""); err == nil || err.Error() != "input is required" {
		t.Fatalf("server error lost: %v", err)
	}
}
