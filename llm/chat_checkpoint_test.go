package llm

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"testing"
)

func TestCheckpointSurvivesTransientRestoreFailure(t *testing.T) {
	root := t.TempDir()
	cfg := &imageHandoffConfig{directory: filepath.Join(root, "handoff"), auth: "private", budget: 128}
	if err := os.Mkdir(cfg.directory, 0700); err != nil {
		t.Fatal(err)
	}
	waiting, cancel := context.WithCancel(t.Context())
	defer cancel()
	var restores, erases atomic.Int32
	native := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Query().Get("action") {
		case "restore":
			switch restores.Add(1) {
			case 1:
				http.Error(w, "runner busy", http.StatusServiceUnavailable)
				return
			case 2:
				cancel() // client leaves while the native restore still owns the slot
				http.Error(w, "native restore interrupted", http.StatusServiceUnavailable)
				return
			}
			fmt.Fprint(w, `{"n_read":8}`)
		case "erase":
			erases.Add(1)
			fmt.Fprint(w, "{}")
		default:
			http.Error(w, "unexpected action", 400)
		}
	}))
	defer native.Close()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	runner := &llamaServerRunner{cmd: exec.Command(exe), port: native.Listener.Addr().(*net.TCPAddr).Port,
		launch: llamaServerLaunchConfig{handoff: cfg, config: LlamaServerConfig{ManifestDigest: "tiny-model"}}}
	session := runner.checkpoint("test")
	if err := os.Mkdir(session.directory, 0700); err != nil {
		t.Fatal(err)
	}
	data := []byte("draft+kv")
	path := filepath.Join(session.directory, fmt.Sprintf("%s%x.slot", session.prefix(), sha256.Sum256(data)))
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if c, err := runner.beginChatCheckpoint(t.Context(), "test", nil); err != nil || c == nil || c.restored {
		t.Fatalf("first restore: %+v, %v", c, err)
	}
	if _, err := runner.beginChatCheckpoint(waiting, "test", nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled restore returned %v", err)
	}
	if c, err := runner.beginChatCheckpoint(t.Context(), "test", nil); err != nil || c == nil || !c.restored {
		t.Fatalf("final restore: %+v, %v", c, err)
	}
	if restores.Load() != 3 || erases.Load() != 2 {
		t.Fatalf("restores=%d erases=%d", restores.Load(), erases.Load())
	}
}

func TestChatCheckpointRestartIsolationAndDeletion(t *testing.T) {
	root := t.TempDir()
	cfg := &imageHandoffConfig{directory: filepath.Join(root, ".image-handoff"), auth: "private", budget: 64}
	if err := os.Mkdir(cfg.directory, 0700); err != nil {
		t.Fatal(err)
	}
	exe := filepath.Join(root, "runner")
	if err := os.WriteFile(exe, []byte("runner"), 0600); err != nil {
		t.Fatal(err)
	}
	var restores, saves int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var data map[string]any
		if json.NewDecoder(r.Body).Decode(&data) != nil || data["handoff_auth"] != "private" || data["filename"] != handoffFile {
			t.Error("invalid native request")
			w.WriteHeader(400)
			return
		}
		switch r.URL.Query().Get("action") {
		case "save":
			saves++
			if err := os.WriteFile(filepath.Join(cfg.directory, handoffFile), []byte("draft+kv"), 0600); err != nil {
				t.Error(err)
			}
			fmt.Fprint(w, `{"n_written":8}`)
		case "restore":
			restores++
			b, _ := os.ReadFile(filepath.Join(cfg.directory, handoffFile))
			if string(b) != "draft+kv" {
				t.Error("invalid restore")
			}
			fmt.Fprint(w, `{"n_read":8}`)
		}
	}))
	defer server.Close()
	port := server.Listener.Addr().(*net.TCPAddr).Port
	runner := func(model string) *llamaServerRunner {
		return &llamaServerRunner{cmd: exec.Command(exe, "--port", strconv.Itoa(port)), port: port, launch: llamaServerLaunchConfig{handoff: cfg, config: LlamaServerConfig{ManifestDigest: model}}}
	}
	ctx := context.Background()
	r := runner("a")
	c, err := r.beginChatCheckpoint(ctx, "project", nil)
	if err != nil || c == nil {
		t.Fatal(err)
	}
	r.finishChatCheckpoint(ctx, c, 100, nil)
	if saves != 0 {
		t.Fatal("short chat persisted")
	}
	r.finishChatCheckpoint(ctx, c, 6000, nil)
	r.finishChatCheckpoint(ctx, c, 6005, nil)
	if saves != 1 {
		t.Fatal("repeated checkpoint")
	}
	begin := func(r *llamaServerRunner, id string) *chatCheckpoint {
		cc, e := r.beginChatCheckpoint(ctx, id, nil)
		if e != nil {
			t.Fatal(e)
		}
		return cc
	}
	begin(r, "project")
	begin(runner("b"), "project")
	begin(runner("a"), "other")
	if restores != 0 {
		t.Fatal("incompatible or already warm restore")
	}
	// Replacing just the native core must invalidate disk state across launches.
	lib := filepath.Join(root, "llama.dll")
	if err := os.WriteFile(lib, []byte("new core"), 0600); err != nil {
		t.Fatal(err)
	}
	begin(runner("a"), "project")
	if restores != 0 {
		t.Fatal("restored state from a different native core")
	}
	if err := os.Remove(lib); err != nil {
		t.Fatal(err)
	}
	r = runner("a")
	resumed := begin(r, "project")
	cached := 5980
	r.finishChatCheckpoint(ctx, resumed, 6004, &cached)
	if saves != 1 {
		t.Fatal("small resumed turn rewrote its snapshot")
	}
	if restores != 1 {
		t.Fatal("missing restart restore")
	}
	files, _, _ := c.files()
	if len(files) != 1 {
		t.Fatal(files)
	}
	slot := filepath.Join(c.directory, files[0].name)
	_, err = runner("a").beginChatCheckpoint(ctx, "project", func() ([]int, error) {
		// Change the size between directory enumeration and verification.
		// A failed read of the expected extent is not a completed checksum.
		if err := os.WriteFile(slot, []byte("changed size"), 0600); err != nil {
			t.Fatal(err)
		}
		return nil, fmt.Errorf("no tokenization")
	})
	if _, statErr := os.Stat(slot); err != nil || statErr != nil || restores != 1 {
		t.Fatal("checkpoint removed or restored after an inconclusive read", err, statErr)
	}
	if err := os.WriteFile(slot, []byte("corrupt!"), 0600); err != nil {
		t.Fatal(err)
	}
	begin(runner("a"), "project")
	if restores != 1 {
		t.Fatal("corrupt snapshot submitted")
	}
	if err := os.WriteFile(filepath.Join(c.directory, c.owner+".deleted"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	if begin(r, "project") != nil {
		t.Fatal("revoked session admitted")
	}
	r.finishChatCheckpoint(ctx, c, 12000, nil)
	if saves != 1 {
		t.Fatal("deleted checkpoint republished")
	}
}
