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
	"sync"
	"sync/atomic"
	"testing"
	"time"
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
			case 3:
				fmt.Fprint(w, `{"error":"missing read acknowledgement"}`)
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
	if c, err := runner.beginChatCheckpoint(t.Context(), "test", nil); err != nil || c == nil || c.restored {
		t.Fatalf("malformed acknowledgement: %+v, %v", c, err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("unconfirmed restore discarded a verified slot: %v", err)
	}
	if c, err := runner.beginChatCheckpoint(t.Context(), "test", nil); err != nil || c == nil || !c.restored {
		t.Fatalf("final restore: %+v, %v", c, err)
	}
	if restores.Load() != 4 || erases.Load() != 3 {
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

func TestChatCheckpointRetryAfterFailedPublication(t *testing.T) {
	t.Setenv(checkpointBudgetEnv, "1")
	for _, failure := range []string{"native failure", "short write"} {
		t.Run(failure, func(t *testing.T) {
			cfg := &imageHandoffConfig{directory: filepath.Join(t.TempDir(), ".image-handoff"), auth: "test", budget: 64}
			if err := os.Mkdir(cfg.directory, 0700); err != nil {
				t.Fatal(err)
			}
			var saves atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				n := saves.Add(1)
				if n == 1 && failure == "native failure" {
					w.WriteHeader(http.StatusServiceUnavailable)
					return
				}
				data := []byte("draft+kv")
				if n == 1 {
					data = data[:2]
				}
				if err := os.WriteFile(filepath.Join(cfg.directory, handoffFile), data, 0600); err != nil {
					t.Error(err)
				}
				fmt.Fprint(w, `{"n_written":8}`)
			}))
			defer srv.Close()
			runner := &llamaServerRunner{port: srv.Listener.Addr().(*net.TCPAddr).Port, launch: llamaServerLaunchConfig{handoff: cfg}, cmd: exec.Command("unused"), checkpointRuntime: fmt.Sprintf("%x", sha256.Sum256([]byte("synthetic")))}
			c := runner.checkpoint("session")
			runner.finishChatCheckpoint(t.Context(), c, 6000, nil)
			if files, _, err := c.files(); err != nil || len(files) != 0 {
				t.Fatalf("unexpected published files %v: %v", files, err)
			}
			runner.finishChatCheckpoint(t.Context(), c, 6005, nil)
			runner.finishChatCheckpoint(t.Context(), c, 6010, nil)
			files, _, err := c.files()
			if err != nil || saves.Load() != 2 || len(files) != 1 || runner.checkpointTokens != 6005 {
				t.Fatalf("saves=%d published=%d tokens=%d err=%v", saves.Load(), len(files), runner.checkpointTokens, err)
			}
		})
	}
}

func TestChatCheckpointRestoreLostOwner(t *testing.T) {
	t.Setenv(checkpointBudgetEnv, "1")
	for _, reason := range []string{"cancelled", "deleted"} {
		t.Run(reason, func(t *testing.T) {
			root := t.TempDir()
			cfg := &imageHandoffConfig{directory: filepath.Join(root, "handoff"), auth: "test", budget: 64}
			if err := os.Mkdir(cfg.directory, 0700); err != nil {
				t.Fatal(err)
			}
			runner := &llamaServerRunner{launch: llamaServerLaunchConfig{handoff: cfg}, cmd: exec.Command("unused"), checkpointRuntime: fmt.Sprintf("%x", sha256.Sum256([]byte("synthetic")))}
			session := runner.checkpoint("session")
			if err := os.Mkdir(session.directory, 0700); err != nil {
				t.Fatal(err)
			}
			data := []byte("draft+kv")
			path := filepath.Join(session.directory, fmt.Sprintf("%s%x.slot", session.prefix(), sha256.Sum256(data)))
			if err := os.WriteFile(path, data, 0600); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var erases atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Query().Get("action") {
				case "restore":
					if reason == "cancelled" {
						cancel()
					} else if err := os.WriteFile(filepath.Join(session.directory, session.owner+".deleted"), nil, 0600); err != nil {
						t.Error(err)
					}
					fmt.Fprint(w, `{"n_read":8}`)
				case "erase":
					erases.Add(1)
					fmt.Fprint(w, "{}")
				}
			}))
			defer srv.Close()
			runner.port = srv.Listener.Addr().(*net.TCPAddr).Port
			c, err := runner.beginChatCheckpoint(ctx, "session", nil)
			if c != nil || err != ctx.Err() || erases.Load() != 1 {
				t.Fatalf("restored=%v err=%v erase=%d", c != nil, err, erases.Load())
			}
			if reason == "cancelled" {
				if _, err := os.Stat(path); err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}

func TestCheckpointRejectedProbePreservesOtherSessions(t *testing.T) {
	root := t.TempDir()
	cfg := &imageHandoffConfig{directory: filepath.Join(root, "handoff"), budget: 128, auth: "local", checkpointProbe: true, directRestore: true}
	if err := os.Mkdir(cfg.directory, 0700); err != nil {
		t.Fatal(err)
	}
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var fields struct {
			Probe bool `json:"checkpoint_probe"`
		}
		if err := json.NewDecoder(r.Body).Decode(&fields); err != nil || !fields.Probe {
			t.Errorf("expected sizing only, got %+v: %v", fields, err)
		}
		calls.Add(1)
		http.Error(w, "too expensive", 400)
	}))
	defer srv.Close()
	c := &chatCheckpoint{directory: filepath.Join(root, "slots"), owner: fmt.Sprintf("%064x", 1), runtime: fmt.Sprintf("%064x", 2), budget: 300, maxFile: 128}
	if err := os.Mkdir(c.directory, 0700); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		if err := os.WriteFile(filepath.Join(c.directory, fmt.Sprintf("%064x.%064x.%064x.slot", 10+i, 2, 3)), make([]byte, 100), 0600); err != nil {
			t.Fatal(err)
		}
	}
	runner := &llamaServerRunner{port: srv.Listener.Addr().(*net.TCPAddr).Port, launch: llamaServerLaunchConfig{handoff: cfg}}
	runner.finishChatCheckpoint(t.Context(), c, 4096, nil)
	files, used, err := c.files()
	if err != nil || len(files) != 2 || used != 200 || calls.Load() != 1 {
		t.Fatalf("files %d used %d calls %d err %v", len(files), used, calls.Load(), err)
	}
}

func TestCheckpointDetachedPublication(t *testing.T) {
	for _, mode := range []string{"success", "revoked", "write failure", "other session"} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv(checkpointBudgetEnv, "1")
			root := t.TempDir()
			cfg := &imageHandoffConfig{directory: filepath.Join(root, "handoff"), auth: "test", budget: 4096, checkpointAsync: true}
			if err := os.Mkdir(cfg.directory, 0700); err != nil {
				t.Fatal(err)
			}
			release := make(chan struct{})
			unblock := sync.OnceFunc(func() { close(release) })
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				var fields map[string]any
				if err := json.NewDecoder(r.Body).Decode(&fields); err != nil || fields["checkpoint_async"] != true ||
					fields["checkpoint_target"] != float64(cfg.budget) {
					t.Error("missing capture or budget", fields, err)
				}
				w.Header().Set("X-WildLlama-Checkpoint-Captured", "1")
				fmt.Fprint(w, " ")
				w.(http.Flusher).Flush()
				<-release
				if mode == "write failure" {
					fmt.Fprint(w, "{\"n_written\":0}")
					return
				}
				if err := os.WriteFile(filepath.Join(cfg.directory, handoffFile), []byte("draft+kv"), 0600); err != nil {
					t.Error(err)
				}
				fmt.Fprint(w, "{\"n_written\":8}")
			}))
			defer srv.Close()
			defer unblock()
			s := &llamaServerRunner{port: srv.Listener.Addr().(*net.TCPAddr).Port,
				launch: llamaServerLaunchConfig{handoff: cfg}, cmd: exec.Command("unused"),
				checkpointRuntime: fmt.Sprintf("%x", sha256.Sum256([]byte("synthetic")))}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			c := s.checkpoint("one")
			returned := make(chan struct{})
			go func() {
				s.finishChatCheckpoint(ctx, c, 4096, nil)
				close(returned)
			}()
			select {
			case <-returned:
			case <-time.After(5 * time.Second):
				unblock()
				<-returned
				t.Fatal("disk write held the slot")
			}
			cancel()
			if s.checkpointTokens != 0 || !s.checkpointTime.IsZero() {
				t.Fatal("unpublished turn advanced the throttle")
			}
			if l, err := cfg.lock(); err == nil {
				l.Close()
				t.Fatal("scratch lock released before publication")
			}
			// No second writer, even with enough new tokens.
			s.finishChatCheckpoint(t.Context(), c, 8192, nil)
			if mode == "revoked" {
				if err := os.WriteFile(filepath.Join(c.directory, c.owner+".deleted"), nil, 0600); err != nil {
					t.Fatal(err)
				}
			}
			if mode == "other session" {
				s.checkpointResident = s.checkpoint("two").prefix()
			}
			unblock()
			s.collectChatCheckpoint(t.Context(), 5*time.Second)
			if calls.Load() != 1 || s.checkpointWriting.Load() != nil || (s.checkpointTokens == 4096) != (mode == "success") {
				t.Fatalf("calls %d, tokens %d, pending %t", calls.Load(), s.checkpointTokens, s.checkpointWriting.Load() != nil)
			}
			files, _, err := c.files()
			if err != nil || (len(files) == 1) != (mode == "success" || mode == "other session") {
				t.Fatal(files, err)
			}
			if _, err := os.Stat(filepath.Join(cfg.directory, handoffFile)); !os.IsNotExist(err) {
				t.Fatal("scratch leaked", err)
			}
		})
	}
}

func TestCheckpointCaptureFallbackWaitsForSynchronousResult(t *testing.T) {
	t.Setenv(checkpointBudgetEnv, "1")
	cfg := &imageHandoffConfig{directory: filepath.Join(t.TempDir(), "handoff"), auth: "test", budget: 2048, checkpointAsync: true}
	if err := os.Mkdir(cfg.directory, 0700); err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := os.WriteFile(filepath.Join(cfg.directory, handoffFile), []byte("fallback"), 0600); err != nil {
			t.Error(err)
		}
		fmt.Fprint(w, "{\"n_written\":8}")
	}))
	defer srv.Close()
	s := &llamaServerRunner{port: srv.Listener.Addr().(*net.TCPAddr).Port, launch: llamaServerLaunchConfig{handoff: cfg}, cmd: exec.Command("unused"),
		checkpointRuntime: fmt.Sprintf("%x", sha256.Sum256([]byte("synthetic")))}
	s.finishChatCheckpoint(t.Context(), s.checkpoint("session"), 3300, nil)
	if s.checkpointWriting.Load() != nil || s.checkpointTokens != 3300 {
		t.Fatal("synchronous fallback lost")
	}
}

// Signal the point when the blocked restore actually starts waiting. Avoid
// timers as the trigger for releasing a simulated writer on slower machines.
type checkpointJoinContext struct {
	context.Context
	joined func()
}

func (c checkpointJoinContext) Done() <-chan struct{} {
	c.joined()
	return c.Context.Done()
}

func TestCheckpointSwitchWhilePublishing(t *testing.T) {
	for _, mode := range []string{"returning", "previously saved", "new chat", "same live", "cancel", "revoked"} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv(checkpointBudgetEnv, "1")
			cfg := &imageHandoffConfig{directory: filepath.Join(t.TempDir(), "handoff"), auth: "unit", budget: 4096, checkpointAsync: true}
			if err := os.Mkdir(cfg.directory, 0700); err != nil {
				t.Fatal(err)
			}
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Query().Get("action") != "restore" {
					t.Error("unexpected action")
				}
				fmt.Fprint(w, "{\"n_read\":8}")
			}))
			defer server.Close()
			runner := &llamaServerRunner{port: server.Listener.Addr().(*net.TCPAddr).Port,
				launch: llamaServerLaunchConfig{handoff: cfg}, cmd: exec.Command("unused"),
				checkpointRuntime: fmt.Sprintf("%x", sha256.Sum256([]byte("synthetic")))}
			session := runner.checkpoint("return")
			other := runner.checkpoint("other")
			if err := os.MkdirAll(session.directory, 0700); err != nil {
				t.Fatal(err)
			}
			payload := []byte("12345678")
			target := filepath.Join(session.directory, fmt.Sprintf("%s%x.slot", session.prefix(), sha256.Sum256(payload)))
			pending := &checkpointWrite{prefix: session.prefix(), done: make(chan struct{})}
			if mode == "new chat" || mode == "previously saved" {
				pending.prefix = other.prefix()
			}
			if mode == "previously saved" {
				if err := os.WriteFile(target, payload, 0600); err != nil {
					t.Fatal(err)
				}
			}
			runner.checkpointResident = other.prefix()
			if mode == "same live" {
				runner.checkpointResident = session.prefix()
			}
			lock, err := cfg.lock()
			if err != nil {
				t.Fatal(err)
			}
			release := sync.OnceFunc(func() {
				lock.Close()
				close(pending.done)
			})
			defer release()
			runner.checkpointWriting.Store(pending)
			base, cancel := context.WithCancel(t.Context())
			defer cancel()
			var joined bool
			ctx := checkpointJoinContext{base, sync.OnceFunc(func() {
				joined = true
				switch mode {
				case "cancel":
					cancel()
					return
				case "revoked":
					if err := os.WriteFile(filepath.Join(session.directory, session.owner+".deleted"), nil, 0600); err != nil {
						t.Error(err)
					}
				case "returning":
					if err := os.WriteFile(target, payload, 0600); err != nil {
						t.Error(err)
					}
				}
				release()
			})}
			c, err := runner.beginChatCheckpoint(ctx, "return", nil)
			switch mode {
			case "new chat", "same live":
				if err != nil || c == nil || c.restored || joined {
					t.Fatal("unnecessary wait or restore", joined, c, err)
				}
			case "cancel":
				if !joined || c != nil || !errors.Is(err, context.Canceled) {
					t.Fatal("cancelled restore", joined, c, err)
				}
			case "revoked":
				if !joined || c != nil || err != nil {
					t.Fatal("restored revoked chat", joined, c, err)
				}
			default:
				if !joined || err != nil || c == nil || !c.restored || runner.checkpointWriting.Load() != nil {
					t.Fatal("missed published checkpoint", joined, c, err)
				}
			}
		})
	}
}
