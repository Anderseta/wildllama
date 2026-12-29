package llm

import (
	"context"
	"encoding/json"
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

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
	"golang.org/x/sync/semaphore"
)

func TestImageHandoffSkipsUnconfirmedOrRevokedSlot(t *testing.T) {
	for _, mode := range []string{"restored chat interrupted", "completion interrupted", "already deleted chat"} {
		t.Run(mode, func(t *testing.T) {
			var turns, saves, restores atomic.Int32
			s, c := newCheckpointStorage(t, func(w http.ResponseWriter, req *http.Request, _ string) {
				switch req.URL.Path {
				case "/health":
					w.Write([]byte(`{"status":"ok"}`))
				case "/apply-template":
					http.NotFound(w, req) // legacy runner, use the verified slot
				case "/slots/0":
					switch req.URL.Query().Get("action") {
					case "save":
						saves.Add(1)
						w.Write([]byte(`{"n_written":0}`))
					case "restore":
						restores.Add(1)
						w.Write([]byte(`{"n_read":4}`))
					default:
						t.Errorf("unexpected action %s", req.URL)
					}
				case "/completion", "/v1/chat/completions":
					if turns.Add(1) == 1 && mode != "already deleted chat" {
						http.Error(w, "interrupted", http.StatusServiceUnavailable)
						return
					}
					w.Write([]byte("data: " + `{"stop":true,"choices":[{"finish_reason":"stop"}]}` + "\n\n"))
				default:
					t.Errorf("unexpected route %s", req.URL)
				}
			})
			exe, err := os.Executable()
			if err != nil {
				t.Fatal(err)
			}
			s.cmd, s.sem, s.options = exec.Command(exe), semaphore.NewWeighted(1), api.DefaultOptions()
			switch mode {
			case "restored chat interrupted":
				storeCheckpointTurn(t, c, []byte("slot"), time.Hour)
			case "already deleted chat":
				if err := os.WriteFile(filepath.Join(c.directory, c.owner+".deleted"), nil, 0600); err != nil {
					t.Fatal(err)
				}
			case "completion interrupted":
				s.checkpointResident = c.prefix()
			}
			if mode == "completion interrupted" {
				err = s.Completion(t.Context(), CompletionRequest{Prompt: "test"}, func(CompletionResponse) {})
			} else {
				err = s.Chat(t.Context(), ChatRequest{CheckpointSession: "chat"}, func(ChatResponse) {})
			}
			if (err == nil) != (mode == "already deleted chat") || (restores.Load() == 1) != (mode == "restored chat interrupted") {
				t.Fatalf("turn error=%v restores=%d", err, restores.Load())
			}
			s.SaveImageHandoff(t.Context())
			if saves.Load() != 0 {
				t.Error("offered an unconfirmed or revoked slot for image handoff")
			}
			if mode == "completion interrupted" {
				err = s.Completion(t.Context(), CompletionRequest{Prompt: "test"}, func(CompletionResponse) {})
			} else {
				// Turning off durable storage must not disable image handoff
				// or lose its owner on the next completed chat.
				next := s.checkpoint("next")
				storeCheckpointTurn(t, next, []byte("slot"), time.Hour)
				before := restores.Load()
				t.Setenv(checkpointBudgetEnv, "0")
				err = s.Chat(t.Context(), ChatRequest{CheckpointSession: "next"}, func(ChatResponse) {})
				if restores.Load() != before || s.checkpointResident != next.prefix() {
					t.Error("disabled checkpoint storage restored a turn or lost the handoff owner")
				}
			}
			if err != nil {
				t.Fatal(err)
			}
			s.SaveImageHandoff(t.Context())
			if saves.Load() != 1 {
				t.Errorf("expected one handoff after a complete turn, got %d", saves.Load())
			}
		})
	}
}

func TestImageHandoffPreservesLatestChatPrefix(t *testing.T) {
	t.Setenv(checkpointBudgetEnv, "2")
	root := t.TempDir()
	cfg := &imageHandoffConfig{auth: "private", directory: filepath.Join(root, "handoff"), budget: 256}
	if err := os.Mkdir(cfg.directory, 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(cfg.directory, handoffFile)
	exe := filepath.Join(root, "runner")
	if err := os.WriteFile(exe, []byte("identity"), 0600); err != nil {
		t.Fatal(err)
	}
	values := make(chan string, 3)
	values <- "older-slot"
	values <- "newer-slot"
	values <- "deleted!!!"
	close(values)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Query().Get("action") {
		case "save":
			if err := os.WriteFile(path, []byte(<-values), 0600); err != nil {
				t.Error(err)
			}
			w.Write([]byte(`{"n_written":10}`))
		case "restore":
			b, err := os.ReadFile(path)
			if err != nil || string(b) != "newer-slot" {
				t.Errorf("restored stale state %q (%v)", b, err)
			}
			w.Write([]byte(`{"n_read":10}`))
		default:
			t.Error("unexpected action")
		}
	}))
	defer srv.Close()
	port := srv.Listener.Addr().(*net.TCPAddr).Port
	runner := func() *llamaServerRunner {
		return &llamaServerRunner{sem: semaphore.NewWeighted(1), cmd: exec.Command(exe), port: port, launch: llamaServerLaunchConfig{handoff: cfg, config: LlamaServerConfig{ManifestDigest: "test"}}}
	}
	t.Cleanup(func() {
		suspendedImagePrefix.Lock()
		defer suspendedImagePrefix.Unlock()
		if r := suspendedImagePrefix.receipt; r != nil {
			r.discard()
			suspendedImagePrefix.receipt = nil
		}
	})
	first := runner()
	c := first.checkpoint("chat")
	first.finishChatCheckpoint(t.Context(), c, 4096, nil)
	if !first.sem.TryAcquire(1) {
		t.Fatal("test slot unavailable")
	}
	first.SaveImageHandoff(t.Context())
	first.sem.Release(1)
	if len(values) != 2 {
		t.Fatal("handoff read an active chat slot")
	}
	first.SaveImageHandoff(t.Context())
	next := runner()
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	if err := next.restoreImageHandoff(cancelled); err != context.Canceled {
		t.Fatalf("pre-cancelled restore returned %v", err)
	}
	if err := next.restoreImageHandoff(t.Context()); err != nil {
		t.Fatal(err)
	}
	resumed, err := next.beginChatCheckpoint(t.Context(), "chat", nil)
	if err != nil || resumed == nil || resumed.restored || next.checkpointTokens != 4096 || next.checkpointTime != first.checkpointTime {
		t.Fatalf("first turn reloaded an older checkpoint or lost save throttling: %+v %v", resumed, err)
	}
	next.SaveImageHandoff(t.Context())
	if _, err := os.Stat(path); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(c.directory, c.owner+".deleted"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	fresh := runner()
	if err := fresh.restoreImageHandoff(t.Context()); err != nil || fresh.checkpointResident != "" {
		t.Fatalf("deleted chat reused after handoff: %v", err)
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("revoked handoff remains: %v", err)
	}
}

func TestImageHandoffReleasesStaleReceiptBeforeNextCheckpoint(t *testing.T) {
	for _, cause := range []string{"deleted-chat", "missing-file", "truncated-file"} {
		t.Run(cause, func(t *testing.T) {
			root := t.TempDir()
			cfg := &imageHandoffConfig{directory: filepath.Join(root, "handoff")}
			if err := os.Mkdir(cfg.directory, 0700); err != nil {
				t.Fatal(err)
			}
			lock, err := cfg.lock()
			if err != nil {
				t.Fatal(err)
			}
			r := &imageReceipt{lock: lock, path: filepath.Join(cfg.directory, handoffFile), size: 4, resident: "chat.runtime."}
			if err := os.WriteFile(r.path, []byte("slot"), 0600); err != nil {
				lock.Close()
				t.Fatal(err)
			}
			suspendedImagePrefix.Lock()
			suspendedImagePrefix.receipt = r
			suspendedImagePrefix.Unlock()
			t.Cleanup(func() {
				suspendedImagePrefix.Lock()
				defer suspendedImagePrefix.Unlock()
				if suspendedImagePrefix.receipt == r {
					suspendedImagePrefix.receipt = nil
					r.discard()
				}
			})
			if next, err := cfg.lock(); err == nil {
				next.Close()
				t.Fatal("stole a valid receipt")
			}
			switch cause {
			case "deleted-chat":
				dir := filepath.Join(root, ".chat-checkpoints")
				if err := os.Mkdir(dir, 0700); err != nil {
					t.Fatal(err)
				}
				err = os.WriteFile(filepath.Join(dir, "chat.deleted"), nil, 0600)
			case "missing-file":
				err = os.Remove(r.path)
			case "truncated-file":
				err = os.Truncate(r.path, 2)
			}
			if err != nil {
				t.Fatal(err)
			}
			next, err := cfg.lock()
			if err != nil {
				t.Fatalf("an unusable receipt blocked another session: %v", err)
			}
			next.Close()
			if _, err := os.Stat(r.path); !os.IsNotExist(err) {
				t.Fatalf("unusable receipt was not removed: %v", err)
			}
		})
	}
}

func TestImageHandoffLifecycle(t *testing.T) {
	for _, test := range []string{"restore", "corrupt", "incompatible", "failed-clear", "abandoned-chat-restore", "replaced"} {
		t.Run(test, func(t *testing.T) {
			dir := t.TempDir()
			exe := filepath.Join(dir, "runner")
			if err := os.WriteFile(exe, []byte("runtime identity"), 0600); err != nil {
				t.Fatal(err)
			}
			cfg := &imageHandoffConfig{auth: "private", directory: dir, budget: 64}
			path := filepath.Join(dir, handoffFile)
			previous := filepath.Join(dir, "previous.slot")
			if test == "abandoned-chat-restore" {
				// A peer restoring a full checkpoint died after linking it as
				// resume.bin. Its OS lock was released, but the link survived.
				if err := os.WriteFile(previous, []byte("durable chat prefix"), 0600); err != nil {
					t.Fatal(err)
				}
				if err := os.Link(previous, path); err != nil {
					t.Fatal(err)
				}
			}
			var restores, erases int
			alias := filepath.Join(dir, "split-alias")
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/health" {
					w.Write([]byte(`{"status":"ok"}`))
					return
				}
				var body struct {
					Auth   string `json:"handoff_auth"`
					Budget int    `json:"image_budget"`
				}
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.Auth != "private" || body.Budget != 64 {
					http.Error(w, "bad request", 400)
					return
				}
				switch r.URL.Query().Get("action") {
				case "save":
					if err := os.WriteFile(path, []byte("prefix"), 0600); err != nil {
						t.Error(err)
					}
					w.Write([]byte(`{"n_written":6}`))
				case "restore":
					restores++
					if test == "restore" {
						if _, err := os.Stat(alias); err != nil {
							t.Errorf("split alias removed before the last possible restart: %v", err)
						}
					}
					if test == "failed-clear" {
						http.Error(w, "damaged", 400)
						return
					}
					w.Write([]byte(`{"n_read":6}`))
				case "erase":
					erases++
					http.Error(w, "unavailable", 503)
				}
			}))
			defer srv.Close()
			port := srv.Listener.Addr().(*net.TCPAddr).Port
			runner := &llamaServerRunner{cmd: exec.Command(exe, "--port", strconv.Itoa(port)), port: port, launch: llamaServerLaunchConfig{handoff: cfg, config: LlamaServerConfig{ManifestDigest: "a"}}}
			runner.SaveImageHandoff(context.Background())
			if test == "abandoned-chat-restore" {
				contents, err := os.ReadFile(previous)
				if err != nil || string(contents) != "durable chat prefix" {
					t.Errorf("overwrote a durable chat checkpoint: %q, %v", contents, err)
				}
			}
			if _, err := os.Stat(path); err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				suspendedImagePrefix.Lock()
				defer suspendedImagePrefix.Unlock()
				if r := suspendedImagePrefix.receipt; r != nil {
					r.discard()
					suspendedImagePrefix.receipt = nil
				}
			})
			if lock, err := cfg.lock(); err == nil {
				lock.Close()
				t.Fatal("parallel writer acquired handoff lease")
			}
			if test == "replaced" {
				// A stale receipt should not block a new chat for half an hour
				// or clean up a new writer's file when the path is reused.
				info, err := os.Stat(path)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.Rename(path, previous); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, []byte("second"), 0600); err != nil {
					t.Fatal(err)
				}
				if err := os.Chtimes(path, info.ModTime(), info.ModTime()); err != nil {
					t.Fatal(err)
				}
				next, err := cfg.lock()
				if err != nil {
					t.Fatalf("replaced handoff blocked a new checkpoint: %v", err)
				}
				defer next.Close()
				if data, err := os.ReadFile(path); err != nil || string(data) != "second" {
					t.Fatalf("stale receipt removed a replacement: %q, %v", data, err)
				}
				return
			}
			if test == "corrupt" {
				if err := os.WriteFile(path, []byte("PREFIX"), 0600); err != nil {
					t.Fatal(err)
				}
			}
			if test == "incompatible" {
				runner.launch.config.ManifestDigest = "b"
				if err := runner.restoreImageHandoff(context.Background()); err != nil || restores != 0 {
					t.Fatalf("incompatible restore: %v", err)
				}
				runner.launch.config.ManifestDigest = "a"
			}
			var err error
			if test == "restore" {
				if err := os.Mkdir(alias, 0700); err != nil {
					t.Fatal(err)
				}
				runner.splitDirs = []string{alias}
				_, err = runner.Load(t.Context(), ml.SystemInfo{}, nil, false)
				if _, statErr := os.Stat(alias); !os.IsNotExist(statErr) {
					t.Errorf("split alias survived successful load: %v", statErr)
				}
			} else {
				err = runner.restoreImageHandoff(context.Background())
			}
			if (err != nil) != (test == "failed-clear") {
				t.Fatalf("restore: %v", err)
			}
			if (restores == 1) != (test != "corrupt") || (erases == 1) != (test == "failed-clear") {
				t.Fatalf("restore=%d erase=%d", restores, erases)
			}
			if _, err := os.Stat(path); !os.IsNotExist(err) {
				t.Fatal("checkpoint not discarded")
			}
		})
	}
}

func TestImageHandoffCanceledRestoreKeepsLeaseUntilProcessExit(t *testing.T) {
	dir := t.TempDir()
	exe := filepath.Join(dir, "runner")
	if err := os.WriteFile(exe, []byte("fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	cfg := &imageHandoffConfig{directory: dir, auth: "test", budget: 64}
	path := filepath.Join(dir, handoffFile)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Query().Get("action") {
		case "save":
			if err := os.WriteFile(path, []byte("prefix"), 0600); err != nil {
				t.Error(err)
			}
			w.Write([]byte(`{"n_written":6}`))
		case "restore":
			cancel()
			<-done // aborting HTTP does not stop the native reader
		default:
			t.Error("unexpected slot action")
		}
	}))
	defer srv.Close()
	exit := sync.OnceFunc(func() { close(done) })
	defer exit()
	runner := &llamaServerRunner{cmd: exec.Command(exe), done: done, port: srv.Listener.Addr().(*net.TCPAddr).Port, launch: llamaServerLaunchConfig{handoff: cfg}}
	runner.SaveImageHandoff(t.Context())
	if err := runner.restoreImageHandoff(ctx); err == nil || ctx.Err() == nil {
		t.Fatal("cancelled restore reported success")
	}
	if l, err := cfg.lock(); err == nil {
		l.Close()
		t.Error("handoff lease released while native reader was still active")
	}
	if _, err := os.Stat(path); err != nil {
		t.Errorf("live handoff removed: %v", err)
	}
	exit()
	waitForHandoffCleanup(t, cfg)
}

func TestImageHandoffCanceledSaveReleasesLock(t *testing.T) {
	dir := t.TempDir()
	exe := filepath.Join(dir, "runner")
	if err := os.WriteFile(exe, []byte("fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	started, release := make(chan struct{}), make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		close(started)
		<-release
		w.Write([]byte(`{"n_written":0}`))
	}))
	defer srv.Close()
	cfg := &imageHandoffConfig{directory: dir, auth: "test", budget: 64}
	runner := &llamaServerRunner{cmd: exec.Command(exe), port: srv.Listener.Addr().(*net.TCPAddr).Port, launch: llamaServerLaunchConfig{handoff: cfg}, sem: semaphore.NewWeighted(1)}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	returned := make(chan struct{})
	go func() { runner.SaveImageHandoff(ctx); close(returned) }()
	<-started
	cancel()
	select {
	case <-returned:
	case <-time.After(2 * time.Second):
		close(release)
		t.Fatal("cancellation blocked on the native writer")
	}
	if l, err := cfg.lock(); err == nil {
		l.Close()
		close(release)
		t.Fatal("file lock released during native write")
	}
	if runner.sem.TryAcquire(1) {
		runner.sem.Release(1)
		t.Error("cancelled save admitted a chat while the native writer still held the slot")
	}
	close(release)
	waitForHandoffCleanup(t, cfg)
	if !runner.sem.TryAcquire(1) {
		t.Fatal("native writer did not release the slot after cancellation")
	}
	runner.sem.Release(1)
}

func waitForHandoffCleanup(t *testing.T, cfg *imageHandoffConfig) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if l, err := cfg.lock(); err == nil {
			l.Close()
			if _, err := os.Stat(filepath.Join(cfg.directory, handoffFile)); !os.IsNotExist(err) {
				t.Fatal("canceled checkpoint still present")
			}
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatal("file lock retained after native operation completed")
}
