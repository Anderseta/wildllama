package llm

import (
	"bytes"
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
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"golang.org/x/sync/semaphore"
)

func newCheckpointStorage(t testing.TB, handle func(http.ResponseWriter, *http.Request, string)) (*llamaServerRunner, *chatCheckpoint) {
	t.Helper()
	t.Setenv(checkpointBudgetEnv, "1")
	t.Setenv(checkpointDeltaEnv, "1")
	cfg := &imageHandoffConfig{
		directory: filepath.Join(t.TempDir(), "handoff"), budget: 256,
		checkpointProbe: true, directRestore: true,
	}
	if err := os.Mkdir(cfg.directory, 0700); err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		handle(w, req, filepath.Join(cfg.directory, handoffFile))
	}))
	t.Cleanup(srv.Close)
	runner := &llamaServerRunner{
		port: srv.Listener.Addr().(*net.TCPAddr).Port, cmd: exec.Command("unused"),
		launch: llamaServerLaunchConfig{handoff: cfg}, checkpointRuntime: strings.Repeat("b", 64),
	}
	c := runner.checkpoint("chat")
	if err := os.Mkdir(c.directory, 0700); err != nil {
		t.Fatal(err)
	}
	return runner, c
}

func storeCheckpointTurn(t testing.TB, c *chatCheckpoint, data []byte, age time.Duration) string {
	t.Helper()
	path := filepath.Join(c.directory, fmt.Sprintf("%s%x.slot", c.prefix(), sha256.Sum256(data)))
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	then := time.Now().Add(-age)
	if err := os.Chtimes(path, then, then); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestCheckpointSizesBeforeEviction(t *testing.T) {
	for _, tc := range []struct {
		name            string
		base, needed    int
		delta, wantSave bool
	}{
		{"fits free space", 220, 130, false, true},
		{"preserve only keyframe", 220, 160, false, false},
		{"replace delta", 130, 160, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var probes, saves atomic.Int32
			s, c := newCheckpointStorage(t, func(w http.ResponseWriter, req *http.Request, scratch string) {
				var fields struct {
					Probe  bool `json:"checkpoint_probe"`
					Budget int  `json:"image_budget"`
					Target int  `json:"checkpoint_target"`
				}
				if err := json.NewDecoder(req.Body).Decode(&fields); err != nil || fields.Target != 120 {
					t.Errorf("unexpected sizing request: %+v, %v", fields, err)
					return
				}
				if fields.Probe {
					if probes.Add(1) == 1 && fields.Budget != 240 {
						t.Errorf("initial probe budget = %d, want full cap", fields.Budget)
					}
					if fields.Budget < tc.needed {
						w.WriteHeader(http.StatusBadRequest)
						return
					}
				} else {
					saves.Add(1)
					if fields.Budget != tc.needed {
						t.Errorf("save budget = %d, want %d", fields.Budget, tc.needed)
					}
					if err := os.WriteFile(scratch, make([]byte, tc.needed), 0600); err != nil {
						t.Error(err)
					}
				}
				fmt.Fprintf(w, `{"n_written":%d}`, tc.needed)
			})
			s.launch.handoff.checkpointAsync = true
			c.budget, c.maxFile = 360, 240
			base := storeCheckpointTurn(t, c, bytes.Repeat([]byte("x"), tc.base), time.Hour)
			if tc.delta {
				header := []byte(deltaMagic + filepath.Base(base)[130:194])
				storeCheckpointTurn(t, c, append(append(header, copyRecord(40, 0)...), 0), time.Minute)
			}
			save := &checkpointWrite{fullOnly: true, target: 120, captured: make(chan struct{})}
			s.writeChatCheckpoint(t.Context(), c, save)
			if _, err := os.Stat(base); err != nil {
				t.Fatal("lost independent keyframe", err)
			}
			files, used, err := c.files()
			if err != nil || used > c.budget || len(files) != 1+int(saves.Load()) || probes.Load() == 0 ||
				(saves.Load() == 1) != tc.wantSave || save.published.IsZero() == tc.wantSave || save.fullTooLarge == tc.wantSave {
				t.Fatalf("files=%d bytes=%d probes=%d saves=%d state=%+v err=%v", len(files), used, probes.Load(), saves.Load(), save, err)
			}
		})
	}
}

func BenchmarkCheckpointFullSaveWithFreeSpace(b *testing.B) {
	next := make([]byte, 4096)
	s, c := newCheckpointStorage(b, func(w http.ResponseWriter, req *http.Request, scratch string) {
		var fields struct {
			Probe bool `json:"checkpoint_probe"`
		}
		if err := json.NewDecoder(req.Body).Decode(&fields); err != nil {
			b.Error(err)
			return
		}
		if !fields.Probe {
			if err := os.WriteFile(scratch, next, 0600); err != nil {
				b.Error(err)
			}
		}
		fmt.Fprintf(w, `{"n_written":%d}`, len(next))
	})
	s.launch.handoff.checkpointAsync = true
	c.budget, c.maxFile = 12<<20, 8<<20
	// Keep the large keyframe newest while replacing the same small turn
	// so each iteration has identical candidates and free space.
	storeCheckpointTurn(b, c, make([]byte, 7<<20), -time.Hour)
	storeCheckpointTurn(b, c, next, time.Hour)
	b.ReportAllocs()
	for b.Loop() {
		save := &checkpointWrite{fullOnly: true, target: c.budget / 3, captured: make(chan struct{})}
		s.writeChatCheckpoint(b.Context(), c, save)
		if save.published.IsZero() {
			b.Fatal("full save failed")
		}
	}
}

func TestCheckpointRejectsBrokenIncrementalSave(t *testing.T) {
	base := bytes.Repeat([]byte("a"), 200)
	header := []byte(fmt.Sprintf("%s%x", deltaMagic, sha256.Sum256(base)))
	previous := append(append(bytes.Clone(header), copyRecord(90, 1)...), 0)
	for _, tc := range []struct {
		name    string
		records []byte
		async   bool
	}{
		{"missing end", copyRecord(120, 0), false},
		{"truncated literal", []byte{1, 5, 0, 0, 0, 'x'}, false},
		{"invalid span", append(copyRecord(120, 90), 0), false},
		{"over budget", append(append(copyRecord(160, 0), copyRecord(110, 0)...), 0), false},
		{"trailing bytes", append(copyRecord(120, 0), 0, 1), true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			s, c := newCheckpointStorage(t, func(w http.ResponseWriter, req *http.Request, scratch string) {
				if req.URL.Query().Get("action") != "save" {
					t.Error("unexpected request", req.URL)
				}
				if tc.async {
					w.Header().Set("X-WildLlama-Checkpoint-Captured", "1")
				}
				data := []byte("new full slot")
				if calls.Add(1) == 1 {
					data = append(bytes.Clone(header), tc.records...)
				}
				if err := os.WriteFile(scratch, data, 0600); err != nil {
					t.Error(err)
				}
				fmt.Fprintf(w, "{\"n_written\":%d}", len(data))
			})
			s.launch.handoff.checkpointAsync = tc.async
			storeCheckpointTurn(t, c, base, time.Hour)
			old := storeCheckpointTurn(t, c, previous, time.Minute)
			s.finishChatCheckpoint(t.Context(), c, 4000, nil)
			s.collectChatCheckpoint(t.Context(), 5*time.Second)
			if s.checkpointWriting.Load() != nil || !s.checkpointTime.IsZero() {
				t.Fatal("incomplete delta advanced the save throttle")
			}
			if b, err := os.ReadFile(old); err != nil || !bytes.Equal(b, previous) {
				t.Fatal("lost the last complete turn", err)
			}
			s.finishChatCheckpoint(t.Context(), c, 4001, nil)
			s.collectChatCheckpoint(t.Context(), 5*time.Second)
			if calls.Load() != 2 || s.checkpointTokens != 4001 {
				t.Fatalf("no retry after rejected delta: saves=%d tokens=%d", calls.Load(), s.checkpointTokens)
			}
		})
	}
}

func TestCheckpointCleanupKeepsSameSizeReplacement(t *testing.T) {
	_, c := newCheckpointStorage(t, nil)
	path := storeCheckpointTurn(t, c, []byte("saved"), time.Hour)
	files, _, err := c.files()
	if err != nil || len(files) != 1 {
		t.Fatalf("enumerate: %v, %+v", err, files)
	}
	old := files[0]
	// A repaired slot can have the same name, byte count and timestamp.
	if err := os.Rename(path, path+".old"); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("saved"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, old.modified, old.modified); err != nil {
		t.Fatal(err)
	}
	if err := c.removeCheckpoint(old); err == nil {
		t.Fatal("deleted the replacement using the old directory listing")
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatal(err)
	}
	files, _, err = c.files()
	if err != nil || len(files) != 1 || c.removeCheckpoint(files[0]) != nil {
		t.Fatalf("could not retire the replacement from a fresh listing: %v", err)
	}
}

func TestCheckpointFullRetryReleasesDeltaBase(t *testing.T) {
	t.Setenv(checkpointDeltaEnv, "1")
	var calls atomic.Int32
	s, c := newCheckpointStorage(t, func(w http.ResponseWriter, req *http.Request, scratch string) {
		if calls.Add(1) == 1 {
			if _, err := os.Stat(scratch + ".base"); err != nil {
				t.Errorf("expected a pinned base for the first save: %v", err)
			}
			http.Error(w, "failed delta", http.StatusInternalServerError)
			return
		}
		if _, err := os.Stat(scratch + ".base"); !errors.Is(err, os.ErrNotExist) {
			t.Error("full save still pins the failed delta's base")
		}
		if err := os.WriteFile(scratch, []byte("next"), 0600); err != nil {
			t.Error(err)
		}
		fmt.Fprint(w, "{\"n_written\":4}")
	})
	storeCheckpointTurn(t, c, []byte("base"), time.Hour)
	s.finishChatCheckpoint(t.Context(), c, 2048, nil)
	if calls.Load() != 2 || s.checkpointTokens != 2048 {
		t.Fatalf("full retry did not publish, saves=%d tokens=%d", calls.Load(), s.checkpointTokens)
	}
}

func TestCheckpointDirectRestoreChecksLogicalSize(t *testing.T) {
	var erases, restores atomic.Int32
	base := bytes.Repeat([]byte("a"), 200)
	s, c := newCheckpointStorage(t, func(w http.ResponseWriter, req *http.Request, scratch string) {
		switch req.URL.Query().Get("action") {
		case "erase":
			erases.Add(1)
			fmt.Fprint(w, "{}")
		case "restore":
			if restores.Add(1) == 1 {
				b, err := os.ReadFile(scratch)
				if err != nil || !bytes.HasPrefix(b, []byte(deltaMagic)) {
					t.Errorf("expected a direct delta restore: %v", err)
				}
				fmt.Fprint(w, `{"n_read":95}`)
				return
			}
			fmt.Fprintf(w, "{\"n_read\":%d}", len(base))
		default:
			t.Error("unexpected request", req.URL)
		}
	})
	storeCheckpointTurn(t, c, base, time.Hour)
	header := []byte(fmt.Sprintf("%s%x", deltaMagic, sha256.Sum256(base)))
	storeCheckpointTurn(t, c, append(append(header, copyRecord(96, 0)...), 0), time.Minute)
	restored, err := s.beginChatCheckpoint(t.Context(), "chat", nil)
	if err != nil || restored == nil || !restored.restored || restores.Load() != 2 || erases.Load() != 1 {
		t.Fatalf("short delta restore was not reset before fallback: restores=%d erases=%d err=%v", restores.Load(), erases.Load(), err)
	}
}

func TestCheckpointRestoreCountsOtherSessions(t *testing.T) {
	// A legacy reader must materialize its delta. Unrelated slots still
	// count against that allocation, even when they cannot be restored.
	base := bytes.Repeat([]byte("x"), 200)
	delta := append([]byte(fmt.Sprintf("%s%x", deltaMagic, sha256.Sum256(base))), copyRecord(96, 0)...)
	delta = append(delta, 0)
	s, c := newCheckpointStorage(t, func(w http.ResponseWriter, req *http.Request, scratch string) {
		data, err := os.ReadFile(scratch)
		if err != nil || !bytes.Equal(data, base) || req.URL.Query().Get("action") != "restore" {
			t.Errorf("expected independent keyframe, got %d bytes: %v", len(data), err)
		}
		fmt.Fprintf(w, `{"n_read":%d}`, len(data))
	})
	s.launch.handoff.directRestore = false
	storeCheckpointTurn(t, c, base, time.Hour)
	storeCheckpointTurn(t, c, delta, time.Minute)
	other := make([]byte, c.budget-int64(len(base)+len(delta))-95)
	storeCheckpointTurn(t, s.checkpoint("other"), other, 0)
	restored, err := s.beginChatCheckpoint(t.Context(), "chat", nil)
	if err != nil || restored == nil || !restored.restored {
		t.Fatalf("missing keyframe fallback: %v", err)
	}
	if files, used, err := c.files(); err != nil || len(files) != 3 || used != c.budget-95 {
		t.Fatalf("changed checkpoint inventory: files=%d bytes=%d err=%v", len(files), used, err)
	}
}

func BenchmarkCheckpointSwitch(b *testing.B) {
	for _, count := range []int{0, 16, 64} {
		b.Run(fmt.Sprintf("other-%d", count), func(b *testing.B) {
			s, chat := newCheckpointStorage(b, nil)
			for i := range count {
				storeCheckpointTurn(b, s.checkpoint(fmt.Sprint(i)), []byte("state"), time.Minute)
			}
			b.Run("new", func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					c, err := s.beginChatCheckpoint(b.Context(), "new", nil)
					if err != nil || c == nil || c.restored {
						b.Fatal(c, err)
					}
				}
			})
			storeCheckpointTurn(b, chat, []byte("saved"), time.Minute)
			b.Run("returning-during-save", func(b *testing.B) {
				pending := checkpointWrite{prefix: s.checkpoint("other").prefix()}
				b.ReportAllocs()
				for b.Loop() {
					if !pending.mayRestore(chat) {
						b.Fatal("missed a restorable slot")
					}
				}
			})
		})
	}
}

func TestCheckpointResumesDeltasAfterFullRetryExceedsBudget(t *testing.T) {
	// The streaming reader supports a keyframe larger than half the pool.
	// Two full turns cannot coexist, but a replacement delta still fits.
	base := bytes.Repeat([]byte("a"), 220)
	header := []byte(fmt.Sprintf("%s%x", deltaMagic, sha256.Sum256(base)))
	delta := append(append(header, copyRecord(210, 0)...), 0)
	var probes, attempts atomic.Int32
	s, c := newCheckpointStorage(t, func(w http.ResponseWriter, req *http.Request, scratch string) {
		var fields struct {
			Probe bool   `json:"checkpoint_probe"`
			Base  string `json:"checkpoint_base"`
		}
		if err := json.NewDecoder(req.Body).Decode(&fields); err != nil {
			t.Error(err)
			return
		}
		if fields.Probe {
			if probes.Add(1) == 1 {
				http.Error(w, "temporarily unavailable", http.StatusServiceUnavailable)
				return
			}
			http.Error(w, "full turn exceeds remaining budget", http.StatusBadRequest)
			return
		}
		if fields.Base == "" {
			t.Error("full save without a successful probe")
			return
		}
		w.Header().Set("X-WildLlama-Checkpoint-Captured", "1")
		if attempts.Add(1) == 1 {
			fmt.Fprint(w, `{"n_written":0}`)
			return
		}
		if err := os.WriteFile(scratch, delta, 0600); err != nil {
			t.Error(err)
		}
		fmt.Fprintf(w, `{"n_written":%d}`, len(delta))
	})
	s.launch.handoff.checkpointAsync = true
	c.budget, c.maxFile = 360, 240
	storeCheckpointTurn(t, c, base, time.Hour)
	for n := 4000; n <= 4003; n++ {
		s.finishChatCheckpoint(t.Context(), c, n, nil)
		s.collectChatCheckpoint(t.Context(), 5*time.Second)
	}
	files, used, err := c.files()
	if err != nil || probes.Load() != 2 || attempts.Load() != 2 || s.checkpointTokens != 4003 ||
		len(files) != 2 || used != int64(len(base)+len(delta)) {
		t.Fatalf("probes=%d deltas=%d tokens=%d files=%d bytes=%d error=%v", probes.Load(), attempts.Load(), s.checkpointTokens, len(files), used, err)
	}
}

func TestCheckpointFailedEraseRetiresSingleSlot(t *testing.T) {
	for _, erase := range []string{"unavailable", "null", `{"error":"busy"}`} {
		t.Run(erase, func(t *testing.T) {
			s, c := newCheckpointStorage(t, func(w http.ResponseWriter, req *http.Request, _ string) {
				switch req.URL.Query().Get("action") {
				case "restore":
					http.Error(w, "restore interrupted", http.StatusInternalServerError)
				case "erase":
					if erase == "unavailable" {
						http.Error(w, "busy", http.StatusServiceUnavailable)
						return
					}
					fmt.Fprint(w, erase)
				default:
					t.Errorf("unexpected request: %v", req.URL)
				}
			})
			s.sem = semaphore.NewWeighted(1)
			s.pending, s.cancelPending = context.WithCancel(t.Context())
			defer s.cancelPending()
			slot := storeCheckpointTurn(t, c, []byte("verified"), time.Minute)
			if restored, err := s.beginChatCheckpoint(t.Context(), "chat", nil); err == nil || restored != nil {
				t.Fatalf("continued after an unconfirmed erase: %+v, %v", restored, err)
			}
			if err := s.acquireSlots(t.Context(), 1); !errors.Is(err, errRunnerClosed) || s.pending.Err() == nil {
				t.Fatalf("unsafe slot was left available: %v", err)
			}
			if err := s.Ping(t.Context()); !errors.Is(err, errRunnerClosed) {
				t.Fatalf("unsafe child still eligible for reuse: %v", err)
			}
			if b, err := os.ReadFile(slot); err != nil || string(b) != "verified" {
				t.Fatalf("transient restore failure lost the verified file: %v", err)
			}
		})
	}
}

func TestCheckpointRotationKeepsLastIntactTurn(t *testing.T) {
	s, c := newCheckpointStorage(t, func(w http.ResponseWriter, req *http.Request, scratch string) {
		if err := os.WriteFile(scratch, []byte("ready"), 0600); err != nil {
			t.Error(err)
		}
		fmt.Fprint(w, `{"n_written":5}`)
	})
	t.Setenv(checkpointDeltaEnv, "0")
	good := storeCheckpointTurn(t, c, []byte("older"), time.Hour)
	bad := storeCheckpointTurn(t, c, []byte("newer"), time.Minute)
	if err := os.WriteFile(bad, []byte("wrong"), 0600); err != nil {
		t.Fatal(err)
	}
	s.finishChatCheckpoint(t.Context(), c, 4000, nil)
	if b, err := os.ReadFile(good); err != nil || string(b) != "older" {
		t.Fatal("discarded the last intact turn for a damaged keyframe", err)
	}
	if _, err := os.Stat(bad); !os.IsNotExist(err) || s.checkpointTokens != 4000 {
		t.Fatal("rotation did not replace the damaged keyframe", err)
	}
}

func TestCheckpointQuotaSkipsUnfinishedDelta(t *testing.T) {
	c := &chatCheckpoint{directory: t.TempDir(), owner: strings.Repeat("a", 64),
		runtime: strings.Repeat("b", 64), maxFile: 180, budget: 390}
	base := bytes.Repeat([]byte("a"), 150)
	storeCheckpointTurn(t, c, base, time.Hour)
	good := storeCheckpointTurn(t, c, bytes.Repeat([]byte("b"), 145), time.Minute)
	header := []byte(fmt.Sprintf("%s%x", deltaMagic, sha256.Sum256(base)))
	// An earlier writer published a correctly named delta without its end record.
	bad := storeCheckpointTurn(t, c, append(header, copyRecord(100, 0)...), time.Second)
	files, used, err := c.files()
	if err != nil || !c.reserveSaveSpace(files, used, 120) {
		t.Fatal("failed to reserve space", err)
	}
	if _, err := os.Stat(good); err != nil {
		t.Fatal("lost the most recent complete turn", err)
	}
	if _, err := os.Stat(bad); !os.IsNotExist(err) {
		t.Fatal("protected an unfinished delta", err)
	}
}

func TestCheckpointQuotaPreservesUnconfirmedTurn(t *testing.T) {
	c := &chatCheckpoint{directory: t.TempDir(), owner: strings.Repeat("a", 64),
		runtime: strings.Repeat("b", 64), maxFile: 180, budget: 300}
	path := storeCheckpointTurn(t, c, bytes.Repeat([]byte("a"), 150), time.Minute)
	files, used, err := c.files()
	if err != nil {
		t.Fatal(err)
	}
	// The directory listing has gone stale before checksum verification.
	if err := os.Truncate(path, 151); err != nil {
		t.Fatal(err)
	}
	if c.reserveSaveSpace(files, used, 170) {
		t.Error("reclaimed a turn after an inconclusive checksum")
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatal("lost the unconfirmed turn", err)
	}
}

func TestCheckpointLegacyRestoreUsesReclaimedSpace(t *testing.T) {
	var restored atomic.Int32
	s, c := newCheckpointStorage(t, func(w http.ResponseWriter, req *http.Request, scratch string) {
		if req.URL.Query().Get("action") != "restore" {
			t.Error("unexpected request", req.URL)
		}
		data, err := os.ReadFile(scratch)
		if err != nil {
			t.Error(err)
		}
		restored.Store(int32(len(data)))
		fmt.Fprintf(w, "{\"n_read\":%d}", len(data))
	})
	s.launch.handoff.directRestore = false
	base := bytes.Repeat([]byte("a"), 200)
	storeCheckpointTurn(t, c, base, time.Hour)
	header := []byte(fmt.Sprintf("%s%x", deltaMagic, sha256.Sum256(base)))
	storeCheckpointTurn(t, c, append(append(header, copyRecord(96, 0)...), 0), time.Minute)
	damaged := storeCheckpointTurn(t, c, bytes.Repeat([]byte("b"), 128), time.Second)
	if err := os.WriteFile(damaged, bytes.Repeat([]byte("c"), 128), 0600); err != nil {
		t.Fatal(err)
	}
	// Initially the pool is full. Removing the corrupt 128-byte slot
	// makes room to expand the 96-byte turn on a non-streaming reader.
	_, used, err := c.files()
	if err != nil {
		t.Fatal(err)
	}
	other := storeCheckpointTurn(t, s.checkpoint("other"), []byte("other"), time.Hour)
	if err := os.Truncate(other, c.budget-used); err != nil {
		t.Fatal(err)
	}
	result, err := s.beginChatCheckpoint(t.Context(), "chat", nil)
	if err != nil || result == nil || !result.restored || restored.Load() != 96 {
		t.Fatalf("failed to restore the newer complete turn after cleanup: bytes=%d err=%v", restored.Load(), err)
	}
}
