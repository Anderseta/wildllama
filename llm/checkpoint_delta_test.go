package llm

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func copyRecord(n uint32, offset uint64) []byte {
	data := []byte{2}
	data = binary.LittleEndian.AppendUint32(data, n)
	return binary.LittleEndian.AppendUint64(data, offset)
}

func TestCheckpointDeltaRecords(t *testing.T) {
	base := []byte("0123456789abcdef")
	records := append(copyRecord(8, 4), 1, 2, 0, 0, 0, 'x', 'y', 0)
	var out bytes.Buffer
	n, err := expandCheckpoint(t.Context(), bytes.NewReader(records), bytes.NewReader(base), 16, &out, 10)
	if err != nil || n != 10 || out.String() != "456789abxy" {
		t.Fatal(out.String(), n, err)
	}
	for _, bad := range [][]byte{records[:len(records)-1], append(bytes.Clone(records), 0), copyRecord(2, 15),
		copyRecord(1, ^uint64(0)), {1, 2, 0, 0, 0, 5}, {1, 0, 0, 0, 0}, {9}, {0}} {
		if _, err := expandCheckpoint(t.Context(), bytes.NewReader(bad), bytes.NewReader(base), 16, io.Discard, 10); err == nil {
			t.Fatalf("accepted corrupt delta %x", bad)
		}
	}
	if _, err := expandCheckpoint(t.Context(), bytes.NewReader(records), bytes.NewReader(base), 16, io.Discard, 9); err == nil {
		t.Fatal("expanded beyond budget")
	}
}

func TestCheckpointDeltaReadsAcrossSmallBuffers(t *testing.T) {
	base := bytes.NewReader([]byte("0123456789"))
	records := append(copyRecord(5, 1), 1, 3, 0, 0, 0, 'a', 'b', 'c')
	records = append(append(records, copyRecord(2, 8)...), 0)
	r := readCheckpointRecords(bytes.NewReader(records), base, base.Size(), 10)
	var got bytes.Buffer
	var pair [2]byte
	for {
		n, err := r.Read(pair[:])
		got.Write(pair[:n])
		if err == io.EOF {
			break
		}
		if err != nil || n == 0 {
			t.Fatal(n, err)
		}
	}
	if got.String() != "12345abc89" {
		t.Fatalf("reconstructed %q", got.String())
	}
}

type cancelCheckpointWrite struct{ cancel context.CancelFunc }

func (w cancelCheckpointWrite) Write(p []byte) (int, error) {
	w.cancel()
	return len(p), nil
}

func TestCancelledCheckpointRestoreStopsReading(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	base := bytes.Repeat([]byte("x"), 1024)
	records := append(append(copyRecord(1024, 0), copyRecord(1024, 0)...), 0)
	n, err := expandCheckpoint(ctx, bytes.NewReader(records), bytes.NewReader(base), 1024, cancelCheckpointWrite{cancel}, 2048)
	if !errors.Is(err, context.Canceled) || n != 1024 {
		t.Fatalf("continued past cancellation: n=%d err=%v", n, err)
	}
	path := filepath.Join(t.TempDir(), "full.slot")
	if err := os.WriteFile(path, base, 0600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := handoffChecksum(ctx, path, 1024); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled checksum returned %v", err)
	}
}

func BenchmarkCheckpointDeltaRead(b *testing.B) {
	base := make([]byte, 2<<20)
	for _, step := range []int{512, 65536} {
		var data []byte
		for off := 0; off < len(base); off += step {
			data = append(data, copyRecord(uint32(step), uint64(off))...)
		}
		data = append(data, 0)
		b.Run(fmt.Sprint(step), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				n, err := expandCheckpoint(b.Context(), bytes.NewReader(data), bytes.NewReader(base), int64(len(base)), io.Discard, int64(len(base)))
				if err != nil || n != int64(len(base)) {
					b.Fatal(n, err)
				}
			}
		})
	}
}

func TestCheckpointDeltaIsolation(t *testing.T) {
	dir := t.TempDir()
	c := chatCheckpoint{directory: dir, owner: strings.Repeat("a", 64), runtime: strings.Repeat("b", 64), maxFile: 1024}
	base := []byte(strings.Repeat("shared state ", 20))
	digest := fmt.Sprintf("%x", sha256.Sum256(base))
	name := c.prefix() + digest + ".slot"
	if err := os.WriteFile(filepath.Join(dir, name), base, 0600); err != nil {
		t.Fatal(err)
	}
	data := append([]byte(deltaMagic+digest), copyRecord(40, 6)...)
	data = append(data, 0)
	src := filepath.Join(dir, c.prefix()+fmt.Sprintf("%x.slot", sha256.Sum256(data)))
	if err := os.WriteFile(src, data, 0600); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dir, "restore")
	_, verified, err := handoffChecksum(t.Context(), src, int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	n, err := c.materialize(t.Context(), src, dst, digest, verified, 1024)
	got, _ := os.ReadFile(dst)
	if err != nil || n != 40 || !bytes.Equal(got, base[6:46]) {
		t.Fatal(n, err, string(got))
	}
	other := c
	other.owner = strings.Repeat("c", 64)
	if _, err := other.materialize(t.Context(), src, dst+"2", digest, verified, 1024); err == nil {
		t.Fatal("cross-session base")
	}
	if err := os.Rename(src, src+".old"); err != nil {
		t.Fatal(err)
	}
	replacement := append([]byte(deltaMagic+digest), copyRecord(40, 12)...)
	if err := os.WriteFile(src, append(replacement, 0), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(src, verified.ModTime(), verified.ModTime()); err != nil {
		t.Fatal(err)
	}
	if err := c.linkRestore(t.Context(), src, dst+"-direct", digest, verified); err == nil {
		t.Fatal("linked another writer's delta after verification")
	}
	if _, err := c.materialize(t.Context(), src, dst+"-legacy", digest, verified, 1024); err == nil {
		t.Fatal("decoded another writer's delta after verification")
	}
	for _, suffix := range []string{"-direct", "-direct.base", "-legacy"} {
		if _, err := os.Lstat(dst + suffix); !errors.Is(err, os.ErrNotExist) {
			t.Fatal("failed restore left a pinned slot", suffix, err)
		}
	}
	if err := os.Rename(src+".old", src); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(dir, name), bytes.Repeat([]byte("z"), len(base)), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := c.materialize(t.Context(), src, dst+"3", digest, verified, 1024); err == nil {
		t.Fatal("accepted modified keyframe")
	}
}

func TestChatCheckpointIncrementalPublishing(t *testing.T) {
	t.Setenv(checkpointDeltaEnv, "1")
	root := t.TempDir()
	cfg := &imageHandoffConfig{directory: filepath.Join(root, ".image-handoff"), auth: "private", budget: 4096}
	if err := os.Mkdir(cfg.directory, 0700); err != nil {
		t.Fatal(err)
	}
	base := bytes.Repeat([]byte("abcdef01"), 100)
	digest := fmt.Sprintf("%x", sha256.Sum256(base))
	next := append(bytes.Clone(base), 42)
	scratch := filepath.Join(cfg.directory, handoffFile)
	restored := false
	saves := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			w.WriteHeader(400)
			return
		}
		if r.URL.Query().Get("action") == "restore" {
			b, _ := os.ReadFile(scratch)
			if body["checkpoint_base"] != nil {
				pinned, err := os.ReadFile(scratch + ".base")
				restored = err == nil && bytes.Equal(pinned, base) && body["checkpoint_base"] == digest &&
					bytes.HasPrefix(b, []byte(deltaMagic+digest))
			} else {
				restored = bytes.Equal(next, b)
			}
			fmt.Fprintf(w, "{\"n_read\":%d}", len(next))
			return
		}
		data := base
		if saves > 0 {
			if body["checkpoint_bytes"] != float64(128) || body["image_budget"] != float64(4096) {
				t.Errorf("incorrect physical or logical limits: %v", body)
			}
			input, _ := os.ReadFile(scratch + ".base")
			if !bytes.Equal(input, base) || body["checkpoint_base"] != digest {
				t.Error("wrong base")
			}
			data = append([]byte(deltaMagic+digest), copyRecord(uint32(len(base)), 0)...)
			data = append(data, 1, 1, 0, 0, 0, 42, 0)
		}
		saves++
		if err := os.WriteFile(scratch, data, 0600); err != nil {
			t.Error(err)
		}
		fmt.Fprintf(w, "{\"n_written\":%d}", len(data))
	}))
	defer srv.Close()
	port := srv.Listener.Addr().(*net.TCPAddr).Port
	exe, _ := os.Executable()
	runner := func() *llamaServerRunner {
		return &llamaServerRunner{cmd: exec.Command(exe), port: port,
			launch: llamaServerLaunchConfig{handoff: cfg, config: LlamaServerConfig{ManifestDigest: "local"}}}
	}
	r := runner()
	ctx := context.Background()
	c, err := r.beginChatCheckpoint(ctx, "incremental", nil)
	if err != nil || c == nil {
		t.Fatal(err)
	}
	r.finishChatCheckpoint(ctx, c, 2000, nil)
	// The result is 801 bytes, but there are only 128 free bytes. A
	// streaming reader can recover the result without another full file.
	cfg.checkpointProbe = true
	c.incremental = true
	c.budget = int64(len(base) + 128)
	r.finishChatCheckpoint(ctx, c, 5000, nil)
	files, _, err := c.files()
	if err != nil || len(files) != 2 || saves != 2 {
		t.Fatal(files, saves, err)
	}
	// A profile may opt out again between saving and restarting.
	t.Setenv(checkpointDeltaEnv, "0")
	if _, err = runner().beginChatCheckpoint(ctx, "incremental", nil); err != nil || !restored {
		t.Fatal(err, restored)
	}
	cfg.directRestore = true
	restored = false
	if _, err = runner().beginChatCheckpoint(ctx, "incremental", nil); err != nil || !restored {
		t.Fatal("native restore did not receive both immutable inputs", err)
	}
	if _, err = os.Stat(scratch + ".base"); !os.IsNotExist(err) {
		t.Fatal("baseline link leaked", err)
	}
}

func TestCheckpointQuotaRecoversAfterReduction(t *testing.T) {
	c := chatCheckpoint{directory: t.TempDir(), owner: strings.Repeat("a", 64), runtime: strings.Repeat("b", 64), maxFile: 100, budget: 300}
	write := func(size int) string {
		data := bytes.Repeat([]byte("x"), size)
		name := fmt.Sprintf("%s%x.slot", c.prefix(), sha256.Sum256(data))
		if err := os.WriteFile(filepath.Join(c.directory, name), data, 0600); err != nil {
			t.Fatal(err)
		}
		return name
	}
	old := write(280)
	good := write(80)
	list, used, err := c.files()
	if err != nil || !c.reserveSaveSpace(list, used, c.maxFile) {
		t.Fatal("reservation failed", err)
	}
	if _, err := os.Stat(filepath.Join(c.directory, old)); !os.IsNotExist(err) {
		t.Fatal("oversized slot retained")
	}
	if _, err := os.Stat(filepath.Join(c.directory, good)); err != nil {
		t.Fatal("lost usable slot", err)
	}
}

func TestCheckpointQuotaDoesNotKeepUnusableDeltaOverFullSlot(t *testing.T) {
	c := chatCheckpoint{directory: t.TempDir(), owner: strings.Repeat("a", 64), runtime: strings.Repeat("b", 64), maxFile: 100, budget: 300}
	save := func(data []byte) checkpointFile {
		t.Helper()
		f := checkpointFile{name: fmt.Sprintf("%s%x.slot", c.prefix(), sha256.Sum256(data)), size: int64(len(data))}
		if err := os.WriteFile(filepath.Join(c.directory, f.name), data, 0600); err != nil {
			t.Fatal(err)
		}
		return f
	}
	oversizedBase := save(bytes.Repeat([]byte("a"), 120))
	delta := save(append(append([]byte(deltaMagic+oversizedBase.name[130:194]), copyRecord(30, 0)...), 0))
	full := save(bytes.Repeat([]byte("b"), 50))
	files := []checkpointFile{delta, full, oversizedBase}
	if !c.reserveSaveSpace(files, delta.size+full.size+oversizedBase.size, c.maxFile) {
		t.Fatal("could not reserve enough space")
	}
	if _, err := os.Stat(filepath.Join(c.directory, full.name)); err != nil {
		t.Fatal("evicted the last usable full checkpoint:", err)
	}
	for _, removed := range []checkpointFile{delta, oversizedBase} {
		if _, err := os.Stat(filepath.Join(c.directory, removed.name)); !os.IsNotExist(err) {
			t.Fatalf("unusable file %s still consumes quota: %v", removed.name, err)
		}
	}
}

func TestCheckpointRotationUnderTightQuota(t *testing.T) {
	t.Setenv(checkpointDeltaEnv, "0")
	for _, status := range []int{http.StatusOK, http.StatusBadRequest, http.StatusInternalServerError} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			root := t.TempDir()
			c := &chatCheckpoint{directory: filepath.Join(root, "checkpoints"), owner: strings.Repeat("a", 64), runtime: strings.Repeat("b", 64), maxFile: 150, budget: 300}
			cfg := &imageHandoffConfig{directory: filepath.Join(root, "handoff"), auth: "test", budget: 150, checkpointProbe: true}
			for _, dir := range []string{cfg.directory, c.directory} {
				if err := os.Mkdir(dir, 0700); err != nil {
					t.Fatal(err)
				}
			}
			store := func(data []byte, age time.Duration) string {
				name := fmt.Sprintf("%s%x.slot", c.prefix(), sha256.Sum256(data))
				path := filepath.Join(c.directory, name)
				if err := os.WriteFile(path, data, 0600); err != nil {
					t.Fatal(err)
				}
				then := time.Now().Add(-age)
				if err := os.Chtimes(path, then, then); err != nil {
					t.Fatal(err)
				}
				return name
			}
			base := store(bytes.Repeat([]byte("x"), 130), time.Minute)
			delta := store(append(append([]byte(deltaMagic+base[130:194]), copyRecord(40, 0)...), 0), 0)
			// 84 remaining bytes cannot fit a new 140-byte mandatory state.
			// Protect the independent 130-byte base and never lose a turn
			// for an unsuccessful preflight or a transient native error.
			probes, saves := 0, 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var fields map[string]any
				if err := json.NewDecoder(r.Body).Decode(&fields); err != nil {
					t.Error(err)
					return
				}
				if fields["checkpoint_probe"] == true {
					probes++
					if status == 500 {
						w.WriteHeader(500)
						return
					}
					if status != 200 || fields["image_budget"].(float64) < 140 {
						w.WriteHeader(400)
						return
					}
				} else {
					saves++
					if _, err := os.Stat(filepath.Join(c.directory, base)); err != nil {
						t.Error(err)
					}
					if err := os.WriteFile(filepath.Join(cfg.directory, handoffFile), bytes.Repeat([]byte("y"), 140), 0600); err != nil {
						t.Error(err)
					}
				}
				fmt.Fprint(w, "{\"n_written\":140}")
			}))
			defer srv.Close()
			r := &llamaServerRunner{port: srv.Listener.Addr().(*net.TCPAddr).Port, launch: llamaServerLaunchConfig{handoff: cfg}}
			r.finishChatCheckpoint(t.Context(), c, 5000, nil)
			files, used, err := c.files()
			if err != nil || len(files) != 2 || used > c.budget || (saves == 1) != (status == 200) || (probes == 1) != (status == 500) {
				t.Fatal(files, used, err, saves, probes)
			}
			if _, err := os.Stat(filepath.Join(c.directory, base)); err != nil {
				t.Fatal("base deleted")
			}
			if _, err := os.Stat(filepath.Join(c.directory, delta)); os.IsNotExist(err) != (status == 200) {
				t.Fatal("incorrect eviction", err)
			}
		})
	}
}

func TestCheckpointQuotaPrefersIntactBase(t *testing.T) {
	c := &chatCheckpoint{directory: t.TempDir(), owner: strings.Repeat("a", 64), runtime: strings.Repeat("b", 64), maxFile: 140, budget: 300}
	write := func(b []byte, corrupt bool) checkpointFile {
		f := checkpointFile{name: fmt.Sprintf("%s%x.slot", c.prefix(), sha256.Sum256(b)), size: int64(len(b))}
		if corrupt {
			b[len(b)-1] ^= 1
		}
		if err := os.WriteFile(filepath.Join(c.directory, f.name), b, 0600); err != nil {
			t.Fatal(err)
		}
		return f
	}
	invalid := write(bytes.Repeat([]byte("z"), 120), true)
	valid := write(bytes.Repeat([]byte("x"), 100), false)
	if !c.reserveSaveSpace([]checkpointFile{invalid, valid}, 220, 130) {
		t.Fatal("failed to recover space")
	}
	if _, err := os.Stat(filepath.Join(c.directory, valid.name)); err != nil {
		t.Fatal("lost intact turn")
	}
}
