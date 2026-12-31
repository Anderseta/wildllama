package llm

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/filesnapshot"
	"github.com/ollama/ollama/internal/streamio"
)

const handoffBudgetEnv = "WILDLLAMA_IMAGE_HANDOFF_MIB"
const handoffFile = "resume.bin"

type imageHandoffConfig struct {
	directory, auth string
	budget          int64
	directRestore   bool
	checkpointProbe bool
	checkpointAsync bool
	loopDigest      func() ([32]byte, error)
}

func newImageHandoff(launch llamaServerLaunchConfig, unstableSplit bool) *imageHandoffConfig {
	if nativeEngineDirectory(launch.modelArch) != "" || unstableSplit || launch.embedding || launch.decision || launch.numParallel != 1 || launch.config.ManifestDigest == "" ||
		gpuNativeEnvironment(launch.opts, "LLAMA_ARG_SLOT_SAVE_PATH") != "" || launch.extraEnvs["LLAMA_ARG_SLOT_SAVE_PATH"] != "" {
		return nil
	}
	mib := int64(1024)
	if v, ok := os.LookupEnv(handoffBudgetEnv); ok {
		n, err := strconv.ParseInt(v, 10, 32)
		if err != nil || n <= 0 {
			return nil
		}
		mib = n
	}
	exe, err := launch.nativeExecutable()
	if err != nil || !NativeRuntimeSupportsEnvironment(exe, launch.gpuLibs, handoffBudgetEnv) {
		return nil
	}
	dir := filepath.Join(envconfig.Models(), ".image-handoff")
	if !filepath.IsAbs(dir) || os.MkdirAll(dir, 0700) != nil {
		return nil
	}
	if checkpointBudget() > 0 {
		// Create the ownership namespace before accepting opt-in requests, so
		// an offline client can fence even a generation queued at deletion.
		if err := os.MkdirAll(filepath.Join(filepath.Dir(dir), ".chat-checkpoints"), 0700); err != nil {
			slog.Debug("chat checkpoint directory unavailable", "error", err)
		}
	}
	cfg := &imageHandoffConfig{directory: dir, auth: rand.Text(), budget: mib << 20,
		checkpointAsync: os.Getenv("WILDLLAMA_CHECKPOINT_ASYNC") != "0" && NativeRuntimeSupportsEnvironment(exe, launch.gpuLibs, "WILDLLAMA_CHECKPOINT_ASYNC"),
		checkpointProbe: NativeRuntimeSupportsEnvironment(exe, launch.gpuLibs, "WILDLLAMA_CHECKPOINT_PROBE"),
		directRestore:   os.Getenv("WILDLLAMA_CHECKPOINT_DIRECT_READ") != "0" && NativeRuntimeSupportsEnvironment(exe, launch.gpuLibs, "WILDLLAMA_CHECKPOINT_DIRECT_READ")}
	// A service that crashed cannot restore its in-memory receipt. Only the
	// lock owner can remove a stale checkpoint, including across processes.
	if lock, err := cfg.lock(); err == nil {
		os.Remove(filepath.Join(dir, handoffFile))
		os.Remove(filepath.Join(dir, handoffFile+".base"))
		lock.Close()
	}
	return cfg
}

func (c *imageHandoffConfig) lock() (*os.File, error) {
	suspendedImagePrefix.Lock()
	discardStaleImageHandoffLocked()
	suspendedImagePrefix.Unlock()
	f, err := os.OpenFile(filepath.Join(c.directory, "handoff.lock"), os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return nil, err
	}
	if err = tryHandoffLock(f); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

type imageReceipt struct {
	key, checksum [32]byte
	identity      nativeRuntimeFeatureIdentity
	file          os.FileInfo
	path          string
	size          int64
	lock          *os.File
	timer         *time.Timer
	// Remember which live chat this slot represents. The durable checkpoint
	// may be several turns older and must not overwrite a newer handoff.
	resident         string
	checkpointTime   time.Time
	checkpointTokens int
}

func (r *imageReceipt) revoked() bool {
	owner, _, ok := strings.Cut(r.resident, ".")
	if !ok {
		return false
	}
	c := chatCheckpoint{owner: owner, directory: filepath.Join(filepath.Dir(filepath.Dir(r.path)), ".chat-checkpoints")}
	return c.revoked()
}

var suspendedImagePrefix struct {
	sync.Mutex
	receipt *imageReceipt
}

// A suspended prefix owns the same file lock as every chat checkpoint.
// Reclaim an unusable receipt even if the next runner uses a different
// model. Keep valid prefixes for their original runner and preserve the
// lease on transient read errors. Caller holds suspendedImagePrefix.
func discardStaleImageHandoffLocked() {
	r := suspendedImagePrefix.receipt
	if r == nil {
		return
	}
	info, err := os.Lstat(r.path)
	missing := errors.Is(err, os.ErrNotExist)
	damaged := err == nil && (!info.Mode().IsRegular() || info.Size() != r.size ||
		(r.file != nil && !filesnapshot.Same(r.file, info)))
	if !missing && !damaged && !r.revoked() {
		return
	}
	suspendedImagePrefix.receipt = nil
	r.discard()
}

func (r *imageReceipt) discard() {
	if r.timer != nil {
		r.timer.Stop()
	}
	// A stale timer or a revoked chat only owns the file it saved.
	if r.file == nil {
		os.Remove(r.path)
	} else if info, err := os.Lstat(r.path); err == nil && os.SameFile(r.file, info) {
		os.Remove(r.path)
	}
	r.lock.Close()
}

// Only immutable model manifests are eligible. Include effective native
// arguments, device IDs and runner overrides; ports and credentials vary by launch.
func (s *llamaServerRunner) imageKey() ([32]byte, nativeRuntimeFeatureIdentity, error) {
	var zero [32]byte
	id, err := nativeRuntimeIdentity(s.cmd.Path, s.launch.gpuLibs)
	if err != nil {
		return zero, id, err
	}
	config := s.launch.config
	args := append([]string(nil), s.cmd.Args...)
	if key, ok := s.launch.splitIdentity[config.DraftModelPath]; ok {
		config.DraftModelPath = key
	}
	for i := 1; i < len(args); i++ {
		if key, ok := s.launch.splitIdentity[args[i]]; ok {
			args[i] = key
		}
		if args[i-1] == "--port" {
			args[i] = ""
		}
	}
	var env []string
	for _, entry := range s.cmd.Env {
		key, _, _ := strings.Cut(entry, "=")
		if key != "WILDLLAMA_IMAGE_HANDOFF_AUTH" && (strings.HasPrefix(key, "LLAMA_ARG_") || strings.HasPrefix(key, "WILDLLAMA_") || strings.HasPrefix(key, "GGML_") || strings.HasSuffix(key, "VISIBLE_DEVICES")) {
			env = append(env, entry)
		}
	}
	sort.Strings(env)
	var devices []string
	for _, gpu := range s.launch.gpus {
		devices = append(devices, gpu.Library+"/"+gpu.ID)
	}
	fields := []any{config, s.launch.opts.Runner, args, env, devices}
	if cfg := s.launch.handoff; cfg != nil && cfg.loopDigest != nil {
		digest, err := cfg.loopDigest()
		if err != nil {
			return zero, id, err
		}
		fields = append(fields, digest)
	}
	data, err := json.Marshal(fields)
	return sha256.Sum256(data), id, err
}

func (s *llamaServerRunner) handoffAction(ctx context.Context, action string) (int64, error) {
	return s.handoffActionBudget(ctx, action, s.launch.handoff.budget)
}

func (s *llamaServerRunner) handoffActionBudget(ctx context.Context, action string, budget int64) (int64, error) {
	return s.handoffActionWithBase(ctx, action, budget, "", 0, nil)
}

func (s *llamaServerRunner) handoffActionWithBase(ctx context.Context, action string, budget int64, base string, encoded int64, save *checkpointWrite) (int64, error) {
	cfg := s.launch.handoff
	fields := map[string]any{"filename": handoffFile, "handoff_auth": cfg.auth, "image_budget": budget}
	if save != nil {
		fields["checkpoint_target"] = min(budget, save.target)
		if action == "save" && save.captured != nil {
			fields["checkpoint_async"] = true
		}
	}
	if action == "probe" {
		if !cfg.checkpointProbe {
			return 0, errors.New("checkpoint sizing unavailable")
		}
		action = "save"
		fields["checkpoint_probe"] = true
	}
	if base != "" {
		fields["checkpoint_base"] = base
		if encoded > 0 {
			if !cfg.checkpointProbe || encoded > budget || action != "save" {
				return 0, errors.New("unsupported incremental checkpoint limit")
			}
			fields["checkpoint_bytes"] = encoded
		}
	}
	body, _ := json.Marshal(fields)
	req, err := s.newNativePost(ctx, "/slots/0?action="+action, bytes.NewReader(body))
	if err != nil {
		return 0, err
	}
	req.drain = fields["checkpoint_async"] == true
	res, err := s.doNative(req)
	if err != nil {
		return 0, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		if res.StatusCode == http.StatusBadRequest && fields["checkpoint_probe"] == true {
			return 0, errCheckpointBudget
		}
		if action == "save" && base != "" && res.StatusCode == http.StatusInternalServerError {
			return 0, errCheckpointDeltaSave
		}
		return 0, fmt.Errorf("slot %s returned %d", action, res.StatusCode)
	}
	if save != nil && save.captured != nil && fields["checkpoint_async"] == true &&
		res.Header.Get("X-WildLlama-Checkpoint-Captured") == "1" {
		// This is the last possible operation on the live slot. Never retry a
		// capture after this point, even if the independent write fails.
		close(save.captured)
	}
	var out *struct {
		Error   *nativeReplyError `json:"error"`
		Written int64             `json:"n_written"`
		Read    int64             `json:"n_read"`
	}
	if err = decodeNativeAcknowledgement(res.Body, &out, "slot "+action); err != nil {
		return 0, err
	}
	// Older runners acknowledge erase with {}, but null is never an
	// acknowledgement. A failed clear must prevent reuse of the child.
	if out == nil {
		return 0, fmt.Errorf("slot %s missing acknowledgement", action)
	}
	if action == "save" {
		return out.Written, nil
	}
	// An empty/error JSON object on a successful HTTP response is not
	// evidence that the verified checkpoint itself is corrupt.
	if action == "restore" && out.Read <= 0 {
		return 0, errors.New("slot restore missing a positive read count")
	}
	return out.Read, nil
}

// Return the identity from the handle we actually hashed. Reopening the
// path after a multi-GiB read might identify an unrelated replacement.
func handoffChecksum(ctx context.Context, path string, size int64) ([32]byte, os.FileInfo, error) {
	var sum [32]byte
	f, err := os.Open(path)
	if err != nil {
		return sum, nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return sum, nil, err
	}
	if !info.Mode().IsRegular() || size <= 0 || info.Size() != size {
		return sum, info, errors.New("incomplete image handoff")
	}
	h := sha256.New()
	n, err := io.Copy(h, streamio.ContextReader{Ctx: ctx, R: io.LimitReader(f, size+1)})
	if err == nil && n != size {
		err = io.ErrUnexpectedEOF
	}
	if err == nil {
		current, statErr := os.Lstat(path)
		if statErr != nil {
			err = statErr
		} else if !filesnapshot.Same(info, current) {
			err = errors.New("checkpoint changed during verification")
		}
	}
	copy(sum[:], h.Sum(nil))
	return sum, info, err
}

// Called only by the exclusive image transition after the text runner is idle.
func (s *llamaServerRunner) SaveImageHandoff(ctx context.Context) {
	cfg := s.launch.handoff
	if cfg == nil || s.cmd == nil || ctx.Err() != nil {
		return
	}
	// A cancelled HTTP lease may end before the native request finishes.
	// Only take a snapshot of an idle slot, including its checkpoint metadata.
	detached := false
	if s.sem != nil {
		if !s.sem.TryAcquire(1) {
			return
		}
		defer func() {
			if !detached {
				s.sem.Release(1)
			}
		}()
	}
	if s.handoffBlocked {
		return
	}
	s.collectChatCheckpoint(ctx, 2*time.Second)
	if ctx.Err() != nil {
		return
	}
	key, id, err := s.imageKey()
	if err != nil {
		return
	}
	lock, err := cfg.lock()
	if err != nil {
		return
	}
	receipt := &imageReceipt{key: key, identity: id, path: filepath.Join(cfg.directory, handoffFile), lock: lock,
		resident: s.checkpointResident, checkpointTime: s.checkpointTime, checkpointTokens: s.checkpointTokens}
	if receipt.revoked() {
		lock.Close()
		return
	}
	// An interrupted restore can leave this path hard-linked to a durable
	// chat slot. Give the native writer its own inode under the shared lock.
	if err := os.Remove(receipt.path); err != nil && !errors.Is(err, os.ErrNotExist) {
		lock.Close()
		return
	}
	if err := os.Remove(receipt.path + ".base"); err != nil && !errors.Is(err, os.ErrNotExist) {
		lock.Close()
		return
	}
	f, err := os.OpenFile(receipt.path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		lock.Close()
		return
	}
	f.Close()
	// Let the writer finish even if the image job is canceled. Releasing the
	// file lock when HTTP is canceled could let a later job overwrite it.
	type saveResult struct {
		size     int64
		err      error
		timedOut bool
	}
	done := s.done
	result := make(chan saveResult, 1)
	go func() {
		op, cancel := context.WithTimeout(context.WithoutCancel(ctx), 90*time.Second)
		defer cancel()
		n, err := s.handoffAction(op, "save")
		result <- saveResult{n, err, op.Err() != nil}
	}()
	cleanup := func(out saveResult) {
		if out.timedOut && done != nil {
			// The native call may still have the file open.
			go func() { <-done; receipt.discard() }()
			return
		}
		receipt.discard()
	}
	var out saveResult
	select {
	case <-ctx.Done():
		// Cancellation can leave the text runner resident. Keep its slot
		// reserved until the in-flight save returns, just like the file lock.
		detached = true
		go func() {
			out := <-result
			if s.sem != nil {
				s.sem.Release(1)
			}
			cleanup(out)
		}()
		return
	case out = <-result:
	}
	n := out.size
	if out.err != nil || n <= 0 || n > cfg.budget || ctx.Err() != nil || receipt.revoked() {
		cleanup(out)
		return
	}
	sum, info, err := handoffChecksum(ctx, receipt.path, n)
	receipt.file = info
	if err != nil {
		receipt.discard()
		return
	}
	receipt.checksum, receipt.size = sum, n
	suspendedImagePrefix.Lock()
	if suspendedImagePrefix.receipt != nil || ctx.Err() != nil || receipt.revoked() {
		suspendedImagePrefix.Unlock()
		receipt.discard()
		return
	}
	suspendedImagePrefix.receipt = receipt
	receipt.timer = time.AfterFunc(30*time.Minute, func() {
		suspendedImagePrefix.Lock()
		defer suspendedImagePrefix.Unlock()
		if suspendedImagePrefix.receipt == receipt {
			suspendedImagePrefix.receipt = nil
			receipt.discard()
		}
	})
	suspendedImagePrefix.Unlock()
	slog.Info("saved text prefix for image handoff", "bytes", n)
}

func (s *llamaServerRunner) restoreImageHandoff(ctx context.Context) error {
	if s.launch.handoff == nil || s.cmd == nil {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	suspendedImagePrefix.Lock()
	discardStaleImageHandoffLocked()
	receipt := suspendedImagePrefix.receipt
	if receipt == nil {
		suspendedImagePrefix.Unlock()
		return nil
	}
	key, id, err := s.imageKey()
	if err != nil || key != receipt.key || !sameNativeRuntimeIdentity(id, receipt.identity) {
		suspendedImagePrefix.Unlock()
		return nil
	}
	suspendedImagePrefix.receipt = nil
	receipt.timer.Stop()
	suspendedImagePrefix.Unlock()
	// Load stops this process on an interrupted restore or failed erase.
	// An HTTP disconnect alone cannot release the native reader's lease.
	var waitForExit <-chan struct{}
	defer func() {
		if waitForExit != nil {
			go func() { <-waitForExit; receipt.discard() }()
			return
		}
		receipt.discard()
	}()
	if receipt.revoked() || receipt.size > s.launch.handoff.budget {
		return nil
	}
	if receipt.resident != "" {
		runtime, err := s.checkpointRuntimeKey()
		if err != nil || !strings.HasSuffix(receipt.resident, "."+runtime+".") {
			return nil
		}
		s.checkpointRuntime = runtime
	}
	sum, info, err := handoffChecksum(ctx, receipt.path, receipt.size)
	if err != nil || sum != receipt.checksum || !filesnapshot.Same(receipt.file, info) || receipt.revoked() {
		return ctx.Err()
	}
	n, err := s.handoffAction(ctx, "restore")
	if ctx.Err() != nil {
		waitForExit = s.done
		return ctx.Err()
	}
	if err != nil || n != receipt.size || receipt.revoked() {
		// Discard partially restored native state before publishing this runner.
		_, clearErr := s.handoffAction(ctx, "erase")
		if clearErr != nil {
			waitForExit = s.done
		}
		return clearErr
	}
	s.checkpointResident = receipt.resident
	s.handoffBlocked = false
	s.checkpointTime = receipt.checkpointTime
	s.checkpointTokens = receipt.checkpointTokens
	slog.Info("restored text prefix after image handoff", "bytes", n)
	return nil
}
