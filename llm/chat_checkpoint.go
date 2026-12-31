package llm

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/internal/filesnapshot"
	"github.com/ollama/ollama/version"
)

const checkpointBudgetEnv = "WILDLLAMA_CHAT_CHECKPOINT_MIB"

type chatCheckpoint struct {
	directory, owner, runtime string
	budget, maxFile           int64
	incremental               bool
	restored                  bool
}

func ValidCheckpointSession(id string) bool {
	if len(id) == 0 || len(id) > 128 {
		return false
	}
	for _, b := range []byte(id) {
		if !(b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z' || b >= '0' && b <= '9' || b == '_' || b == '-' || b == '.') {
			return false
		}
	}
	return true
}

func checkpointBudget() int64 {
	if raw, ok := os.LookupEnv(checkpointBudgetEnv); ok {
		n, err := strconv.ParseInt(raw, 10, 32)
		if err != nil || n <= 0 {
			return 0
		}
		return n << 20
	}
	return 2048 << 20
}

func (s *llamaServerRunner) checkpoint(id string) *chatCheckpoint {
	cfg := s.launch.handoff
	if cfg == nil || s.cmd == nil || !ValidCheckpointSession(id) {
		return nil
	}
	// The image handoff has its own budget. Keep its session identity and
	// revocation checks even when durable chat storage is disabled.
	limit := checkpointBudget()
	if s.checkpointRuntime == "" {
		runtime, err := s.checkpointRuntimeKey()
		if err != nil {
			return nil
		}
		s.checkpointRuntime = runtime
	}
	capBytes := min(cfg.budget, limit/3)
	// Older readers need a third slot to materialize a delta. The streaming
	// reader does not. Preserve an explicit handoff ceiling, including opt-out.
	if cfg.directRestore && cfg.checkpointProbe {
		capBytes = min(cfg.budget, limit/2)
		if _, explicit := os.LookupEnv(handoffBudgetEnv); !explicit && cfg.budget == 1024<<20 {
			capBytes = limit * 2 / 3
		}
	}
	return &chatCheckpoint{directory: filepath.Join(filepath.Dir(cfg.directory), ".chat-checkpoints"),
		owner: fmt.Sprintf("%x", sha256.Sum256([]byte(id))), runtime: s.checkpointRuntime,
		budget: limit, maxFile: capBytes, incremental: cfg.directRestore && cfg.checkpointProbe}
}

// A runner's loaded weights, libraries and launch configuration are immutable.
// Fingerprint them once per runner so ordinary turns never scan installation directories.
func (s *llamaServerRunner) checkpointRuntimeKey() (string, error) {
	key, identity, err := s.imageKey()
	if err != nil {
		return "", err
	}
	hash := sha256.New()
	hash.Write(key[:])
	fmt.Fprintf(hash, "\x00%s\x00%s:%d:%d", version.Version, s.cmd.Path, identity.executable.Size(), identity.executable.ModTime().UnixNano())
	seen := map[string]bool{}
	dirs := append([]string{filepath.Dir(s.cmd.Path)}, s.launch.gpuLibs...)
	for _, lib := range identity.implementation {
		if lib.info != nil {
			dirs = append(dirs, filepath.Dir(lib.path))
		}
	}
	for _, dir := range dirs {
		if dir == "" || seen[dir] {
			continue
		}
		seen[dir] = true
		entries, err := os.ReadDir(dir)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return "", err
		}
		for _, entry := range entries {
			name := strings.ToLower(entry.Name())
			base := strings.TrimPrefix(name, "lib")
			if !(strings.HasPrefix(base, "llama") || strings.HasPrefix(base, "ggml") || strings.HasPrefix(base, "mtmd")) ||
				!(strings.HasSuffix(name, ".dll") || strings.HasSuffix(name, ".dylib") || strings.HasSuffix(name, ".so") || strings.Contains(name, ".so.")) {
				continue
			}
			path := filepath.Join(dir, entry.Name())
			info, err := os.Stat(path)
			if err != nil {
				return "", err
			}
			if info.Mode().IsRegular() {
				fmt.Fprintf(hash, "\x00%s:%d:%d", path, info.Size(), info.ModTime().UnixNano())
			}
		}
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

func (c *chatCheckpoint) prefix() string { return c.owner + "." + c.runtime + "." }
func (c *chatCheckpoint) revoked() bool {
	_, err := os.Lstat(filepath.Join(c.directory, c.owner+".deleted"))
	return !errors.Is(err, os.ErrNotExist)
}

type checkpointFile struct {
	name     string
	size     int64
	modified time.Time
	identity os.FileInfo
}

// A quota probe or a multi-GiB checksum can outlive the directory listing.
// Never reclaim a replacement using the name and byte count of an old file.
func (c *chatCheckpoint) removeCheckpoint(f checkpointFile) error {
	path := filepath.Join(c.directory, f.name)
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() != f.size || (!f.modified.IsZero() && !info.ModTime().Equal(f.modified)) ||
		(f.identity != nil && !os.SameFile(f.identity, info)) {
		return errors.New("checkpoint changed after enumeration")
	}
	return os.Remove(path)
}

func checkpointName(name string) bool {
	if len(name) != 64*3+3+4 || !strings.HasSuffix(name, ".slot") || name[64] != '.' || name[129] != '.' {
		return false
	}
	var digest [sha256.Size]byte
	for _, part := range []string{name[:64], name[65:129], name[130:194]} {
		if _, err := hex.Decode(digest[:], []byte(part)); err != nil {
			return false
		}
	}
	return true
}

func (c *chatCheckpoint) files() ([]checkpointFile, int64, error) {
	// A save may evict any family, so it needs every file's identity.
	return c.listFiles("")
}

// Restoring only touches the selected session and runtime. Capturing a file
// identity opens a handle on Windows, so skip unrelated slots after counting
// their bytes against the quota for legacy readers that expand deltas.
func (c *chatCheckpoint) listFiles(prefix string) ([]checkpointFile, int64, error) {
	info, err := os.Lstat(c.directory)
	if err != nil {
		return nil, 0, err
	}
	if !info.IsDir() {
		return nil, 0, fmt.Errorf("invalid checkpoint directory")
	}
	list, err := os.ReadDir(c.directory)
	if err != nil {
		return nil, 0, err
	}
	var files []checkpointFile
	var total int64
	for _, entry := range list {
		if !checkpointName(entry.Name()) || !entry.Type().IsRegular() {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			return nil, 0, err
		}
		if info.Size() < 0 || info.Size() > math.MaxInt64-total {
			return nil, 0, fmt.Errorf("invalid checkpoint directory size")
		}
		total += info.Size()
		if !strings.HasPrefix(entry.Name(), prefix) {
			continue
		}
		identity, err := filesnapshot.Capture(filepath.Join(c.directory, entry.Name()), info)
		if err != nil {
			return nil, 0, err
		}
		files = append(files, checkpointFile{name: entry.Name(), size: info.Size(), modified: info.ModTime(), identity: identity})
	}
	sort.Slice(files, func(i, j int) bool { return files[i].modified.After(files[j].modified) })
	return files, total, nil
}

// The runner semaphore protects the single native slot. The interprocess handoff
// lock protects its fixed scratch filename across daemon and image transitions.
// A timeout may leave the native writer running until the process exits.
func (s *llamaServerRunner) checkpointIO(ctx context.Context, action string, maxFile int64, lock *os.File, scratch, base string, encoded int64) (int64, error) {
	return s.checkpointAction(ctx, action, maxFile, lock, scratch, base, encoded, nil)
}

func (s *llamaServerRunner) checkpointAction(ctx context.Context, action string, maxFile int64, lock *os.File, scratch, base string, encoded int64, save *checkpointWrite) (int64, error) {
	// Tie timeout cleanup to the process that accepted this operation.
	// A restart can replace s.done while the old writer is unwinding.
	done := s.done
	child, cancel := context.WithTimeout(context.WithoutCancel(ctx), 90*time.Second)
	defer cancel()
	n, err := s.handoffActionWithBase(child, action, maxFile, base, encoded, save)
	if err != nil && child.Err() != nil && done != nil {
		go func() {
			<-done
			os.Remove(scratch)
			os.Remove(scratch + ".base")
			lock.Close()
		}()
		return 0, errCheckpointWriterActive
	}
	return n, err
}

var errCheckpointWriterActive = errors.New("checkpoint operation is still finishing")
var errCheckpointBudget = errors.New("checkpoint does not fit its save budget")
var errCheckpointDeltaSave = errors.New("native incremental save did not complete")

func (s *llamaServerRunner) beginChatCheckpoint(ctx context.Context, id string, prompt func() ([]int, error)) (*chatCheckpoint, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if s.launch.handoff == nil {
		return nil, nil
	}
	s.collectChatCheckpoint(ctx, 0)
	c := s.checkpoint(id)
	previous := s.checkpointResident
	s.checkpointResident = ""
	if c == nil || c.revoked() {
		return nil, nil
	}
	// A missing cache root is normal on the first conversation.
	if previous == c.prefix() {
		s.checkpointResident = previous
		return c, nil
	}
	s.checkpointTime = time.Time{}
	s.checkpointTokens = 0
	if c.maxFile <= 0 {
		return c, nil
	}
	cfg := s.launch.handoff
	lock, err := cfg.lock()
	if err != nil {
		// Switching back during a detached save can miss a whole prefix
		// just because the writer still owns the scratch file. Only wait
		// for this process and a family that has something to restore.
		save := s.checkpointWriting.Load()
		if save == nil || !save.mayRestore(c) {
			return c, nil
		}
		s.collectChatCheckpoint(ctx, 2*time.Second)
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if c.revoked() {
			return nil, nil
		}
		lock, err = cfg.lock()
		if err != nil {
			return c, nil
		}
	}
	scratch := filepath.Join(cfg.directory, handoffFile)
	release := true
	defer func() {
		if release {
			os.Remove(scratch)
			os.Remove(scratch + ".base")
			lock.Close()
		}
	}()
	files, used, err := c.listFiles(c.prefix())
	if err != nil {
		return c, nil
	}
	files = c.restoreCandidates(files, prompt)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	for _, f := range files {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		source := filepath.Join(c.directory, f.name)
		digest, err := checkpointBase(source)
		if err != nil {
			continue
		}
		sum, logical, err := c.checksum(ctx, source, f.size, digest)
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			// An interrupted read does not prove that the published slot is corrupt.
			continue
		}
		if hex.EncodeToString(sum[:]) != strings.TrimSuffix(strings.TrimPrefix(f.name, c.prefix()), ".slot") {
			if c.removeCheckpoint(f) == nil {
				used -= f.size
			}
			continue
		}
		if c.revoked() {
			return nil, nil
		}
		os.Remove(scratch)
		os.Remove(scratch + ".base")
		direct := cfg.directRestore && digest != ""
		if direct {
			err = c.linkRestore(ctx, source, scratch, digest, f.identity)
		} else {
			// A legacy reader needs a second copy of the decoded delta.
			// Its exact length is already known from checksum validation.
			if digest != "" && logical > c.budget-used {
				continue
			}
			logical, err = c.materialize(ctx, source, scratch, digest, f.identity, c.budget-used)
			digest = ""
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if err != nil {
			continue
		}
		if c.revoked() {
			return nil, nil
		}
		n, err := s.checkpointIO(ctx, "restore", c.maxFile, lock, scratch, digest, 0)
		if errors.Is(err, errCheckpointWriterActive) {
			// A timed-out restore still owns the only native slot. Its
			// scratch file and lock are released when the child exits.
			release = false
			return nil, errors.Join(err, s.Close())
		}
		// Native I/O outlives a cancelled HTTP request. Even a complete
		// restore must relinquish the slot if its owner has gone away.
		invalidSize := n <= 0 || n > c.maxFile || n != logical
		revoked := c.revoked()
		if err != nil || invalidSize || revoked || ctx.Err() != nil {
			// A busy native runner or failed HTTP exchange says nothing
			// about the already verified on-disk state.
			if err == nil && invalidSize && c.removeCheckpoint(f) == nil {
				used -= f.size
			}
			// Reset the native slot before it can serve the next chat, even
			// when the requesting client disconnected during the restore.
			if _, clearErr := s.checkpointIO(ctx, "erase", c.maxFile, lock, scratch, "", 0); clearErr != nil {
				if errors.Is(clearErr, errCheckpointWriterActive) {
					release = false
				}
				// As with an image handoff, a failed reset leaves unknown
				// state. Retire this child before releasing the single slot.
				return nil, errors.Join(fmt.Errorf("reset failed chat restore: %w", clearErr), s.Close())
			}
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if revoked {
				return nil, nil
			}
			continue
		}
		now := time.Now()
		os.Chtimes(source, now, now)
		c.restored = true
		slog.Debug("restored chat prefix", "bytes", n, "incremental_read", direct)
		break
	}
	return c, nil
}

// The worker exclusively owns one immutable snapshot and the filesystem
// lock. Only the slot owner updates the live prefix and throttling fields.
type checkpointWrite struct {
	prefix                   string
	tokens                   int
	target                   int64 // soft limit for optional rewind states, never for model state
	captured, done           chan struct{}
	fullOnly, attemptedDelta bool
	fullTooLarge             bool      // read only after done
	published                time.Time // read only after done
}

func (save *checkpointWrite) mayRestore(c *chatCheckpoint) bool {
	prefix := c.prefix()
	if save.prefix == prefix {
		return true
	}
	files, _, err := c.listFiles(prefix)
	if err == nil {
		for _, f := range files {
			if f.size > 0 && f.size <= c.maxFile {
				return true
			}
		}
	}
	return false
}

func (save *checkpointWrite) wait(ctx context.Context, timeout time.Duration) bool {
	select {
	case <-save.done:
		return true
	default:
	}
	if timeout <= 0 {
		return false
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case <-save.done:
		return true
	case <-ctx.Done():
	case <-timer.C:
	}
	return false
}

// Caller owns the single slot. Same-session chat polls without blocking.
func (s *llamaServerRunner) collectChatCheckpoint(ctx context.Context, timeout time.Duration) {
	save := s.checkpointWriting.Load()
	if save == nil || !save.wait(ctx, timeout) {
		return
	}
	s.checkpointWriting.Store(nil)
	// A streaming keyframe can occupy more than half the pool. If a full
	// replacement cannot coexist with it, allow the next turn to try a
	// delta again. Keep the full retry pending on transient probe errors.
	if !save.published.IsZero() || save.fullTooLarge {
		if s.checkpointRebase == save.prefix {
			s.checkpointRebase = ""
		}
	} else if save.attemptedDelta {
		s.checkpointRebase = save.prefix
	}
	if !save.published.IsZero() && s.checkpointResident == save.prefix && save.published.After(s.checkpointTime) {
		s.checkpointTime, s.checkpointTokens = save.published, save.tokens
	}
}

func (s *llamaServerRunner) finishChatCheckpoint(ctx context.Context, c *chatCheckpoint, tokens int, cached *int) {
	s.checkpointResident = c.prefix()
	s.collectChatCheckpoint(ctx, 0)
	if s.checkpointWriting.Load() != nil {
		return
	}
	if tokens < 1024 || c.maxFile <= 0 || c.revoked() {
		return
	}
	// A short continuation after a successful reload already has a durable
	// prefix. Save the SSD round trip for a later turn with more new work.
	if c.restored && cached != nil && *cached >= 1024 && *cached <= tokens && tokens-*cached < 256 {
		s.checkpointTime = time.Now()
		s.checkpointTokens = *cached
		return
	}
	changedBranch := cached != nil && *cached >= 0 && tokens-*cached >= 1024 && *cached < tokens/2
	if !changedBranch && !s.checkpointTime.IsZero() && time.Since(s.checkpointTime) < 5*time.Minute && tokens < s.checkpointTokens+2048 {
		return
	}
	// Leave rotation room for a keyframe, a delta and a replacement. Native
	// may exceed this soft target for mandatory state, never the hard cap.
	save := &checkpointWrite{prefix: c.prefix(), tokens: tokens, target: min(c.maxFile, c.budget/3)}
	if !s.launch.handoff.checkpointAsync {
		s.writeChatCheckpoint(ctx, c, save)
		if !save.published.IsZero() {
			s.checkpointTime, s.checkpointTokens = save.published, save.tokens
		}
		return
	}
	save.fullOnly = s.checkpointRebase == save.prefix
	save.captured, save.done = make(chan struct{}), make(chan struct{})
	s.checkpointWriting.Store(save)
	go func() {
		defer close(save.done)
		s.writeChatCheckpoint(context.WithoutCancel(ctx), c, save)
	}()
	// Keep the native slot exclusively until it either detaches from live
	// state or finishes synchronously (including older/low-memory servers).
	select {
	case <-save.captured:
	case <-save.done:
		s.collectChatCheckpoint(ctx, 0)
	}
}

func (s *llamaServerRunner) writeChatCheckpoint(ctx context.Context, c *chatCheckpoint, save *checkpointWrite) {
	cfg := s.launch.handoff
	lock, err := cfg.lock()
	if err != nil {
		return
	}
	scratch := filepath.Join(cfg.directory, handoffFile)
	release := true
	defer func() {
		if release {
			os.Remove(scratch)
			os.Remove(scratch + ".base")
			lock.Close()
		}
	}()
	if os.MkdirAll(c.directory, 0700) != nil || c.revoked() {
		return
	}
	files, used, err := c.files()
	if err != nil {
		return
	}
	os.Remove(scratch + ".base")
	// The client can close its stream after receiving the final token. A
	// completed turn with a native save in flight still needs publication.
	saveCtx := context.WithoutCancel(ctx)
	base := ""
	saveLimit := min(c.maxFile, c.budget-used)
	if !save.fullOnly && saveLimit > 0 && (saveLimit == c.maxFile || c.incremental) {
		base = c.linkDeltaBase(saveCtx, files, scratch, save.captured != nil, c.budget-used)
	}
	os.Remove(scratch)
	f, err := os.OpenFile(scratch, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return
	}
	f.Close()
	var n int64
	// Try a bounded delta in free space first. Its decoded size can exceed
	// free disk space because the new reader reconstructs it as a stream.
	if base != "" {
		var encoded int64
		if saveLimit < c.maxFile {
			encoded = saveLimit
		}
		save.attemptedDelta = true
		if encoded > 0 {
			save.target = min(save.target, encoded)
		}
		n, err = s.checkpointAction(ctx, "save", c.maxFile, lock, scratch, base, encoded, save)
	}
	if (base == "" || errors.Is(err, errCheckpointDeltaSave)) && !c.revoked() {
		// The failed delta is no longer reading the keyframe. Unpin it
		// before quota enforcement can count its bytes as available.
		if base != "" {
			if removeErr := os.Remove(scratch + ".base"); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
				return
			}
		}
		base = ""
		// Remove any incomplete delta before budgeting the full retry.
		if err != nil && os.Truncate(scratch, 0) != nil {
			return
		}
		if saveLimit < c.maxFile && cfg.checkpointProbe {
			var keep, key string
			limit := c.maxFile
			protect := func() {
				var retained int64
				keep, key, retained = c.protectedCheckpoint(files)
				limit = min(c.maxFile, c.budget-retained)
			}
			// Async-capable runners cap optional rewind points at target. If
			// that fits, a read-only probe can size the full state before
			// hashing potentially GiB of old slots to plan an eviction.
			probeFirst := cfg.checkpointAsync && save.target > 0 && saveLimit >= save.target
			if !probeFirst {
				protect()
			}
			var needed int64
			var probeErr error
			probe := func() bool {
				if limit <= 0 {
					save.fullTooLarge = true
					return false
				}
				needed, probeErr = s.checkpointAction(ctx, "probe", limit, lock, scratch, "", 0, save)
				save.fullTooLarge = errors.Is(probeErr, errCheckpointBudget)
				if errors.Is(probeErr, errCheckpointWriterActive) {
					release = false
				}
				return release && probeErr == nil && needed > 0 && needed <= limit
			}
			if probe() && probeFirst && needed > saveLimit {
				// Only mandatory state can exceed the target. Test it against
				// the verified retention limit before reserving any space.
				protect()
				save.fullTooLarge = needed > limit
			}
			if save.fullTooLarge && key != "" {
				// A large delta plus its base can otherwise stop rotation forever.
				// Probe again with only the verified independent keyframe protected.
				// Never evict the delta on a failed probe or a transport error.
				baseSize, e := c.keyframeSize(filepath.Join(c.directory, key))
				if e != nil || c.revoked() || c.budget-baseSize <= limit {
					return
				}
				keep, key = key, ""
				limit = min(c.maxFile, c.budget-baseSize)
				if !probe() {
					return
				}
			}
			if !release || probeErr != nil || needed <= 0 || needed > limit || c.revoked() {
				return
			}
			saveLimit = needed
			if !c.reserveProtectedSpace(files, used, needed, keep, key) {
				return
			}
		}
		if saveLimit <= 0 {
			return
		}
		n, err = s.checkpointAction(ctx, "save", saveLimit, lock, scratch, "", 0, save)
	}
	if errors.Is(err, errCheckpointWriterActive) {
		release = false
		return
	}
	if err != nil || n <= 0 || n > saveLimit || c.revoked() {
		return
	}
	storedBase, err := checkpointBase(scratch)
	if err != nil || storedBase != "" && storedBase != base {
		return
	}
	sum, _, err := c.checksum(saveCtx, scratch, n, storedBase)
	if err != nil {
		return
	}
	baseName := ""
	if storedBase != "" {
		// A detached delta only read the base as opaque bytes. Verify its
		// content before publication, off the live inference path.
		if save.captured != nil {
			if _, _, err = c.verifiedBase(saveCtx, storedBase); err != nil {
				return
			}
		}
		baseName = c.prefix() + storedBase + ".slot"
	}
	name := c.prefix() + hex.EncodeToString(sum[:]) + ".slot"
	dest := filepath.Join(c.directory, name)
	if err = os.Rename(scratch, dest); err != nil {
		return
	}
	// Offline deletion publishes the revocation before it enumerates slots.
	if c.revoked() {
		os.Remove(dest)
		return
	}
	// Only a published checkpoint can suppress the next turn's save. A
	// transient native error or a short write leaves the old baseline intact.
	save.published = time.Now()
	// Retain one independent previous turn for edited branches, within the
	// existing family quota. A delta already keeps its own full keyframe.
	if baseName == "" {
		baseName = c.previousKeyframe(saveCtx, files, name)
	}
	for _, f := range files {
		if f.name != name && f.name != baseName && strings.HasPrefix(f.name, c.prefix()) {
			c.removeCheckpoint(f)
		}
	}
	slog.Debug("saved chat prefix", "bytes", n)
}

func (c *chatCheckpoint) previousKeyframe(ctx context.Context, files []checkpointFile, current string) string {
	var previous string
	for _, f := range files {
		if f.name == current || !strings.HasPrefix(f.name, c.prefix()) || f.size <= 0 || f.size > c.maxFile {
			continue
		}
		if digest, err := checkpointBase(filepath.Join(c.directory, f.name)); err != nil || digest != "" {
			continue
		}
		// Only pay for verification when keeping the newer keyframe
		// would discard another independent turn.
		if previous != "" {
			if _, _, err := c.verifiedBase(ctx, previous[130:194]); err == nil {
				return previous
			}
		}
		previous = f.name
	}
	return previous
}
