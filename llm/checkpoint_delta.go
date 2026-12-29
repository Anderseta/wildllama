package llm

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/internal/filesnapshot"
	"github.com/ollama/ollama/internal/streamio"
)

const deltaMagic = "WLDDEL01"
const checkpointDeltaEnv = "WILDLLAMA_CHAT_CHECKPOINT_INCREMENTAL"

func checkpointBase(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	var header [72]byte
	n, err := io.ReadFull(f, header[:])
	if err != nil && !errors.Is(err, io.ErrUnexpectedEOF) && !errors.Is(err, io.EOF) {
		return "", err
	}
	return checkpointBaseDigest(header[:n])
}

func checkpointBaseDigest(header []byte) (string, error) {
	if len(header) < 8 || string(header[:8]) != deltaMagic {
		return "", nil
	}
	if len(header) != 72 {
		return "", io.ErrUnexpectedEOF
	}
	id := string(header[8:])
	digest, err := hex.DecodeString(id)
	if err != nil || hex.EncodeToString(digest) != id {
		return "", fmt.Errorf("invalid checkpoint base digest")
	}
	return id, nil
}

// Decoding never follows another delta. Cap both the materialized file and
// individual records and reject trailing bytes before submitting to the runner.
type checkpointReader struct {
	input                  *bufio.Reader
	base                   io.ReaderAt
	baseSize, limit, total int64
	remaining, baseOffset  int64
	done                   bool
}

func readCheckpointRecords(src io.Reader, base io.ReaderAt, baseSize, limit int64) *checkpointReader {
	return &checkpointReader{input: bufio.NewReaderSize(src, 4096), base: base, baseSize: baseSize, limit: limit}
}

func (r *checkpointReader) nextRecord() error {
	kind, err := r.input.ReadByte()
	if err == io.EOF {
		return io.ErrUnexpectedEOF
	}
	if err != nil {
		return err
	}
	if kind == 0 {
		if _, err = r.input.ReadByte(); err != io.EOF || r.total == 0 {
			return fmt.Errorf("invalid checkpoint terminator")
		}
		r.done = true
		return io.EOF
	}
	if kind != 1 && kind != 2 {
		return fmt.Errorf("invalid checkpoint record")
	}
	headerSize := 4
	if kind == 2 {
		headerSize += 8
	}
	header, err := r.input.Peek(headerSize)
	if err == io.EOF {
		return io.ErrUnexpectedEOF
	}
	if err != nil {
		return err
	}
	n := int64(binary.LittleEndian.Uint32(header))
	if n == 0 || n > 65536 || n > r.limit-r.total {
		return fmt.Errorf("invalid checkpoint length")
	}
	r.baseOffset = -1 // literal data follows the header
	if kind == 2 {
		off := binary.LittleEndian.Uint64(header[4:])
		if n > r.baseSize || off > uint64(r.baseSize-n) {
			return fmt.Errorf("invalid checkpoint span")
		}
		r.baseOffset = int64(off)
	}
	_, _ = r.input.Discard(headerSize)
	r.remaining = n
	r.total += n
	return nil
}

func (r *checkpointReader) Read(dst []byte) (int, error) {
	if len(dst) == 0 {
		return 0, nil
	}
	if r.done {
		return 0, io.EOF
	}
	if r.remaining == 0 {
		if err := r.nextRecord(); err != nil {
			return 0, err
		}
	}
	dst = dst[:min(int64(len(dst)), r.remaining)]
	var n int
	var err error
	if r.baseOffset >= 0 {
		n, err = r.base.ReadAt(dst, r.baseOffset)
		r.baseOffset += int64(n)
	} else {
		n, err = r.input.Read(dst)
	}
	r.remaining -= int64(n)
	if err == io.EOF {
		if r.remaining != 0 {
			return n, io.ErrUnexpectedEOF
		}
		err = nil
	}
	return n, err
}

func expandCheckpoint(ctx context.Context, reader io.Reader, base io.ReaderAt, baseSize int64, dst io.Writer, limit int64) (int64, error) {
	return io.Copy(dst, streamio.ContextReader{Ctx: ctx, R: readCheckpointRecords(reader, base, baseSize, limit)})
}

// Check the framing while hashing the encoded file. Counting copy spans
// needs only the keyframe size, never another read of the copied bytes.
func (c *chatCheckpoint) checksum(ctx context.Context, path string, size int64, digest string) ([32]byte, int64, error) {
	if digest == "" {
		sum, _, err := handoffChecksum(ctx, path, size)
		return sum, size, err
	}
	var sum [32]byte
	baseSize, err := c.keyframeSize(filepath.Join(c.directory, c.prefix()+digest+".slot"))
	if err != nil {
		return sum, 0, err
	}
	f, err := os.Open(path)
	if err != nil {
		return sum, 0, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return sum, 0, err
	}
	if !info.Mode().IsRegular() || info.Size() != size || size <= 72 {
		return sum, 0, errors.New("incomplete checkpoint delta")
	}
	hash := sha256.New()
	encoded := &io.LimitedReader{R: streamio.ContextReader{Ctx: ctx, R: f}, N: size + 1}
	input := bufio.NewReaderSize(io.TeeReader(encoded, hash), 32<<10)
	header, err := input.Peek(72)
	if err != nil || string(header) != deltaMagic+digest {
		return sum, 0, errors.New("checkpoint header changed")
	}
	_, _ = input.Discard(72)
	r := readCheckpointRecords(input, nil, baseSize, c.maxFile)
	for {
		err = r.nextRecord()
		if err == io.EOF {
			break
		}
		if err != nil {
			return sum, 0, err
		}
		if r.baseOffset < 0 {
			if _, err = r.input.Discard(int(r.remaining)); err != nil {
				return sum, 0, err
			}
		}
	}
	if encoded.N != 1 {
		return sum, 0, errors.New("checkpoint delta size changed")
	}
	copy(sum[:], hash.Sum(nil))
	return sum, r.total, nil
}

func (c *chatCheckpoint) materialize(ctx context.Context, source, scratch, digest string, verified os.FileInfo, scratchBudget int64) (int64, error) {
	if digest == "" {
		return verified.Size(), linkVerifiedCheckpoint(source, scratch, verified)
	}
	basePath, baseInfo, err := c.verifiedBase(ctx, digest)
	if err != nil {
		return 0, err
	}
	base, err := os.Open(basePath)
	if err != nil {
		return 0, err
	}
	defer base.Close()
	if info, err := base.Stat(); err != nil || !filesnapshot.Same(baseInfo, info) {
		return 0, errors.New("checkpoint base changed before restore")
	}
	delta, err := os.Open(source)
	if err != nil {
		return 0, err
	}
	defer delta.Close()
	if info, err := delta.Stat(); err != nil || !filesnapshot.Same(verified, info) {
		return 0, errors.New("checkpoint delta changed before restore")
	}
	if _, err = delta.Seek(72, io.SeekStart); err != nil {
		return 0, err
	}
	dst, err := os.OpenFile(scratch, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return 0, err
	}
	n, writeErr := expandCheckpoint(ctx, delta, base, baseInfo.Size(), dst, min(c.maxFile, scratchBudget))
	return n, errors.Join(writeErr, dst.Close())
}

func (c *chatCheckpoint) keyframeSize(basePath string) (int64, error) {
	info, err := os.Lstat(basePath)
	if err != nil {
		return 0, err
	}
	if !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > c.maxFile {
		return 0, fmt.Errorf("invalid checkpoint base")
	}
	if parent, err := checkpointBase(basePath); err != nil || parent != "" {
		return 0, fmt.Errorf("checkpoint base is not a full slot")
	}
	return info.Size(), nil
}

func (c *chatCheckpoint) verifiedBase(ctx context.Context, digest string) (string, os.FileInfo, error) {
	basePath := filepath.Join(c.directory, c.prefix()+digest+".slot")
	size, err := c.keyframeSize(basePath)
	if err != nil {
		return "", nil, err
	}
	sum, info, err := handoffChecksum(ctx, basePath, size)
	if err != nil {
		return "", nil, err
	}
	if hex.EncodeToString(sum[:]) != digest {
		return "", nil, fmt.Errorf("damaged checkpoint base")
	}
	return basePath, info, nil
}

// Recheck the link itself. An atomic replacement of the original path
// between a checksum and os.Link must never feed different data to the slot.
func linkVerifiedCheckpoint(source, dest string, verified os.FileInfo) error {
	if err := os.Link(source, dest); err != nil {
		return err
	}
	if linked, err := os.Lstat(dest); err != nil || !filesnapshot.Same(verified, linked) {
		os.Remove(dest)
		return errors.New("checkpoint changed before link")
	}
	return nil
}

// Both hard links pin immutable inputs until the native restore finishes.
func (c *chatCheckpoint) linkRestore(ctx context.Context, source, scratch, digest string, verified os.FileInfo) error {
	base, info, err := c.verifiedBase(ctx, digest)
	if err != nil {
		return err
	}
	if err := linkVerifiedCheckpoint(base, scratch+".base", info); err != nil {
		return err
	}
	if err := linkVerifiedCheckpoint(source, scratch, verified); err != nil {
		os.Remove(scratch + ".base")
		return err
	}
	return nil
}

// Rotate the keyframe when its last delta grows large. Hard links pin the
// immutable input until the native writer exits, including across chat deletion.
func (c *chatCheckpoint) linkDeltaBase(ctx context.Context, files []checkpointFile, scratch string, deferred bool, free int64) string {
	if option, explicit := os.LookupEnv(checkpointDeltaEnv); option != "1" && (explicit || !c.incremental) {
		return ""
	}
	var lastDelta int64
	for _, f := range files {
		if !strings.HasPrefix(f.name, c.prefix()) {
			continue
		}
		path := filepath.Join(c.directory, f.name)
		digest, err := checkpointBase(path)
		if err != nil {
			continue
		}
		if digest != "" {
			lastDelta = f.size
			continue
		}
		if lastDelta > f.size/2 || lastDelta >= free || f.size > c.maxFile || free < 73 {
			return ""
		}
		if !deferred {
			sum, info, err := handoffChecksum(ctx, path, f.size)
			if err != nil || !filesnapshot.Same(f.identity, info) || hex.EncodeToString(sum[:]) != f.name[130:194] {
				return ""
			}
		}
		if err = linkVerifiedCheckpoint(path, scratch+".base", f.identity); err != nil {
			return ""
		}
		return f.name[130:194]
	}
	return ""
}

// files is newest first. Evict by the newest member of each snapshot family.
// Within the current family keep the last usable slot and its keyframe. This
// also reclaims superseded files after a crash or a reduction in the quota.
func (c *chatCheckpoint) reserveSaveSpace(files []checkpointFile, used, needed int64) bool {
	keep, base, _ := c.protectedCheckpoint(files)
	return c.reserveProtectedSpace(files, used, needed, keep, base)
}

func (c *chatCheckpoint) reserveProtectedSpace(files []checkpointFile, used, needed int64, keep, base string) bool {
	if needed <= 0 || needed > c.budget {
		return false
	}
	target := c.budget - needed
	if used <= target {
		return true
	}
	own := c.prefix()
	groups := make(map[string][]checkpointFile)
	var order []string
	remove := func(f checkpointFile) bool {
		if err := c.removeCheckpoint(f); err != nil && !errors.Is(err, os.ErrNotExist) {
			return false
		}
		used -= f.size
		return true
	}
	for _, f := range files {
		family := f.name[:130]
		if family != own {
			if len(groups[family]) == 0 {
				order = append(order, family)
			}
			groups[family] = append(groups[family], f)
			continue
		}
		if f.name != keep && f.name != base && !remove(f) {
			return false
		}
	}
	for i := len(order) - 1; used > target && i >= 0; i-- {
		for _, f := range groups[order[i]] {
			if !remove(f) {
				return false
			}
		}
	}
	return used <= target
}

// Only complete, restorable families need protection. files is newest first.
func (c *chatCheckpoint) protectedCheckpoint(files []checkpointFile) (string, string, int64) {
	for _, f := range files {
		if !strings.HasPrefix(f.name, c.prefix()) || f.size <= 0 || f.size > c.maxFile {
			continue
		}
		digest, err := checkpointBase(filepath.Join(c.directory, f.name))
		if err != nil {
			continue
		}
		// The latest header alone is not proof of a usable checkpoint. Verify
		// before allowing eviction of an earlier independent turn.
		sum, _, err := c.checksum(context.Background(), filepath.Join(c.directory, f.name), f.size, digest)
		if err != nil || hex.EncodeToString(sum[:]) != f.name[130:194] {
			continue
		}
		if digest == "" {
			return f.name, "", f.size
		}
		if _, info, err := c.verifiedBase(context.Background(), digest); err == nil {
			return f.name, c.prefix() + digest + ".slot", info.Size() + f.size
		}
	}
	return "", "", 0
}
