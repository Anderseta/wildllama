package parser

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/user"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"

	"golang.org/x/mod/semver"
	"golang.org/x/sync/errgroup"
	"golang.org/x/text/encoding/unicode"
	"golang.org/x/text/transform"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/filesnapshot"
	"github.com/ollama/ollama/internal/pathresolve"
	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/types/model"
)

var ErrModelNotFound = errors.New("no Modelfile or safetensors files found")
var errEmptySource = errors.New("FROM, DRAFT and ADAPTER require a non-empty source")

type Modelfile struct {
	Commands []Command
}

func (f Modelfile) String() string {
	var sb strings.Builder
	for _, cmd := range f.Commands {
		fmt.Fprintln(&sb, cmd.String())
	}

	return sb.String()
}

var deprecatedParameters = []string{
	"penalize_newline",
	"low_vram",
	"f16_kv",
	"logits_all",
	"vocab_only",
	"use_mlock",
	"mirostat",
	"mirostat_tau",
	"mirostat_eta",
}

// CreateRequest creates a new *api.CreateRequest from an existing Modelfile
func (f Modelfile) CreateRequest(relativeDir string) (*api.CreateRequest, error) {
	return f.CreateRequestContext(context.Background(), relativeDir)
}

// CreateRequestContext interrupts discovery and hashing of large local shards
// when the import is cancelled, before uploading any data.
func (f Modelfile) CreateRequestContext(ctx context.Context, relativeDir string) (*api.CreateRequest, error) {
	if ctx == nil {
		return nil, errors.New("nil create context")
	}
	req := &api.CreateRequest{}

	var messages []api.Message
	var licenses []string
	params := make(map[string]any)
	var modelPaths, draftPaths, adapterPaths []string

	for _, c := range f.Commands {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		switch c.Name {
		case "model", "draft":
			if c.Name == "model" && req.From != "" {
				return nil, errors.New("a named FROM cannot be combined with another base model")
			}
			paths, err := expandPaths(c.Args, relativeDir)
			if c.Name == "model" && errors.Is(err, os.ErrNotExist) {
				if len(modelPaths) > 0 {
					return nil, errors.New("a named FROM cannot be combined with local model files")
				}
				req.From = c.Args
				continue
			}
			if err != nil {
				return nil, err
			}

			// Once a local source matched, a missing member (for example
			// a dangling shard link) is a file error, even for FROM.
			for _, path := range paths {
				files, err := localModelFiles(ctx, path)
				if err != nil {
					return nil, err
				}
				if c.Name == "model" {
					modelPaths = append(modelPaths, files...)
				} else {
					draftPaths = append(draftPaths, files...)
				}
			}
		case "adapter":
			if len(adapterPaths) > 0 {
				return nil, errors.New("only one ADAPTER is supported")
			}
			path, err := expandPath(c.Args, relativeDir)
			if err != nil {
				return nil, err
			}

			adapterPaths, err = localModelFiles(ctx, path)
			if err != nil {
				return nil, err
			}
		case "template":
			req.Template = c.Args
		case "system":
			req.System = c.Args
		case "license":
			licenses = append(licenses, c.Args)
		case "renderer":
			req.Renderer = c.Args
		case "parser":
			req.Parser = c.Args
		case "capability":
			if !model.Capability(c.Args).IsValid() {
				return nil, fmt.Errorf("unknown capability: %q", c.Args)
			}
			req.Capabilities = append(req.Capabilities, c.Args)
		case "requires":
			// golang.org/x/mod/semver requires "v" prefix
			requires := c.Args
			if !strings.HasPrefix(requires, "v") {
				requires = "v" + requires
			}
			if !semver.IsValid(requires) {
				return nil, fmt.Errorf("requires must be a valid semver (e.g. 0.14.0)")
			}
			req.Requires = strings.TrimPrefix(requires, "v")
		case "message":
			role, msg, _ := strings.Cut(c.Args, ": ")
			messages = append(messages, api.Message{Role: role, Content: msg})
		default:
			if slices.Contains(deprecatedParameters, c.Name) {
				fmt.Printf("warning: parameter %s is deprecated\n", c.Name)
				break
			}

			ps, err := api.FormatParams(map[string][]string{c.Name: {c.Args}})
			if err != nil {
				return nil, err
			}

			for k, v := range ps {
				if ks, ok := params[k].([]string); ok {
					params[k] = append(ks, v.([]string)...)
				} else if vs, ok := v.([]string); ok {
					params[k] = vs
				} else {
					params[k] = v
				}
			}
		}
	}

	// Match actual directory members, not just the FROM and DRAFT paths.
	// Validate all commands before hashing potentially very large shards.
	if err := rejectMatchingWeights(ctx, modelPaths, draftPaths); err != nil {
		return nil, err
	}
	var err error
	if req.Files, err = fileDigestMap(ctx, modelPaths); err != nil {
		return nil, err
	}
	if req.DraftFiles, err = fileDigestMap(ctx, draftPaths); err != nil {
		return nil, err
	}
	if req.Adapters, err = fileDigestMap(ctx, adapterPaths); err != nil {
		return nil, err
	}
	if len(params) > 0 {
		req.Parameters = params
	}
	if len(messages) > 0 {
		req.Messages = messages
	}
	if len(licenses) > 0 {
		req.License = licenses
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return req, nil
}

func expandPaths(path, relativeDir string) ([]string, error) {
	path, err := expandPath(path, relativeDir)
	if err != nil {
		return nil, err
	}

	// Prefer a literal path containing brackets, even when a sibling also
	// matches the pattern (for example, "models[1]" and "models1").
	if strings.Contains(path, "[") {
		if _, statErr := os.Lstat(path); statErr == nil {
			return []string{path}, nil
		}
	}
	pattern := path
	// Escape the longest existing literal prefix even when a later
	// directory is itself a wildcard, e.g. weights[1]/*/part-*.gguf.
	for dir := filepath.Dir(path); strings.ContainsAny(dir, "*?["); dir = filepath.Dir(dir) {
		if info, statErr := os.Stat(dir); statErr == nil && info.IsDir() {
			pattern = globDirEscaper.Replace(dir) + path[len(dir):]
			break
		}
		if filepath.Dir(dir) == dir {
			break
		}
	}
	matches, err := filepath.Glob(pattern)
	if err != nil {
		return nil, err
	}
	if len(matches) == 0 {
		// Windows rejects wildcard characters even in a Stat call. Treat an
		// unmatched FROM as a model name, but keep DRAFT strictly file-based.
		if runtime.GOOS == "windows" && strings.ContainsAny(path, "*?") {
			return nil, &os.PathError{Op: "glob", Path: path, Err: os.ErrNotExist}
		}
		// Glob suppresses I/O errors. Distinguish an unmatched source from
		// an inaccessible one before allowing FROM to use a model name.
		if _, err := os.Lstat(path); err != nil {
			return nil, err
		}
		return []string{path}, nil
	}
	return matches, nil
}

var globDirEscaper = strings.NewReplacer("[", "[[]", "*", "[*]", "?", "[?]")

func rejectMatchingWeights(ctx context.Context, model, draft []string) error {
	if len(model) == 0 || len(draft) == 0 {
		return nil
	}
	// Safetensors directories can share a tokenizer and templates.
	sidecar := func(path string) bool {
		switch filepath.Ext(path) {
		case ".json", ".jinja":
			return true
		}
		return filepath.Base(path) == "tokenizer.model"
	}
	// Stat each weight only once. Same-file candidates necessarily have
	// the same size. This avoids quadratic disk probes for split models.
	bySize := make(map[int64][]os.FileInfo)
	for _, path := range model {
		if err := ctx.Err(); err != nil {
			return err
		}
		if sidecar(path) {
			continue
		}
		info, err := os.Stat(path)
		if err != nil {
			return err
		}
		bySize[info.Size()] = append(bySize[info.Size()], info)
	}
	for _, path := range draft {
		if err := ctx.Err(); err != nil {
			return err
		}
		if sidecar(path) {
			continue
		}
		info, err := os.Stat(path)
		if err != nil {
			return err
		}
		for _, source := range bySize[info.Size()] {
			if os.SameFile(source, info) {
				return fmt.Errorf("DRAFT must not reference the same local path as FROM: %s", path)
			}
		}
	}
	return nil
}

func localModelFiles(ctx context.Context, path string) ([]string, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}

	var files []string
	if fi.IsDir() {
		// Compare resolved members against the resolved directory, so a
		// junction to the entire model folder is not treated as an escape.
		path, err = pathresolve.Existing(path)
		if err != nil {
			return nil, err
		}
		fs, err := filesForModel(path)
		if err != nil {
			return nil, err
		}

		for _, f := range fs {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			f, err := pathresolve.Existing(f)
			if err != nil {
				return nil, err
			}

			rel, err := filepath.Rel(path, f)
			if err != nil {
				return nil, err
			}

			if !filepath.IsLocal(rel) {
				if strings.Contains(rel, ".cache") {
					return nil, fmt.Errorf("insecure path: %s\n\nUse --local-dir <dir> when downloading model to disable caching", rel)
				}
				return nil, fmt.Errorf("insecure path: %s", rel)
			}

			files = append(files, f)
		}
	} else {
		files = []string{path}
	}
	return files, nil
}

func fileDigestMap(ctx context.Context, files []string) (map[string]string, error) {
	if len(files) == 0 {
		return nil, nil
	}
	fl := make(map[string]string, len(files))
	seen := make(map[string]bool, len(files))
	var mu sync.Mutex
	g, hashCtx := errgroup.WithContext(ctx)
	g.SetLimit(max(runtime.GOMAXPROCS(0)-1, 1))
	for _, f := range files {
		if hashCtx.Err() != nil {
			break
		}
		if seen[f] {
			continue
		}
		seen[f] = true
		g.Go(func() error {
			digest, err := digestForFile(hashCtx, f)
			if err != nil {
				return err
			}

			mu.Lock()
			defer mu.Unlock()
			fl[f] = digest
			return nil
		})
	}

	if err := g.Wait(); err != nil {
		return nil, err
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return fl, nil
}

func digestForFile(ctx context.Context, filename string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	resolved, err := pathresolve.Existing(filename)
	if err != nil {
		return "", err
	}

	info, err := os.Stat(resolved)
	if err != nil {
		return "", err
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("%s is not a regular file", filename)
	}
	bin, err := os.Open(resolved)
	if err != nil {
		return "", err
	}
	defer bin.Close()
	before, err := bin.Stat()
	if err != nil {
		return "", err
	}
	if !filesnapshot.Same(info, before) {
		return "", fmt.Errorf("%s changed while opening for digest", filename)
	}

	hash := sha256.New()
	n, err := io.Copy(hash, streamio.ContextReader{Ctx: ctx, R: bin})
	if err != nil {
		return "", err
	}
	after, err := os.Stat(filename)
	if err != nil {
		return "", err
	}
	if n != before.Size() || !filesnapshot.Same(before, after) {
		return "", fmt.Errorf("%s changed while calculating its digest", filename)
	}
	return fmt.Sprintf("sha256:%x", hash.Sum(nil)), nil
}

func filesForModel(path string) ([]string, error) {
	path = globDirEscaper.Replace(path)
	detectContentType := func(path string) (string, error) {
		f, err := os.Open(path)
		if err != nil {
			return "", err
		}
		defer f.Close()

		var b bytes.Buffer
		b.Grow(512)

		if _, err := io.CopyN(&b, f, 512); err != nil && !errors.Is(err, io.EOF) {
			return "", err
		}

		contentType, _, _ := strings.Cut(http.DetectContentType(b.Bytes()), ";")
		return contentType, nil
	}

	glob := func(pattern, contentType string) ([]string, error) {
		matches, err := filepath.Glob(pattern)
		if err != nil {
			return nil, err
		}

		for _, match := range matches {
			if ct, err := detectContentType(match); err != nil {
				return nil, err
			} else if len(contentType) > 0 && ct != contentType {
				return nil, fmt.Errorf("invalid content type for %s: expected %s, got %s", match, contentType, ct)
			}
		}

		return matches, nil
	}

	var files []string
	// some safetensors files do not properly match "application/octet-stream", so skip checking their contentType
	if st, err := glob(filepath.Join(path, "model*.safetensors"), ""); err != nil {
		return nil, err
	} else if len(st) > 0 {
		// safetensors files might be unresolved git lfs references; skip if they are
		// covers model-x-of-y.safetensors, model.fp32-x-of-y.safetensors, model.safetensors
		files = append(files, st...)
		nested, err := glob(filepath.Join(path, "*", "model*.safetensors"), "")
		if err != nil {
			return nil, err
		}
		files = append(files, nested...)
	} else if st, err := glob(filepath.Join(path, "consolidated*.safetensors"), ""); err != nil {
		return nil, err
	} else if len(st) > 0 {
		// covers consolidated.safetensors
		files = append(files, st...)
	} else if pt, _ := glob(filepath.Join(path, "pytorch_model*.bin"), "application/zip"); len(pt) > 0 {
		// pytorch files might also be unresolved git lfs references; skip if they are
		// covers pytorch_model-x-of-y.bin, pytorch_model.fp32-x-of-y.bin, pytorch_model.bin
		files = append(files, pt...)
	} else if pt, _ := glob(filepath.Join(path, "consolidated*.pth"), "application/zip"); len(pt) > 0 {
		// pytorch files might also be unresolved git lfs references; skip if they are
		// covers consolidated.x.pth, consolidated.pth
		files = append(files, pt...)
	} else if gg, err := glob(filepath.Join(path, "*.[gG][gG][uU][fF]"), "application/octet-stream"); err != nil {
		// A failed shard must not cause selection of an unrelated .bin.
		return nil, err
	} else if len(gg) > 0 {
		// GGUF is self-contained. The server reads every selected file
		// as a GGUF layer, including shards and an optional projector.
		return gg, nil
	} else if gg, err := glob(filepath.Join(path, "*.bin"), "application/octet-stream"); err != nil {
		return nil, err
	} else if len(gg) > 0 {
		return gg, nil
	} else {
		return nil, ErrModelNotFound
	}

	// add configuration files, json files are detected as text/plain
	js, err := glob(filepath.Join(path, "*.json"), "text/plain")
	if err != nil {
		return nil, err
	}
	files = append(files, js...)

	// bert models require a nested config.json
	// TODO(mxyng): merge this with the glob above
	js, err = glob(filepath.Join(path, "**/*.json"), "text/plain")
	if err != nil {
		return nil, err
	}
	files = append(files, js...)

	// Transformers stores a tokenizer's default template in this standalone
	// file when it is not embedded in tokenizer_config.json.
	chatTemplates, err := glob(filepath.Join(path, "chat_template.jinja"), "text/plain")
	if err != nil {
		return nil, err
	}
	files = append(files, chatTemplates...)

	// add tokenizer.model if it exists (tokenizer.json is automatically picked up by the previous glob)
	// tokenizer.model might be a unresolved git lfs reference; error if it is
	if tks, _ := glob(filepath.Join(path, "tokenizer.model"), "application/octet-stream"); len(tks) > 0 {
		files = append(files, tks...)
	} else if tks, _ := glob(filepath.Join(path, "**/tokenizer.model"), "text/plain"); len(tks) > 0 {
		// some times tokenizer.model is in a subdirectory (e.g. meta-llama/Meta-Llama-3-8B)
		files = append(files, tks...)
	}

	return files, nil
}

type Command struct {
	Name string
	Args string
}

func (c Command) String() string {
	var sb strings.Builder
	switch c.Name {
	case "model":
		fmt.Fprintf(&sb, "FROM %s", quote(c.Args))
	case "license", "template", "system", "adapter", "renderer", "parser", "requires", "draft", "capability":
		fmt.Fprintf(&sb, "%s %s", strings.ToUpper(c.Name), quote(c.Args))
	case "message":
		role, message, _ := strings.Cut(c.Args, ": ")
		fmt.Fprintf(&sb, "MESSAGE %s %s", role, quote(message))
	default:
		fmt.Fprintf(&sb, "PARAMETER %s %s", c.Name, quote(c.Args))
	}

	return sb.String()
}

type state int

const (
	stateNil state = iota
	stateName
	stateValue
	stateParameter
	stateMessage
	stateComment
)

var (
	errMissingFrom        = errors.New("no FROM line")
	errInvalidMessageRole = errors.New("message role must be one of \"system\", \"user\", or \"assistant\"")
	errInvalidCommand     = errors.New("command must be one of \"from\", \"license\", \"template\", \"system\", \"adapter\", \"draft\", \"renderer\", \"parser\", \"parameter\", \"message\", \"requires\", or \"capability\"")
)

type ParserError struct {
	LineNumber int
	Msg        string
}

func (e *ParserError) Error() string {
	if e.LineNumber > 0 {
		return fmt.Sprintf("(line %d): %s", e.LineNumber, e.Msg)
	}
	return e.Msg
}

func ParseFile(r io.Reader) (*Modelfile, error) {
	var cmd Command
	var curr state
	nextLine := 1
	var afterCR bool
	var b bytes.Buffer
	var role string

	var f Modelfile

	tr := unicode.BOMOverride(unicode.UTF8.NewDecoder())
	br := bufio.NewReader(transform.NewReader(r, tr))

	for {
		r, _, err := br.ReadRune()
		if errors.Is(err, io.EOF) {
			break
		} else if err != nil {
			return nil, err
		}

		currLine := nextLine
		if r == '\r' || (r == '\n' && !afterCR) {
			nextLine++
		}
		afterCR = r == '\r'
		if (curr == stateParameter || curr == stateMessage) && b.Len() == 0 && isSpace(r) {
			continue
		}

		next, r, err := parseRuneForState(r, curr)
		if errors.Is(err, io.ErrUnexpectedEOF) {
			return nil, fmt.Errorf("%w: %s", err, b.String())
		} else if err != nil {
			return nil, &ParserError{
				LineNumber: currLine,
				Msg:        err.Error(),
			}
		}

		literal := curr == stateValue && next == stateValue
		// process the state transition, some transitions need to be intercepted and redirected
		if next != curr {
			switch curr {
			case stateName:
				if !isValidCommand(b.String()) {
					return nil, &ParserError{
						LineNumber: currLine,
						Msg:        errInvalidCommand.Error(),
					}
				}

				// next state sometimes depends on the current buffer value
				switch s := strings.ToLower(b.String()); s {
				case "from":
					cmd.Name = "model"
				case "parameter":
					// transition to stateParameter which sets command name
					next = stateParameter
				case "message":
					// transition to stateMessage which validates the message role
					next = stateMessage
					fallthrough
				default:
					cmd.Name = s
				}
			case stateParameter:
				cmd.Name = b.String()
				if strings.EqualFold(cmd.Name, "model") || isValidCommand(cmd.Name) {
					return nil, &ParserError{LineNumber: currLine, Msg: "invalid parameter name " + cmd.Name}
				}
			case stateMessage:
				if !isValidMessageRole(b.String()) {
					return nil, &ParserError{
						LineNumber: currLine,
						Msg:        errInvalidMessageRole.Error(),
					}
				}

				role = b.String()
			case stateComment, stateNil:
				// pass
			case stateValue:
				s, ok := unquote(b.Bytes())
				if !ok {
					if _, err := b.WriteRune(r); err != nil {
						return nil, err
					}

					continue
				}

				if role != "" {
					s = role + ": " + s
					role = ""
				}

				cmd.Args = s
				f.Commands = append(f.Commands, cmd)
			}

			b.Reset()
			curr = next
		}

		// The parser uses zero for a command separator. Values may include
		// non-printing Unicode such as word joiners or non-breaking spaces.
		if literal || strconv.IsPrint(r) {
			if _, err := b.WriteRune(r); err != nil {
				return nil, err
			}
		}
	}

	// flush the buffer
	switch curr {
	case stateComment, stateNil:
		// pass; nothing to flush
	case stateValue:
		s, ok := unquote(b.Bytes())
		if !ok {
			return nil, io.ErrUnexpectedEOF
		}

		if role != "" {
			s = role + ": " + s
		}

		cmd.Args = s
		f.Commands = append(f.Commands, cmd)
	default:
		return nil, io.ErrUnexpectedEOF
	}

	hasModel := false
	for _, cmd := range f.Commands {
		if (cmd.Name == "model" || cmd.Name == "draft" || cmd.Name == "adapter") && strings.TrimSpace(cmd.Args) == "" {
			return nil, errEmptySource
		}
		if cmd.Name == "model" {
			hasModel = true
		}
	}
	if hasModel {
		return &f, nil
	}
	return nil, errMissingFrom
}

func parseRuneForState(r rune, cs state) (state, rune, error) {
	switch cs {
	case stateNil:
		switch {
		case r == '#':
			return stateComment, 0, nil
		case isSpace(r), isNewline(r):
			return stateNil, 0, nil
		default:
			return stateName, r, nil
		}
	case stateName:
		switch {
		case isAlpha(r):
			return stateName, r, nil
		case isSpace(r):
			return stateValue, 0, nil
		default:
			return stateNil, 0, errInvalidCommand
		}
	case stateValue:
		// Spaces belong to a value. Only a line boundary can end it.
		if isNewline(r) {
			return stateNil, r, nil
		}
		return stateValue, r, nil
	case stateParameter:
		switch {
		case isAlpha(r), isNumber(r), r == '_':
			return stateParameter, r, nil
		case isSpace(r):
			return stateValue, 0, nil
		default:
			return stateNil, 0, io.ErrUnexpectedEOF
		}
	case stateMessage:
		switch {
		case isAlpha(r):
			return stateMessage, r, nil
		case isSpace(r):
			return stateValue, 0, nil
		default:
			return stateNil, 0, io.ErrUnexpectedEOF
		}
	case stateComment:
		switch {
		case isNewline(r):
			return stateNil, 0, nil
		default:
			return stateComment, 0, nil
		}
	default:
		return stateNil, 0, errors.New("")
	}
}

func quote(s string) string {
	if strings.ContainsAny(s, "\r\n") || strings.TrimSpace(s) != s || strings.HasPrefix(s, "\"") {
		if strings.Contains(s, "\"") {
			return `"""` + s + `"""`
		}

		return `"` + s + `"`
	}

	return s
}

// Inspect multiline values in the buffer. Copy only the completed value
// so long templates aren't copied at each whitespace or line boundary.
func unquote(raw []byte) (string, bool) {
	s := bytes.TrimSpace(raw)
	if len(s) == 0 || s[0] != '"' {
		return string(s), true
	}
	width := 1
	if bytes.HasPrefix(s, []byte(`"""`)) {
		width = 3
	}
	if len(s) < 2*width || !bytes.HasSuffix(s, s[:width]) {
		return "", false
	}
	return string(s[width : len(s)-width]), true
}

func isAlpha(r rune) bool {
	return r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z'
}

func isNumber(r rune) bool {
	return r >= '0' && r <= '9'
}

func isSpace(r rune) bool {
	return r == ' ' || r == '\t'
}

func isNewline(r rune) bool {
	return r == '\r' || r == '\n'
}

func isValidMessageRole(role string) bool {
	return role == "system" || role == "user" || role == "assistant"
}

func isValidCommand(cmd string) bool {
	switch strings.ToLower(cmd) {
	case "from", "license", "template", "system", "adapter", "draft", "renderer", "parser", "parameter", "message", "requires", "capability":
		return true
	default:
		return false
	}
}

func expandPathImpl(path, relativeDir string, currentUserFunc func() (*user.User, error), lookupUserFunc func(string) (*user.User, error)) (string, error) {
	if filepath.IsAbs(path) || strings.HasPrefix(path, "\\") || strings.HasPrefix(path, "/") {
		return filepath.Abs(path)
	} else if strings.HasPrefix(path, "~") {
		path = filepath.ToSlash(path)
		var homeDir string

		if path == "~" || strings.HasPrefix(path, "~/") {
			// Current user's home directory
			currentUser, err := currentUserFunc()
			if err != nil {
				return "", fmt.Errorf("failed to get current user: %w", err)
			}
			homeDir = currentUser.HomeDir
			path = strings.TrimPrefix(path, "~")
		} else {
			// Specific user's home directory
			parts := strings.SplitN(path[1:], "/", 2)
			userInfo, err := lookupUserFunc(parts[0])
			if err != nil {
				return "", fmt.Errorf("failed to find user '%s': %w", parts[0], err)
			}
			homeDir = userInfo.HomeDir
			if len(parts) > 1 {
				path = "/" + parts[1]
			} else {
				path = ""
			}
		}

		path = filepath.Join(homeDir, path)
	} else {
		path = filepath.Join(relativeDir, path)
	}

	return filepath.Abs(path)
}

func expandPath(path, relativeDir string) (string, error) {
	if strings.TrimSpace(path) == "" {
		return "", errEmptySource
	}
	return expandPathImpl(path, relativeDir, user.Current, user.Lookup)
}
