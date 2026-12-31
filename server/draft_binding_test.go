package server

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func TestResidentDrafterDoesNotBecomeManifestDefault(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_MODELS", root)
	digest := strings.Repeat("3", 64)
	dir := filepath.Join(root, "drafts", "bindings", digest)
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "draft-dflash.gguf")
	if err := os.WriteFile(path, []byte("draft"), 0600); err != nil {
		t.Fatal(err)
	}
	base := &Model{Name: "qwen-profile", ModelPath: filepath.Join(root, "blobs", "sha256-"+digest), DraftPath: "original.gguf", DraftShardPaths: []string{"second-shard.gguf"}}
	opts := api.DefaultOptions()
	opts.SpeculativeType = "draft-dflash"
	bound, err := resolveProfileDrafter(base, opts)
	if err != nil || bound.DraftPath != path {
		t.Fatal("missing DFlash binding", err)
	}
	r := withModel(&runnerRef{Options: &opts, llama: &kvTestRunner{}, contextShift: true}, bound)
	s := InitScheduler(t.Context())
	s.loaded[base.ModelPath] = r
	s.publishLoadedSnapshotLocked()
	loaded := s.loadedModelsForName(model.ParseName(base.Name), "")
	if len(loaded) != 1 || loaded[0] != base {
		t.Error("profile draft leaked into warm manifest lookup")
	}
	for _, mode := range []string{"auto", "none", "draft-mtp", "ngram-simple"} {
		other := opts
		other.SpeculativeType = mode
		resolved, err := resolveProfileDrafter(bound, other)
		if err != nil || resolved != base || len(resolved.DraftShardPaths) != 1 {
			t.Errorf("mode %s inherited the previous sidecar: %s (%v)", mode, resolved.DraftPath, err)
		}
	}
	same, err := resolveProfileDrafter(bound, opts)
	pending := &LlmRequest{model: bound, opts: opts}
	if err := pending.checkStartupSidecars(); err != nil {
		t.Fatal(err)
	}
	if err != nil || !r.matchesRequestLocked(&LlmRequest{model: same, opts: opts}) {
		t.Fatal("unchanged binding should be reused", err)
	}
	initial := llamaServerConfigForModel(bound).DraftRevision
	if initial == "" || (!bound.profileDraft.volatile && initial != llamaServerConfigForModel(same).DraftRevision) ||
		!sameProfileDraft(modelAffinity(pending).profileDraft, same.profileDraft) {
		t.Fatal("unchanged sidecar lost its revision")
	}
	replacement := filepath.Join(dir, "replacement")
	if err := os.WriteFile(replacement, []byte("other"), 0600); err != nil {
		t.Fatal(err)
	}
	mtime := bound.profileDraft.file.ModTime()
	if err := os.Chtimes(replacement, mtime, mtime); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, path); err != nil {
		t.Fatal(err)
	}
	replaced, err := resolveProfileDrafter(bound, opts)
	if err != nil {
		t.Fatal(err)
	}
	if r.matchesRequestLocked(&LlmRequest{model: replaced, opts: opts}) || pending.checkStartupSidecars() == nil {
		t.Fatal("reused a replaced sidecar with the same length and mtime")
	}
	if llamaServerConfigForModel(replaced).DraftRevision == initial {
		t.Error("placement and checkpoint keys retained the previous sidecar revision")
	}
	pending.model = replaced
	r.model.Store(replaced)
	if err := os.WriteFile(path, []byte("updated-sidecar"), 0600); err != nil {
		t.Fatal(err)
	}
	changed, err := resolveProfileDrafter(bound, opts)
	if pending.checkStartupSidecars() == nil {
		t.Error("published a runner after its draft was replaced during startup")
	}
	if err != nil || r.matchesRequestLocked(&LlmRequest{model: changed, opts: opts}) {
		t.Error("reused weights after draft was updated in place", err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	removed, err := resolveProfileDrafter(bound, opts)
	if err != nil || removed != base {
		t.Error("removed binding remained active", err)
	}
}

func TestSpeculativeProfilesResolveConcurrentRequestsIndependently(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_MODELS", root)
	target := strings.Repeat("1", 64)
	base := &Model{ModelPath: filepath.Join(root, "blobs", "sha256-"+target), DraftPath: "original"}
	dir := filepath.Join(root, "drafts", "bindings", target)
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	for _, mode := range []string{"draft-dflash", "draft-mtp"} {
		if err := os.WriteFile(filepath.Join(dir, mode+".gguf"), []byte("fixture"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	opts := api.DefaultOptions()
	var group sync.WaitGroup
	for _, mode := range []string{"draft-dflash", "draft-mtp"} {
		group.Go(func() {
			opt := opts
			opt.SpeculativeType = mode
			got, err := resolveProfileDrafter(base, opt)
			if err != nil || got == base || got.DraftPath != filepath.Join(dir, mode+".gguf") {
				t.Errorf("unexpected %s binding: %+v %v", mode, got, err)
				return
			}
			runner := &runnerRef{Options: &opt, llama: &kvTestRunner{}}
			runner.model.Store(got)
			other := *got
			other.DraftPath = "another sidecar"
			if runner.matchesRequestLocked(&LlmRequest{model: &other, opts: opt}) {
				t.Error("runner with different draft was reusable")
			}
		})
	}
	group.Wait()
	if base.DraftPath != "original" {
		t.Fatal("shared manifest mutated")
	}
	opts.SpeculativeType = "draft-dflash"
	other := &Model{ModelPath: filepath.Join(root, "blobs", "sha256-"+strings.Repeat("2", 64))}
	for _, m := range []*Model{other, {ModelPath: base.ModelPath, ModelShardPaths: []string{"shard2"}}} {
		if got, err := resolveProfileDrafter(m, opts); err != nil || got != m {
			t.Fatalf("unrelated model selected a draft: %+v %v", got, err)
		}
	}
	opts.SpeculativeType = "../draft-dflash"
	if got, err := resolveProfileDrafter(base, opts); err != nil || got != base {
		t.Fatal("accepted a path as a draft mode")
	}
}
