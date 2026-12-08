package server

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/ollama/ollama/api"
)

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
