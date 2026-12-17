package server

import (
	"context"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/bitcos"
	"github.com/ollama/ollama/types/model"
)

func TestBitcosSelection(t *testing.T) {
	for name, want := range map[string]bool{
		"huggingface.co/" + bitcos.Repository + ":bitcos-v1":               true,
		"hf.co/" + strings.ToLower(bitcos.Repository):                      true,
		"hf.co/" + bitcos.Repository + ":q4_k_m":                           false,
		bitcos.Repository + ":bitcos-v1":                                   false,
		"hf.co/other/Qwen4-35B-Bitcos-Ternary-Hybrid-Uncensored:bitcos-v1": false,
	} {
		if isBitcos(model.ParseName(name)) != want {
			t.Errorf("name %s", name)
		}
	}
	for _, f := range bitcos.Files() {
		if got := bitcosURL(f.Path).String(); got != "https://huggingface.co/"+bitcos.Repository+"/resolve/"+bitcos.Revision+"/"+f.Path {
			t.Fatal(got)
		}
	}
}

func TestBitcosRequiresVocabularyBeforeTransfer(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	err := PullModel(context.Background(), "huggingface.co/"+bitcos.Repository+":bitcos-v1", "llamacpp", &registryOptions{}, func(api.ProgressResponse) { t.Fatal("download started") })
	if err == nil || !strings.Contains(err.Error(), "Q4_K_M") {
		t.Fatal(err)
	}
}
func TestBitcosConversionFailureDoesNotPublish(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	if digest, err := convertBitcos(context.Background(), nil, []byte("wrong"), func(api.ProgressResponse) {}); err == nil || digest != "" {
		t.Fatal(err, digest)
	}
}
