package manifest

import (
	"strings"
	"testing"
)

func TestConfigLayerRequiresSingleDocument(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	for _, tail := range []string{"", "  \r\n", "{}", "null", "file interrupted", "  {"} {
		c, err := NewLayer(strings.NewReader(`{"model_format":"gguf"}`+tail), MediaTypeImageConfig)
		if err != nil {
			t.Fatal(err)
		}
		got, err := readConfigV2(c.Digest)
		if strings.TrimSpace(tail) == "" {
			if err != nil || got.ModelFormat != "gguf" {
				t.Fatalf("valid config with %q suffix: %v, %v", tail, got, err)
			}
		} else if err == nil {
			t.Fatalf("accepted suffix %q", tail)
		}
	}
}
