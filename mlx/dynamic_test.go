package mlx

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestMLXVariantsTreatInstallationDirectoryLiterally(t *testing.T) {
	root := filepath.Join(t.TempDir(), "compilação [GPU] - 日本")
	for _, dir := range []string{"mlx_cuda_v8", "mlx_cuda_v12", "mlx_cuda_v13", "cuda_v13", "mlx_cuda_v13.old", "mlx_test"} {
		if err := os.MkdirAll(filepath.Join(root, dir), 0755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "mlx_cuda_v14"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	got := mlxVariantDirs(root, true)
	want := []string{filepath.Join(root, "mlx_cuda_v13"), filepath.Join(root, "mlx_cuda_v12"), filepath.Join(root, "mlx_cuda_v8")}
	if !slices.Equal(got, want) {
		t.Fatalf("variants: %v, want %v", got, want)
	}
}

func TestMLXBuildDirsWithSquareBrackets(t *testing.T) {
	root := t.TempDir()
	base := filepath.Join(root, "[lab]")
	if err := os.MkdirAll(base, 0755); err != nil {
		t.Fatal(err)
	}
	t.Chdir(base)
	build := filepath.Join(base, "build", "cpu", "lib", "ollama")
	if err := os.MkdirAll(build, 0755); err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(libOllamaRoots(), build) {
		t.Fatalf("missing build directory %s", build)
	}
}
