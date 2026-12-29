package renderers

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"
)

// All optional publisher checks can use the same isolated interpreter,
// without installing packages globally or creating a venv in the repository.
func jinjaPython() string {
	if python := os.Getenv("JINJA_PYTHON"); python != "" {
		return python
	}
	dir, err := os.Getwd()
	if err != nil {
		return ""
	}
	for {
		python := filepath.Join(dir, ".venv", "bin", "python")
		if runtime.GOOS == "windows" {
			python = filepath.Join(dir, ".venv", "Scripts", "python.exe")
		}
		if info, err := os.Stat(python); err == nil && info.Mode().IsRegular() {
			return python
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

func transformersPythonCommand(t *testing.T, args ...string) *exec.Cmd {
	t.Helper()
	if python := jinjaPython(); python != "" {
		return exec.CommandContext(t.Context(), python, args...)
	}
	uvArgs := append([]string{"run", "--with", "transformers>=5,<6", "--with", "jinja2>=3.1,<4", "python"}, args...)
	return exec.CommandContext(t.Context(), "uv", uvArgs...)
}
