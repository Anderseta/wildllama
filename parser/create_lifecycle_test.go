package parser

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestCreateRequestStopsBeforeHashOnCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	m, err := ParseFile(strings.NewReader("FROM base\nDRAFT missing.gguf"))
	require.NoError(t, err)
	req, err := m.CreateRequestContext(ctx, t.TempDir())
	require.Nil(t, req)
	require.ErrorIs(t, err, context.Canceled)
	_, err = digestForFile(ctx, filepath.Join(t.TempDir(), "missing"))
	require.ErrorIs(t, err, context.Canceled)
	_, err = digestForFile(t.Context(), t.TempDir())
	require.ErrorContains(t, err, "not a regular file")
}

func TestCreateRequestRejectsAmbiguousSource(t *testing.T) {
	dir := t.TempDir()
	for _, f := range []string{"a.gguf", "b.gguf"} {
		require.NoError(t, os.WriteFile(filepath.Join(dir, f), []byte(f), 0600))
	}
	for _, input := range []string{"FROM first\nFROM second", "FROM first\nFROM a.gguf", "FROM a.gguf\nFROM second", "FROM first\nADAPTER a.gguf\nADAPTER b.gguf"} {
		m, err := ParseFile(strings.NewReader(input))
		require.NoError(t, err)
		req, err := m.CreateRequest(dir)
		if err == nil || req != nil {
			t.Errorf("silently accepted %q", input)
		}
	}
}
