package imagegen

import "github.com/ollama/ollama/internal/pathresolve"

// ResolveMediaPath resolves existing files and directories, including junctions.
func ResolveMediaPath(path string) (string, error) {
	return pathresolve.Existing(path)
}
