//go:build !amd64 || !cgo || purego

package imagegen

// The Go projection handles the entire strip on portable builds.
func projectVideoBlocks(_ []byte, _ []byte, _ int) int { return 0 }
