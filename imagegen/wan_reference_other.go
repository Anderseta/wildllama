//go:build !linux && !windows

package imagegen

func openWanReference(size int64) wanReference { return wanReference{} }
