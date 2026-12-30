//go:build !linux && !windows

package imagegen

func openWanReference(size int64, keepView bool) wanReference { return wanReference{} }
