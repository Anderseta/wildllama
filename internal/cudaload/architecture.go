package cudaload

import (
	"strconv"
	"strings"
)

// HasNativeTarget requires an explicit cubin for an alternate package.
// An older PTX target alone cannot guarantee that optional kernels exist.
func HasNativeTarget(targets string, major, minor int) bool {
	if major <= 0 || minor < 0 || minor > 9 {
		return false
	}
	target := strconv.Itoa(major*10 + minor)
	for _, value := range strings.Split(targets, ";") {
		sm := strings.TrimSuffix(strings.TrimSpace(value), "-real")
		if sm == target || sm == target+"a" {
			return true
		}
	}
	return false
}

// ArchitectureCompatible reads a CMAKE_CUDA_ARCHITECTURES receipt. A bare
// numeric target normally includes PTX. Architecture-specific targets (e.g.
// 120a) require an exact match. Unknown packaging must not be interpreted as
// either a verified alternate build or a definitive reason to disable CUDA.
func ArchitectureCompatible(targets string, major, minor int) (supported, known bool) {
	if major <= 0 || minor < 0 || minor > 9 {
		return false, false
	}
	unknown := false
	for _, field := range strings.Split(targets, ";") {
		field = strings.TrimSpace(field)
		if field == "" {
			continue
		}
		target, mode, _ := strings.Cut(field, "-")
		if mode != "" && mode != "real" && mode != "virtual" {
			unknown = true
			continue
		}
		arch := strings.TrimSuffix(target, "a")
		n, err := strconv.ParseUint(arch, 10, 16)
		if err != nil || n < 10 {
			unknown = true
			continue
		}
		known = true
		maj, min := int(n)/10, int(n)%10
		if maj == major && min == minor {
			return true, true
		}
		if target != arch {
			continue
		}
		// Ordinary cubins can run on later minor revisions in the same
		// family. A virtual target can also be compiled on a later family.
		if major == maj && minor > min || major > maj && mode != "real" {
			return true, true
		}
	}
	return false, known && !unknown
}
