package discover

import (
	"fmt"
	"io/fs"
	"path"
	"strconv"
	"strings"

	"github.com/ollama/ollama/format"
)

func linuxMemory(root fs.FS) (memInfo, error) {
	data, err := fs.ReadFile(root, "proc/meminfo")
	if err != nil {
		return memInfo{}, err
	}

	var mem memInfo
	var fallback uint64
	var haveAvailable bool
	for line := range strings.SplitSeq(string(data), "\n") {
		key, value, _ := strings.Cut(line, ":")
		var dst *uint64
		switch key {
		case "MemTotal":
			dst = &mem.TotalMemory
		case "MemAvailable":
			dst, haveAvailable = &mem.FreeMemory, true
		case "SwapFree":
			dst = &mem.FreeSwap
		case "MemFree", "Buffers", "Cached":
			dst = &fallback
		default:
			continue
		}
		raw := strings.TrimSuffix(strings.TrimSpace(value), "kB")
		kib, err := strconv.ParseUint(strings.TrimSpace(raw), 10, 64)
		if err != nil {
			return memInfo{}, fmt.Errorf("reading /proc/meminfo %s: %w", key, err)
		}
		*dst += kib * format.KibiByte
	}
	if !haveAvailable {
		mem.FreeMemory = fallback
	}
	mem.FreeMemory = min(mem.TotalMemory, mem.FreeMemory)
	return cgroupMemory(root, mem), nil
}

// The current group and its ancestors share each ancestor's budget. Resolve
// the caller's membership even on hosts with a bind-mounted cgroup subtree.
func cgroupMemory(root fs.FS, mem memInfo) memInfo {
	cgroups, err := fs.ReadFile(root, "proc/self/cgroup")
	if err != nil {
		return mem
	}
	var group string
	for line := range strings.SplitSeq(string(cgroups), "\n") {
		if value, ok := strings.CutPrefix(line, "0::"); ok {
			group = value
			break
		}
	}
	if !path.IsAbs(group) {
		return mem
	}
	mounts, err := fs.ReadFile(root, "proc/self/mountinfo")
	if err != nil {
		return mem
	}
	for line := range strings.SplitSeq(string(mounts), "\n") {
		before, after, _ := strings.Cut(line, " - ")
		if !strings.HasPrefix(after, "cgroup2 ") {
			continue
		}
		fields := strings.SplitN(before, " ", 6)
		if len(fields) < 5 {
			continue
		}
		mountRoot := mountPathEscapes.Replace(fields[3])
		mount := mountPathEscapes.Replace(fields[4])
		rel, ok := strings.CutPrefix(group, strings.TrimSuffix(mountRoot, "/")+"/")
		if group == mountRoot {
			rel = ""
		} else if !ok || !fs.ValidPath(rel) {
			// A namespace may report /../... for an external group. Only
			// use a mount that exposes it; another bind mount's root can
			// belong to a sibling. Hidden ancestors cannot be measured.
			continue
		}
		if !path.IsAbs(mount) {
			continue
		}
		mount = path.Join(".", strings.TrimPrefix(mount, "/"))
		for dir := path.Join(mount, rel); ; dir = path.Dir(dir) {
			if limit, free, ok := cgroupBudget(root, dir, "memory"); ok {
				mem.TotalMemory = min(mem.TotalMemory, limit)
				mem.FreeMemory = min(mem.FreeMemory, free)
			}
			if _, free, ok := cgroupBudget(root, dir, "memory.swap"); ok {
				mem.FreeSwap = min(mem.FreeSwap, free)
			}
			if dir == mount {
				break
			}
		}
	}
	return mem
}

// The kernel escapes whitespace and backslashes in mountinfo paths.
var mountPathEscapes = strings.NewReplacer(`\040`, " ", `\011`, "\t", `\012`, "\n", `\134`, "\\")

func cgroupBudget(root fs.FS, dir, resource string) (limit, free uint64, ok bool) {
	maximum, err := fs.ReadFile(root, path.Join(dir, resource+".max"))
	if err != nil {
		return 0, 0, false
	}
	value := strings.TrimSpace(string(maximum))
	if value == "max" {
		return 0, 0, false
	}
	limit, err = strconv.ParseUint(value, 10, 64)
	if err != nil {
		return 0, 0, false
	}
	usage, err := fs.ReadFile(root, path.Join(dir, resource+".current"))
	if err != nil {
		return limit, limit, true
	}
	used, err := strconv.ParseUint(strings.TrimSpace(string(usage)), 10, 64)
	if err != nil {
		return limit, limit, true
	}
	return limit, limit - min(limit, used), true
}
