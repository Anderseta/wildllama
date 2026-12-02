package discover

import (
	"strings"
	"testing"
	"testing/fstest"
)

func TestLinuxMemoryHost(t *testing.T) {
	const info = "MemTotal: 16 kB\nMemFree: 1 kB\nBuffers: 2 kB\nCached: 3 kB\nSwapFree: 4 kB\n"
	for _, tt := range []struct {
		name, extra string
		want        uint64
	}{
		{"available", "MemAvailable: 8 kB\n", 8},
		{"exhausted", "MemAvailable: 0 kB\n", 0},
		{"older kernel", "", 6},
	} {
		t.Run(tt.name, func(t *testing.T) {
			mem, err := linuxMemory(fstest.MapFS{"proc/meminfo": {Data: []byte(info + tt.extra)}})
			if err != nil || mem.TotalMemory != 16*1024 || mem.FreeMemory != tt.want*1024 || mem.FreeSwap != 4*1024 {
				t.Fatalf("linuxMemory = %+v, %v", mem, err)
			}
		})
	}
}

func TestLinuxMemoryCgroupV2(t *testing.T) {
	const mountInfo = "11 1 0:8 /tenant /cg\\040memory rw - cgroup2 cgroup rw\n"
	const host = "MemTotal: 16 kB\nMemAvailable: 8 kB\nSwapFree: 4 kB\n"
	for _, tt := range []struct {
		name   string
		leaf   string // RAM max/current, swap max/current
		parent string
		want   memInfo
	}{
		{"unlimited preserves host", "max 3000 max 900", "max 6000 max 1200", memInfo{TotalMemory: 16384, FreeMemory: 8192, FreeSwap: 4096}},
		{"host has less than group", "24000 5000 18000 10", "", memInfo{TotalMemory: 16384, FreeMemory: 8192, FreeSwap: 4096}},
		{"finite ancestor includes siblings", "7000 100 2800 600", "9000 8700 4000 3900", memInfo{TotalMemory: 7000, FreeMemory: 300, FreeSwap: 100}},
		{"usage exceeds limit", "1000 1200 250 400", "", memInfo{TotalMemory: 1000, FreeMemory: 0, FreeSwap: 0}},
		{"inherited RAM and disabled swap", "max 10 0 0", "8000 7650 max 20", memInfo{TotalMemory: 8000, FreeMemory: 350, FreeSwap: 0}},
		{"missing counters retain finite ceilings", "1000 - 500 -", "", memInfo{TotalMemory: 1000, FreeMemory: 1000, FreeSwap: 500}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			files := fstest.MapFS{
				"proc/meminfo":        {Data: []byte(host)},
				"proc/self/cgroup":    {Data: []byte("2:cpu:/legacy\n0::/tenant/worker\n")},
				"proc/self/mountinfo": {Data: []byte(mountInfo + "12 1 0:8 /ten /wrong rw - cgroup2 cgroup rw\n")},
				"wrong/memory.max":    {Data: []byte("0")},
			}
			for dir, counters := range map[string]string{"cg memory/worker": tt.leaf, "cg memory": tt.parent} {
				for i, n := range strings.Fields(counters) {
					key := []string{"memory.max", "memory.current", "memory.swap.max", "memory.swap.current"}[i]
					if n != "-" {
						files[dir+"/"+key] = &fstest.MapFile{Data: []byte(n + "\n")}
					}
				}
			}
			got, err := linuxMemory(files)
			if err != nil || got != tt.want {
				t.Fatalf("linuxMemory = %+v, %v; want %+v", got, err, tt.want)
			}
		})
	}
}

func TestLinuxMemoryCgroupNamespaceRoot(t *testing.T) {
	files := fstest.MapFS{
		"proc/meminfo":                 {Data: []byte("MemTotal: 16 kB\nMemAvailable: 12 kB\nSwapFree: 4 kB\n")},
		"proc/self/cgroup":             {Data: []byte("0::/\n")},
		"proc/self/mountinfo":          {Data: []byte("34 21 0:5 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n")},
		"sys/fs/cgroup/memory.max":     {Data: []byte("9000\n")},
		"sys/fs/cgroup/memory.current": {Data: []byte("8999\n")},
		"sys/fs/memory.max":            {Data: []byte("0\n")},
	}
	got, err := linuxMemory(files)
	want := memInfo{TotalMemory: 9000, FreeMemory: 1, FreeSwap: 4096}
	if err != nil || got != want {
		t.Fatalf("linuxMemory = %+v, %v; want %+v", got, err, want)
	}
}

func TestLinuxMemoryCgroupOutsideNamespace(t *testing.T) {
	const unrelated = "1 0 0:8 /.. /others rw - cgroup2 cgroup rw\n"
	files := fstest.MapFS{
		"proc/meminfo":             {Data: []byte("MemTotal: 16 kB\nMemAvailable: 8 kB\n")},
		"proc/self/cgroup":         {Data: []byte("0::/../../worker\n")},
		"proc/self/mountinfo":      {Data: []byte(unrelated)},
		"others/memory.max":        {Data: []byte("0")},
		"cg/worker/memory.max":     {Data: []byte("1000")},
		"cg/worker/memory.current": {Data: []byte("100")},
	}
	got, err := linuxMemory(files)
	if err != nil || got.FreeMemory != 8192 {
		t.Fatalf("unreachable group: got %+v, %v", got, err)
	}
	files["proc/self/mountinfo"].Data = []byte(unrelated + "2 0 0:8 /../.. /cg rw - cgroup2 cgroup rw\n")
	got, err = linuxMemory(files)
	if err != nil || got.FreeMemory != 900 {
		t.Fatalf("visible group: got %+v, %v", got, err)
	}
}
