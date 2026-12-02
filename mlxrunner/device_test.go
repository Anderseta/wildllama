package mlxrunner

import (
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

func TestMLXGPUPlacement(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	t.Setenv("CUDA_VISIBLE_DEVICES", "4,2")
	const gib = 1 << 30
	devices := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "Vulkan", ID: "0"}, FreeMemory: 8 * gib},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}, FreeMemory: gib},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "1"}, FreeMemory: 8 * gib},
	}
	for _, goos := range []string{"windows", "linux"} {
		gpu, err := selectMLXGPU(goos, devices, ml.SystemInfo{}, 2*gib, true)
		if err != nil || gpu == nil || gpu.DeviceID != devices[2].DeviceID {
			t.Fatalf("%s selected %v: %v", goos, gpu, err)
		}
		if filter := ml.GetDevicesEnv([]ml.DeviceInfo{*gpu})["CUDA_VISIBLE_DEVICES"]; filter != "2" {
			t.Fatalf("legacy CUDA ordinal selected physical device %q", filter)
		}
		if devices[2].FilterID != "" {
			t.Fatal("placement modified shared discovery results")
		}
	}
	devices[2].FilterID = "GPU-abc"
	gpu, err := selectMLXGPU("linux", devices, ml.SystemInfo{}, 2*gib, false)
	if err != nil || gpu == nil || gpu.FilterID != "GPU-abc" {
		t.Fatalf("physical filter was remapped: %v, %v", gpu, err)
	}
	if _, err := selectMLXGPU("windows", devices, ml.SystemInfo{}, 9*gib, true); !errors.Is(err, llm.ErrLoadRequiredFull) {
		t.Fatalf("full load: %v", err)
	}
	if gpu, err := selectMLXGPU("linux", devices[:1], ml.SystemInfo{}, 2*gib, true); err != nil || gpu != nil {
		t.Fatalf("unsupported backend got an MLX assignment: %v, %v", gpu, err)
	}
	metal := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "Metal", ID: "1"}, Integrated: true, FreeMemory: 8 * gib},
		{DeviceID: ml.DeviceID{Library: "Metal", ID: "0"}, Integrated: true, FreeMemory: 8 * gib},
	}
	gpu, err = selectMLXGPU("darwin", append(devices, metal...), ml.SystemInfo{}, 2*gib, false)
	if err != nil || gpu == nil || gpu.DeviceID != metal[1].DeviceID {
		t.Fatalf("default Metal device: got %v, %v", gpu, err)
	}
	if _, err := selectMLXGPU("darwin", metal, ml.SystemInfo{FreeMemory: gib}, 2*gib, true); !errors.Is(err, llm.ErrLoadRequiredFull) {
		t.Fatalf("ignored integrated memory budget: %v", err)
	}
}

func TestMLXMemoryChargedOnlyToActualDevice(t *testing.T) {
	gpu := ml.DeviceID{Library: "CUDA", ID: "0"}
	for _, tc := range []struct {
		name, device                         string
		discovered, forceCPU                 bool
		bytes, wantTotal, wantVRAM, wantCard uint64
	}{
		{"selected GPU", "gpu", true, false, 80, 80, 80, 80},
		{"CPU fallback", "cpu", true, false, 42, 42, 0, 0},
		{"CPU allocator without metrics", "cpu", true, false, 0, 60, 0, 0},
		{"GPU without discovery", "gpu", false, false, 80, 80, 80, 0},
		{"older runner", "", true, false, 80, 80, 80, 80},
		{"explicit CPU", "", false, true, 60, 60, 0, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				json.NewEncoder(w).Encode(statusResponse{Device: tc.device, Memory: tc.bytes})
			}))
			defer srv.Close()
			c := &Client{client: srv.Client(), port: srv.Listener.Addr().(*net.TCPAddr).Port, tensorBytes: 60, cpuOnly: tc.forceCPU, done: make(chan struct{})}
			if tc.discovered {
				c.selectedGPU.Store(&gpu)
			}
			if c.VRAMByGPU(ml.DeviceID{Library: "Metal", ID: "0"}) != 0 || c.VRAMByGPU(ml.DeviceID{Library: "CUDA", ID: "1"}) != 0 || calls.Load() != 0 {
				t.Fatal("queried the runner or charged an unrelated device")
			}
			total, vram := c.MemorySize()
			if card := c.VRAMByGPU(gpu); total != tc.wantTotal || vram != tc.wantVRAM || card != tc.wantCard {
				t.Fatalf("got total=%d VRAM=%d per-card=%d", total, vram, card)
			}
			c.MemorySize()
			if calls.Load() != 1 {
				t.Fatalf("memory queries issued %d status requests", calls.Load())
			}
			close(c.done)
			if total, vram := c.MemorySize(); total != 0 || vram != 0 || c.VRAMByGPU(gpu) != 0 || calls.Load() != 1 {
				t.Fatal("an exited runner retained allocations or polled a released port")
			}
		})
	}
}
