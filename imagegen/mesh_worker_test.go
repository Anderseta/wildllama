package imagegen

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"testing"
	"time"
)

func TestMeshWorkerProtocol(t *testing.T) {
	if os.Getenv("WILDLLAMA_MESH_TEST_HELPER") != "" {
		fmt.Println("other output")
		fmt.Println(`{"percent":22,"message":"step one"}`)
		if os.Getenv("WILDLLAMA_MESH_TEST_HELPER") == "cancel" {
			time.Sleep(20 * time.Second)
		}
		fmt.Println(`{"error":"invalid source"}`)
		os.Exit(1)
	}
	for _, mode := range []string{"cancel", "fail"} {
		ctx, cancel := context.WithTimeout(t.Context(), 6*time.Second)
		cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestMeshWorkerProtocol$")
		cmd.Env = append(os.Environ(), "WILDLLAMA_MESH_TEST_HELPER="+mode)
		var events []int
		err := runMeshCommand(ctx, cmd, func(event MeshProgress) {
			events = append(events, event.Percent)
			if mode == "cancel" {
				cancel()
			}
		})
		cancel()
		if len(events) != 1 || events[0] != 22 || err == nil || mode == "cancel" && !errors.Is(err, context.Canceled) || mode == "fail" && err.Error() != "invalid source" {
			t.Fatal(mode, events, err)
		}
	}
}
