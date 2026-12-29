package server

import (
	"context"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/ollama/ollama/ml"
	"github.com/stretchr/testify/require"
)

func TestMiniMaxDeviceProbeIsLazyAndLocalToAdmission(t *testing.T) {
	calls := 0
	service := &imageService{gpuInventory: func(context.Context) []ml.DeviceInfo {
		calls++
		if calls > 1 {
			return nil
		}
		return []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, Name: "CUDA0", ComputeMajor: 6, ComputeMinor: 1}}
	}}
	probe := service.deviceProbe(t.Context())
	require.Empty(t, imageCUDAIncompatibility(probe, imagegen.RunnerStatus{}))
	require.Zero(t, calls)
	_, ok := probe()
	require.True(t, ok)
	compiled := imagegen.RunnerStatus{CUDAArchitectures: "61;120a"}
	require.Empty(t, imageCUDAIncompatibility(probe, compiled))
	require.Equal(t, 1, calls)
	require.NotEmpty(t, imageCUDAIncompatibility(service.deviceProbe(t.Context()), compiled))
	require.Equal(t, 2, calls)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, ok = service.deviceProbe(ctx)()
	require.False(t, ok)
	require.Equal(t, 2, calls)
	require.Equal(t, context.Canceled.Error(), mediaStatus(ctx, nil).Error)
}
