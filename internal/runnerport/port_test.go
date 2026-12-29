package runnerport

import (
	"net"
	"os/exec"
	"path/filepath"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestConcurrentRunnerPortSelection(t *testing.T) {
	type result struct {
		p   *Reservation
		err error
	}
	const n = 12
	results := make(chan result, n)
	var wg sync.WaitGroup
	for range n {
		wg.Go(func() {
			p, err := Reserve()
			results <- result{p, err}
		})
	}
	wg.Wait()
	close(results)
	seen := make(map[int]bool)
	for item := range results {
		require.NoError(t, item.err)
		p := item.p
		t.Cleanup(p.Release)
		addr := p.listener.Addr().(*net.TCPAddr)
		require.Equal(t, "127.0.0.1", addr.IP.String())
		require.NotZero(t, p.Number())
		require.False(t, seen[p.Number()])
		seen[p.Number()] = true
	}
}

func TestRunnerPortHandoffLifecycle(t *testing.T) {
	p, err := Reserve()
	require.NoError(t, err)
	defer p.Release()
	addr := p.listener.Addr().(*net.TCPAddr)
	cmd := exec.Command(filepath.Join(t.TempDir(), "absent-runner"))
	require.Error(t, p.Start(cmd))
	l, err := net.ListenTCP("tcp4", addr)
	require.NoError(t, err)
	defer l.Close()
	_, claimed := claims.Load(p.Number())
	require.True(t, claimed)
	p.Release()
	_, claimed = claims.Load(p.Number())
	require.False(t, claimed)
}
