// Package runnerport reserves IPv4 loopback ports for native model runners.
package runnerport

import (
	"errors"
	"fmt"
	"net"
	"os/exec"
	"sync"
)

// Native children accept a port number, not an inherited socket. Keep a
// process-local claim during the unavoidable gap between Close and child bind.
// This prevents concurrent launches here from selecting the same port.
var claims sync.Map

type Reservation struct {
	listener *net.TCPListener
	number   int
}

func Reserve() (*Reservation, error) {
	for range 16 {
		l, err := net.ListenTCP("tcp4", &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1)})
		if err != nil {
			return nil, fmt.Errorf("reserve runner port: %w", err)
		}
		p := &Reservation{listener: l, number: l.Addr().(*net.TCPAddr).Port}
		if _, loaded := claims.LoadOrStore(p.number, p); !loaded {
			return p, nil
		}
		l.Close()
	}
	return nil, errors.New("could not reserve a distinct runner port")
}

func (p *Reservation) Number() int { return p.number }

// Start releases the OS socket immediately before launching the process.
// Call Release on launch failure or after the process exits.
func (p *Reservation) Start(cmd *exec.Cmd) error {
	if err := p.listener.Close(); err != nil {
		return fmt.Errorf("release runner socket: %w", err)
	}
	return cmd.Start()
}

func (p *Reservation) Release() {
	_ = p.listener.Close()
	claims.CompareAndDelete(p.number, p)
}
