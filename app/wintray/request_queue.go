//go:build windows

package wintray

import (
	"sync"
	"unsafe"

	"golang.org/x/sys/windows"
)

// PostMessage returns before dispatch. Keep the Go string here and put
// only a one-use identifier in the Windows message queue.
type uiRequests struct {
	mu     sync.Mutex
	next   uintptr
	paths  map[uintptr]string
	closed bool
}

func (q *uiRequests) add(path string) uintptr {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.closed {
		return 0
	}
	if q.paths == nil {
		q.paths = make(map[uintptr]string)
	}
	for {
		q.next++
		if _, used := q.paths[q.next]; !used && q.next != 0 {
			q.paths[q.next] = path
			return q.next
		}
	}
}

func (q *uiRequests) take(id uintptr) (string, bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	path, ok := q.paths[id]
	delete(q.paths, id)
	return path, ok
}

func (q *uiRequests) close() {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.closed = true
	q.paths = nil
}

const maxURLMessageBytes = 1 << 20

// WM_COPYDATA belongs to Windows and expires as soon as wndProc returns.
// Copy only our locally delivered URL message, rejecting incomplete buffers.
func copyURLMessage(lParam uintptr) (string, bool) {
	if lParam == 0 {
		return "", false
	}
	var msg COPYDATASTRUCT
	self := windows.CurrentProcess()
	if err := windows.ReadProcessMemory(self, lParam, (*byte)(unsafe.Pointer(&msg)), unsafe.Sizeof(msg), nil); err != nil ||
		msg.DwData != 1 || msg.LpData == 0 || msg.CbData == 0 || msg.CbData > maxURLMessageBytes {
		return "", false
	}
	data := make([]byte, msg.CbData)
	if err := windows.ReadProcessMemory(self, msg.LpData, &data[0], uintptr(len(data)), nil); err != nil {
		return "", false
	}
	return string(data), true
}
