//go:build windows

package imagegen

import (
	"io"
	"os"
	"os/exec"
	"runtime"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

func prepareCommand(cmd *exec.Cmd) { cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true} }

// The scanner exclusively owns this synchronous os.Open handle. Windows
// supports an explicit offset even on synchronous reads, but os.File.ReadAt
// also saves and restores the file position for every packet. The next
// operation uses an explicit offset too, so neither seek is needed.
type videoScanReader struct{ file *os.File }

func (r videoScanReader) ReadAt(p []byte, offset int64) (int, error) {
	var done uint32
	at := windows.Overlapped{Offset: uint32(offset), OffsetHigh: uint32(offset >> 32)}
	err := windows.ReadFile(windows.Handle(r.file.Fd()), p, &done, &at)
	runtime.KeepAlive(r.file)
	if err != nil || int(done) != len(p) {
		// Leave short reads and filesystem-specific errors to the standard path.
		return r.file.ReadAt(p, offset)
	}
	return int(done), nil
}

// Deny writes and renames while the native loader or recovery code may
// reopen the path. Decline redirected paths and files with active writers.
func pinRunnerFile(path string) *os.File {
	real, err := ResolveMediaPath(path)
	if err != nil || !sameComponentPath(real, path) {
		return nil
	}
	name, err := windows.UTF16PtrFromString(real)
	if err != nil {
		return nil
	}
	handle, err := windows.CreateFile(name, windows.GENERIC_READ, windows.FILE_SHARE_READ, nil,
		windows.OPEN_EXISTING, windows.FILE_ATTRIBUTE_NORMAL, 0)
	if err != nil {
		return nil
	}
	return os.NewFile(uintptr(handle), path)
}

type childJob struct {
	mu     sync.Mutex
	handle windows.Handle
}

func (j *childJob) Close() error {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.handle == 0 {
		return nil
	}
	err := windows.CloseHandle(j.handle)
	j.handle = 0
	return err
}
func attachChild(cmd *exec.Cmd) (io.Closer, error) {
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return nil, err
	}
	limits := windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION{}
	limits.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	if _, err = windows.SetInformationJobObject(job, windows.JobObjectExtendedLimitInformation, uintptr(unsafe.Pointer(&limits)), uint32(unsafe.Sizeof(limits))); err != nil {
		windows.CloseHandle(job)
		return nil, err
	}
	process, err := windows.OpenProcess(windows.PROCESS_SET_QUOTA|windows.PROCESS_TERMINATE, false, uint32(cmd.Process.Pid))
	if err != nil {
		windows.CloseHandle(job)
		return nil, err
	}
	defer windows.CloseHandle(process)
	if err = windows.AssignProcessToJobObject(job, process); err != nil {
		windows.CloseHandle(job)
		return nil, err
	}
	return &childJob{handle: job}, nil
}
