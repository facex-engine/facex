package facex

import (
	"io"
	"os"
	"syscall"
)

// Let one complete input fit without waiting for the child to drain the pipe.
// Linux may deny resizing under per user limits. The stream still works as is.
func tuneInputPipe(w io.WriteCloser) {
	f, ok := w.(*os.File)
	if !ok {
		return
	}
	raw, err := f.SyscallConn()
	if err != nil {
		return
	}
	_ = raw.Control(func(fd uintptr) {
		size, _, errno := syscall.Syscall(syscall.SYS_FCNTL, fd, syscall.F_GETPIPE_SZ, 0)
		if errno == 0 && size < InputBytes {
			syscall.Syscall(syscall.SYS_FCNTL, fd, syscall.F_SETPIPE_SZ, InputBytes)
		}
	})
}
