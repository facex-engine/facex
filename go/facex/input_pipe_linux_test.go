package facex

import (
	"os"
	"syscall"
	"testing"
)

func TestInputPipeCapacity(t *testing.T) {
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	fd := w.Fd()
	size := func() uintptr {
		n, _, e := syscall.Syscall(syscall.SYS_FCNTL, fd, syscall.F_GETPIPE_SZ, 0)
		if e != 0 {
			t.Skipf("pipe size unavailable: %v", e)
		}
		return n
	}
	before := size()
	tuneInputPipe(w)
	after := size()
	if after < before {
		t.Fatal("pipe shrank")
	}
	if after < InputBytes {
		if _, _, e := syscall.Syscall(syscall.SYS_FCNTL, fd, syscall.F_SETPIPE_SZ, InputBytes); e == 0 {
			t.Fatal("missed supported resize")
		}
	}
	if larger, _, e := syscall.Syscall(syscall.SYS_FCNTL, fd, syscall.F_SETPIPE_SZ, 2*InputBytes); e == 0 {
		tuneInputPipe(w)
		if size() != larger {
			t.Fatal("changed a larger pipe")
		}
	}
	if _, err := w.Write([]byte{7}); err != nil {
		t.Fatal(err)
	}
	var b [1]byte
	if _, err := r.Read(b[:]); err != nil || b[0] != 7 {
		t.Fatal("pipe unusable", err)
	}
	w.Close()
	tuneInputPipe(w)
}
