//go:build !linux

package facex

import "io"

func tuneInputPipe(io.WriteCloser) {}
