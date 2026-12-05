package facex

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"
)

func newDrainHelper(t *testing.T, waiting int, drain time.Duration) (*EmbedPool, string) {
	t.Helper()
	t.Setenv("FACEX_POOL_TEST_CHILD", "1")
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	p, err := NewEmbedPoolWithDrain(Config{Exe: exe, Workdir: dir}, 1, waiting, drain)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(p.Close)
	return p, dir
}

func holdReply(t *testing.T, p *EmbedPool, dir string, code float32) []float32 {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	src := poolInput(code)
	dst := make([]float32, OutputSize)
	done := make(chan error, 1)
	go func() { done <- p.EmbedInto(ctx, src, dst) }()
	waitPool(t, func() bool { _, err := os.Stat(filepath.Join(dir, "partial")); return err == nil })
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("cancellation waited for a blocked reply")
	}
	for i := range src {
		src[i] = 17
	}
	for i := range dst {
		dst[i] = 23
	}
	return dst
}

func TestDrainOwnsBuffersAndCapacity(t *testing.T) {
	for _, code := range []float32{-5, -6, -7} {
		t.Run(fmt.Sprint(code), func(t *testing.T) {
			p, dir := newDrainHelper(t, 0, time.Minute)
			original := <-p.slots
			p.slots <- original
			dst := holdReply(t, p, dir, code)
			if n, limit := p.Load(); n != 1 || limit != 1 {
				t.Fatalf("lost admission while draining: %d/%d", n, limit)
			}
			if _, err := p.Embed(context.Background(), poolInput(2)); !errors.Is(err, ErrPoolBusy) {
				t.Fatalf("overflow: %v", err)
			}
			if err := os.WriteFile(filepath.Join(dir, "release"), nil, 0600); err != nil {
				t.Fatal(err)
			}
			waitPool(t, func() bool { n, _ := p.Load(); return n == 0 && len(p.slots) == 1 })
			x := poolInput(41)
			y, err := p.Embed(context.Background(), x)
			if err != nil || !slices.Equal(y, x[:OutputSize]) {
				t.Fatal("reply crossed requests", err)
			}
			for _, v := range dst {
				if v != 23 {
					t.Fatal("write to returned buffer")
				}
			}
			worker := <-p.slots
			p.slots <- worker
			if (worker == original) != (code == -5) {
				t.Fatal("incorrect worker reuse")
			}
		})
	}
}

func TestDrainExpiryAndShutdown(t *testing.T) {
	if _, err := NewEmbedPoolWithDrain(Config{}, 1, 0, -1); err == nil {
		t.Fatal("negative drain accepted")
	}
	for _, shutdown := range []bool{false, true} {
		t.Run(fmt.Sprint(shutdown), func(t *testing.T) {
			grace := 20 * time.Millisecond
			if shutdown {
				grace = time.Minute
			}
			p, dir := newDrainHelper(t, 1, grace)
			original := <-p.slots
			p.slots <- original
			holdReply(t, p, dir, -1)
			if shutdown {
				waiting := make(chan error, 1)
				go func() { _, err := p.Embed(context.Background(), poolInput(9)); waiting <- err }()
				waitPool(t, func() bool { n, _ := p.Load(); return n == 2 })
				var wg sync.WaitGroup
				for i := 0; i < 8; i++ {
					wg.Add(1)
					go func() { defer wg.Done(); p.Close() }()
				}
				done := make(chan struct{})
				go func() { wg.Wait(); close(done) }()
				select {
				case <-done:
				case <-time.After(5 * time.Second):
					t.Fatal("shutdown waited for the drain timer")
				}
				if err := <-waiting; !errors.Is(err, ErrPoolClosed) {
					t.Fatal(err)
				}
			} else {
				ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
				defer cancel()
				v, err := p.Embed(ctx, poolInput(9))
				if err != nil || v[0] != 9 {
					t.Fatal("replacement failed", err)
				}
				worker := <-p.slots
				p.slots <- worker
				if worker == original {
					t.Fatal("reused a stalled worker")
				}
			}
			if n, _ := p.Load(); n != 0 {
				t.Fatal("permit leak")
			}
		})
	}
}
