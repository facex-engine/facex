package facex

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"
)

var (
	// ErrPoolBusy means all admitted work and waiting places are occupied.
	ErrPoolBusy = errors.New("facex: embedding pool busy")
	// ErrPoolClosed means pool shutdown has started.
	ErrPoolClosed = errors.New("facex: embedding pool closed")
)

// EmbedPool leases each binary stream to exactly one request at a time.
type EmbedPool struct {
	drain   time.Duration
	cfg     Config
	slots   chan *FaceX
	permits chan struct{}
	closed  chan struct{}
	once    sync.Once
}

// NewEmbedPool starts persistent worker processes and admits at most
// workers + maxWaiting calls. Use zero waiting places for immediate backpressure.
func NewEmbedPool(cfg Config, workers, maxWaiting int) (*EmbedPool, error) {
	return NewEmbedPoolWithDrain(cfg, workers, maxWaiting, 0)
}

// NewEmbedPoolWithDrain lets a canceled exchange finish privately for up to
// drain after the caller returns. Its slot and admission permit stay occupied.
// A complete valid reply is discarded and the process can serve another call.
// A timeout, protocol error or pool shutdown still stops the worker. Zero
// preserves immediate termination. Choose a bound appropriate for the model.
func NewEmbedPoolWithDrain(cfg Config, workers, maxWaiting int, drain time.Duration) (*EmbedPool, error) {
	if drain < 0 {
		return nil, errors.New("facex: negative drain duration")
	}
	if workers < 1 || maxWaiting < 0 || maxWaiting > math.MaxInt-workers {
		return nil, errors.New("facex: invalid embedding pool capacity")
	}
	p := &EmbedPool{
		drain:   drain,
		cfg:     cfg,
		slots:   make(chan *FaceX, workers),
		permits: make(chan struct{}, workers+maxWaiting),
		closed:  make(chan struct{}),
	}
	for i := 0; i < workers; i++ {
		fx, err := New(cfg)
		if err != nil {
			for j := 0; j < i; j++ {
				worker := <-p.slots
				stopWorker(worker)
				_ = worker.Close()
			}
			return nil, err
		}
		p.slots <- fx
	}
	return p, nil
}

// Close both descriptors to unblock either half of an in-flight exchange.
// The lease owner calls Wait through FaceX.Close after Embed has returned.
func stopWorker(fx *FaceX) {
	_ = fx.cmd.Process.Kill()
	_ = fx.stdin.Close()
	_ = fx.stdout.Close()
}

// Embed returns one independent embedding. Failed exchanges are never retried.
// A later request replaces any worker whose stream could not be recovered.
func (p *EmbedPool) Embed(ctx context.Context, input []float32) ([]float32, error) {
	return p.embed(ctx, input, nil)
}

// EmbedInto reuses dst. Read it only on success and keep it exclusive until return.
func (p *EmbedPool) EmbedInto(ctx context.Context, input, dst []float32) error {
	if len(dst) != OutputSize {
		return fmt.Errorf("facex: expected %d output floats", OutputSize)
	}
	_, err := p.embed(ctx, input, dst)
	return err
}

// Load includes waiting calls and any canceled exchanges still being drained.
// The snapshot is intended for monitoring. Use ErrPoolBusy for admission decisions.
func (p *EmbedPool) Load() (admitted, limit int) {
	return len(p.permits), cap(p.permits)
}

func (p *EmbedPool) embed(ctx context.Context, input, dst []float32) ([]float32, error) {
	if ctx == nil || len(input) != InputSize {
		return nil, fmt.Errorf("facex: expected a context and %d input floats", InputSize)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	select {
	case <-p.closed:
		return nil, ErrPoolClosed
	default:
	}
	select {
	case p.permits <- struct{}{}:
	default:
		return nil, ErrPoolBusy
	}
	var fx *FaceX
	leased, handedOff := false, false
	defer func() {
		if !handedOff {
			if leased {
				p.slots <- fx
			}
			<-p.permits
		}
	}()
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-p.closed:
		return nil, ErrPoolClosed
	case fx = <-p.slots:
		leased = true
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	select {
	case <-p.closed:
		return nil, ErrPoolClosed
	default:
	}
	if fx == nil {
		var err error
		fx, err = New(p.cfg)
		if err != nil {
			return nil, err
		}
	}

	if err := fx.pack(input); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if fx.poolDone == nil {
		fx.poolDone = make(chan error, 1)
	}
	go func(worker *FaceX) { worker.poolDone <- worker.exchange() }(fx)
	var failure error
	running := true
	select {
	case failure = <-fx.poolDone:
		running = false
		if failure == nil {
			return fx.publish(dst), nil
		}
	case <-ctx.Done():
		failure = ctx.Err()
		if p.drain > 0 {
			handedOff = true
			go p.drainCanceled(fx)
			return nil, failure
		}
	case <-p.closed:
		failure = ErrPoolClosed
	}
	discardWorker(fx, running)
	fx = nil
	return nil, failure
}

func discardWorker(fx *FaceX, running bool) {
	stopWorker(fx)
	if running {
		<-fx.poolDone
	}
	_ = fx.Close()
}

// Only a complete reply restores the stream boundary. A stopped process must
// finish its exchange before Close reaps it or a new request takes the slot.
func (p *EmbedPool) drainCanceled(fx *FaceX) {
	timer := time.NewTimer(p.drain)
	defer timer.Stop()
	running, reusable := true, false
	select {
	case err := <-fx.poolDone:
		running, reusable = false, err == nil
	case <-timer.C:
	case <-p.closed:
	}
	if !reusable {
		discardWorker(fx, running)
		fx = nil
	}
	<-p.permits
	p.slots <- fx
}

// Close interrupts active requests, wakes waiters and reaps every subprocess.
// Multiple callers can close the pool concurrently.
func (p *EmbedPool) Close() {
	p.once.Do(func() {
		close(p.closed)
		for i := 0; i < cap(p.slots); i++ {
			if fx := <-p.slots; fx != nil {
				stopWorker(fx)
				_ = fx.Close()
			}
		}
	})
}
