package facex

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"sync"
	"testing"
	"time"
)

// BenchmarkNativePool includes the Go transport and native inference. Each
// worker has one caller. Warm the processes before measuring steady state.
func BenchmarkNativePool(b *testing.B) {
	cfg := Config{Exe: os.Getenv("FACEX_POOL_TEST_EXE"), Weights: os.Getenv("FACEX_POOL_TEST_WEIGHTS")}
	if cfg.Exe == "" || cfg.Weights == "" {
		b.Skip("set FACEX_POOL_TEST_EXE and FACEX_POOL_TEST_WEIGHTS")
	}
	ctx := context.Background()
	input := make([]float32, InputSize)
	for i := range input {
		input[i] = float32(math.Sin(float64(i) * 0.001))
	}
	for _, workers := range []int{1, 4} {
		b.Run(fmt.Sprintf("workers%d", workers), func(b *testing.B) {
			pool, err := NewEmbedPool(cfg, workers, 0)
			if err != nil {
				b.Fatal(err)
			}
			defer pool.Close()
			for i := 0; i < 10*workers; i++ {
				if _, err := pool.Embed(ctx, input); err != nil {
					b.Fatal(err)
				}
			}
			times := make([]time.Duration, b.N)
			var wg sync.WaitGroup
			b.ResetTimer()
			for worker := 0; worker < workers; worker++ {
				wg.Add(1)
				go func(offset int) {
					defer wg.Done()
					for i := offset; i < len(times); i += workers {
						start := time.Now()
						_, err := pool.Embed(ctx, input)
						times[i] = time.Since(start)
						if err != nil {
							b.Error(err)
							return
						}
					}
				}(worker)
			}
			wg.Wait()
			b.StopTimer()
			if b.Failed() {
				return
			}
			slices.Sort(times)
			b.ReportMetric(float64(b.N)/b.Elapsed().Seconds(), "embeddings/s")
			b.ReportMetric(float64(times[(b.N-1)/2])/1e6, "ms/p50")
			b.ReportMetric(float64(times[b.N-1-b.N/20])/1e6, "ms/p95")
		})
	}
}
