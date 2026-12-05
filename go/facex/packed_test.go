package facex

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestPackedDotExtremes(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for j := 0; j < 300; j++ {
		var q [512]byte
		var x [512]int8
		var want int32
		for i := range q {
			q[i] = byte(rng.Intn(256))
			x[i] = int8(rng.Intn(127) - 63)
			if j < 2 {
				q[i] = 255
				x[i] = int8(126*j - 63)
			}
			want += int32(q[i]) * int32(x[i])
		}
		if got := packedDot(&q, &x); got != want {
			t.Fatalf("dot %d, want %d", got, want)
		}
	}
}

func TestPackedDecisions(t *testing.T) {
	rng := rand.New(rand.NewSource(371))
	rows := make([][]float32, 97)
	ids := make([]int64, len(rows))
	for i := range rows {
		rows[i] = make([]float32, OutputSize)
		for j := range rows[i] {
			rows[i][j] = (rng.Float32()*2 - 1) * []float32{1, math.MaxFloat32, 1e-36, 1e-44}[i%4]
		}
		ids[i] = int64((i % 31) * 17)
	}
	rows[1] = rows[0]
	g, e := NewIdentityGallery(rows, ids)
	if e != nil {
		t.Fatal(e)
	}
	h, e := g.WithPackedSearch()
	if e != nil || g.packed != nil || h == g {
		t.Fatal("snapshot", e)
	}
	again, e := h.WithPackedSearch()
	if e != nil || again != h {
		t.Fatal("reuse", e)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if h.identify(ctx, rows[0], 1, -1, 0) != rejectedID {
		t.Fatal("cancelled")
	}
	for _, q := range append(rows, make([]float32, OutputSize)) {
		norm, _ := vectorNorm(q)
		best, second := -2., -2.
		id := rejectedID
		if norm > 0 {
			for i := range g.people {
				p := &g.people[i]
				s := -2.
				for j := range p.norms {
					s = max(s, p.cosine(j, q, norm))
				}
				if s > best {
					best, second, id = s, best, p.id
				} else {
					second = max(second, s)
				}
			}
		}
		for _, a := range []float64{-1, .3, 1, max(-1., best), math.Nextafter(max(-1., best), -2)} {
			if a < -1 {
				continue
			}
			for _, b := range []float64{0, .03, 2, best - second, math.Nextafter(best-second, 3)} {
				if b > 2 {
					continue
				}
				want := rejectedID
				if best >= a && best > second && best-second >= b {
					want = id
				}
				got, e := h.Identify(q, a, b)
				if e != nil || got != want {
					t.Fatalf("thresholds %g %g got %d, want %d, error %v", a, b, got, want, e)
				}
			}
		}
	}
}

func TestPackedSinglePerson(t *testing.T) {
	if _, err := (*IdentityGallery)(nil).WithPackedSearch(); err == nil {
		t.Fatal("nil gallery")
	}
	q := make([]float32, OutputSize)
	q[0] = 1
	g, e := NewIdentityGallery([][]float32{q, q}, []int64{7, 7})
	if e != nil {
		t.Fatal(e)
	}
	p, e := g.WithPackedSearch()
	if e != nil {
		t.Fatal(e)
	}
	if id, e := p.Identify(q, 1, 0); e != nil || id != 7 {
		t.Fatal(id, e)
	}
	if id, e := p.Identify(q, 1, .01); e != nil || id != rejectedID {
		t.Fatal(id, e)
	}
	if _, e := p.Identify(q[:3], 0, 0); e == nil {
		t.Fatal("short query")
	}
}

func TestPackedNearTieAcrossRevisions(t *testing.T) {
	// Both views round to the same code. Only the original scores can
	// distinguish the winner and preserve the inclusive margin boundary.
	a, b := basis(0), basis(0)
	b[1] = .003
	var live LiveGallery
	rev, err := live.Apply(0, []EnrollmentChange{
		{ID: 4, Views: [][]float32{b, basis(1)}},
		{ID: 9, Views: [][]float32{a}},
	})
	if err != nil {
		t.Fatal(err)
	}
	g, _ := live.Snapshot()
	p, err := g.WithPackedSearch()
	if err != nil {
		t.Fatal(err)
	}
	if p.packed[0].code != p.packed[2].code {
		t.Fatal("expected a quantization collision")
	}
	if _, err := live.Apply(rev, []EnrollmentChange{{ID: 9, Remove: true}}); err != nil {
		t.Fatal(err)
	}
	next, _ := live.Snapshot()
	h, err := next.WithPackedSearch()
	if err != nil {
		t.Fatal(err)
	}
	if got, err := h.Identify(a, .9, 0); err != nil || got != 4 {
		t.Fatal(got, err)
	}
	gap := 1 - g.people[0].cosine(0, a, 1)
	if got, err := p.Identify(a, 1, gap); err != nil || got != 9 {
		t.Fatal(got, err)
	}
	if got, err := p.Identify(a, 1, math.Nextafter(gap, 1)); err != nil || got != rejectedID {
		t.Fatal(got, err)
	}
	queries := make([][]float32, 257)
	for i := range queries {
		queries[i] = [][]float32{a, b, basis(1), basis(2)}[i%4]
	}
	want, err := g.IdentifyBatch(context.Background(), queries, .9, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	got, err := p.IdentifyBatch(context.Background(), queries, .9, 0, 8)
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("packed batch differs from the original snapshot, err=%v", err)
	}
}

func BenchmarkGallerySearch(b *testing.B) {
	for _, n := range []int{32, 4096} {
		rng := rand.New(rand.NewSource(181))
		vector := func() []float32 {
			v := make([]float32, OutputSize)
			for i := range v {
				v[i] = float32(rng.NormFloat64())
			}
			return v
		}
		rows, ids := make([][]float32, n), make([]int64, n)
		for i := range rows {
			rows[i], ids[i] = vector(), int64(i)
		}
		g, err := NewIdentityGallery(rows, ids)
		if err != nil {
			b.Fatal(err)
		}
		p, err := g.WithPackedSearch()
		if err != nil {
			b.Fatal(err)
		}
		// Alternate independent queries with noisy copies of enrolled rows.
		queries := make([][]float32, 128)
		for i := range queries {
			q := vector()
			if i%2 == 0 {
				row := rows[rng.Intn(n)]
				for j := range q {
					q[j] += row[j]
				}
			}
			queries[i] = q
		}
		for _, tc := range []struct {
			name string
			g    *IdentityGallery
		}{{"original", g}, {"packed", p}} {
			b.Run(fmt.Sprintf("%d/%s", n, tc.name), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					if _, err := tc.g.Identify(queries[i%len(queries)], .30, .03); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
