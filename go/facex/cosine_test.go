package facex

import (
	"math"
	"math/rand"
	"os"
	"testing"
)

func TestCosSimBounds(t *testing.T) {
	if CosSim(nil, nil) != 0 || CosSim([]float32{0}, []float32{1}) != 0 ||
		CosSim([]float32{1}, []float32{0}) != 0 {
		t.Fatal("expected zero for an empty or zero vector")
	}
	if !math.IsNaN(float64(CosSim(nil, []float32{1}))) {
		t.Fatal("expected NaN for mismatched lengths")
	}

	// Normalize first with Hypot to get an independent float64 reference.
	check := func(a, b []float32) {
		t.Helper()
		var na, nb, want float64
		for i := range a {
			na = math.Hypot(na, float64(a[i]))
			nb = math.Hypot(nb, float64(b[i]))
		}
		for i := range a {
			want += (float64(a[i]) / na) * (float64(b[i]) / nb)
		}
		got := float64(CosSim(a, b))
		if !(got >= -1 && got <= 1 && math.Abs(got-want) <= 0x1p-24) {
			t.Fatalf("length %d: got %.10g, reference %.10g", len(a), got, want)
		}
	}
	for _, x := range []float32{math.SmallestNonzeroFloat32, 1, math.MaxFloat32} {
		check([]float32{x, x}, []float32{x, -x})
		check([]float32{x}, []float32{-x})
	}
	rng := rand.New(rand.NewSource(41))
	for trial := 0; trial < 1024; trial++ {
		var a, b [OutputSize]float32
		for i := range a {
			a[i] = float32(math.Ldexp(rng.Float64()*2-1, rng.Intn(270)-145))
			switch trial % 4 {
			case 0:
				b[i] = a[i]
			case 1:
				b[i] = -a[i]
			case 2:
				b[i] = math.Nextafter32(a[i], 0)
			case 3:
				b[i] = rng.Float32()*2 - 1
			}
		}
		check(a[:], b[:])
	}
}

func TestCosSimLong(t *testing.T) {
	if os.Getenv("FACEX_COSINE_LONG") != "1" {
		t.Skip("set FACEX_COSINE_LONG=1 with 3 GiB available for input slices")
	}
	// Each tail product rounds the dot up by one ulp while both squared
	// norms stay fixed. Enough terms push the quotient past the float32 midpoint.
	const n = 390000001
	a, b := make([]float32, n), make([]float32, n)
	a[0], b[0] = 1, 1.42
	for i := 1; i < n; i++ {
		a[i], b[i] = 1e-8, 1.25e-8
	}
	if got := CosSim(a, b); got != 1 {
		t.Errorf("near parallel cosine = %.10g, want 1", got)
	}
	for i := range b {
		b[i] = -b[i]
	}
	if got := CosSim(a, b); got != -1 {
		t.Errorf("near antiparallel cosine = %.10g, want -1", got)
	}
}
