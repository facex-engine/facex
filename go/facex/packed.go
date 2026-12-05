package facex

import (
	"context"
	"errors"
	"math"
)

type packedRow struct {
	code            [OutputSize]int8
	bias            int32
	scale, residual float64
}

// WithPackedSearch returns an immutable snapshot sharing the original gallery.
// Identify and IdentifyBatch use a compact index to skip uncompetitive views
// and score remaining candidates with the original vectors. Screen is unchanged.
// Build once per revision and reuse across callers. The index costs 536 bytes
// per view on amd64. Benchmark small galleries and large margins before use.
func (g *IdentityGallery) WithPackedSearch() (*IdentityGallery, error) {
	if g == nil || len(g.people) == 0 {
		return nil, errors.New("facex: empty identity gallery")
	}
	if g.packed != nil {
		return g, nil
	}
	n := 0
	for i := range g.people {
		n += len(g.people[i].norms)
	}
	out := *g
	out.packed = make([]packedRow, n)
	k := 0
	for i := range g.people {
		p := &g.people[i]
		for j, norm := range p.norms {
			r := &out.packed[k]
			r.scale, r.residual, _ = packUnit(p.row(j), norm, 63, &r.code)
			for _, v := range r.code {
				r.bias += 128 * int32(v)
			}
			k++
		}
	}
	return &out, nil
}

// packUnit measures the actual Euclidean residual for this vector.
func packUnit(x []float32, norm, limit float64, code *[OutputSize]int8) (scale, residual, length float64) {
	for _, v := range x {
		scale = max(scale, math.Abs(float64(v)))
	}
	scale /= norm * limit
	for i, v := range x {
		a := float64(v) / norm
		code[i] = int8(math.Round(a / scale))
		b := float64(code[i]) * scale
		residual += (a - b) * (a - b)
		length += b * b
	}
	return scale, math.Sqrt(residual), math.Sqrt(length)
}

func (g *IdentityGallery) identifyPacked(ctx context.Context, query []float32, norm, score, margin float64) int64 {
	if norm == 0 || len(g.people) == 1 && margin > 0 {
		return rejectedID
	}
	var signed [OutputSize]int8
	var q [OutputSize]byte
	scale, errQ, lenQ := packUnit(query, norm, 127, &signed)
	// The unsigned query enables AVX2 byte products. Each row stores the
	// exact correction for this shift, including on the portable path.
	for i, v := range signed {
		q[i] = byte(int(v) + 128)
	}
	best, second := math.Inf(-1), math.Inf(-1)
	winner := rejectedID
	k := 0
	for i := range g.people {
		p := &g.people[i]
		value := math.Inf(-1)
		// Any eventual winner must reach both score and best. Keep every
		// view that could tie it or change the margin across identities.
		floor := max(score, best) - margin
		for j := range p.norms {
			if k%64 == 0 && ctx.Err() != nil {
				return rejectedID
			}
			r := &g.packed[k]
			k++
			// For unit x and q, split the error into x dot (q-Q) and
			// (x-X) dot Q, where X and Q are the reconstructed vectors.
			// Cauchy bounds both terms. The pad covers binary64 rounding
			// in the 512 term sums, normalization and threshold arithmetic.
			est := float64(packedDot(&q, &r.code)-r.bias) * scale * r.scale
			upper := est + errQ + r.residual*lenQ + 1e-9
			if upper < floor || upper < value {
				continue
			}
			value = max(value, p.cosine(j, query, norm))
		}
		if value > best {
			best, second, winner = value, best, p.id
		} else {
			second = max(second, value)
		}
	}
	if best >= score && best > second && best-second >= margin {
		return winner
	}
	return rejectedID
}
