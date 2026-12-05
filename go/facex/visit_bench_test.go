package facex

import (
	"context"
	"fmt"
	"strings"
	"testing"
)

func BenchmarkVisitCSV(b *testing.B) {
	var roster, policy strings.Builder
	roster.WriteString("visit_id,expected_id\n")
	policy.WriteString("visit_id,decision\n")
	for i := 0; i < 10000; i++ {
		fmt.Fprintf(&roster, "v%d,%d\n", i, i)
		fmt.Fprintf(&policy, "v%d,%d\n", i, i)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := CompareVisitLogs(strings.NewReader(roster.String()), strings.NewReader(policy.String()), strings.NewReader(policy.String()))
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkSingleQueryBatch(b *testing.B) {
	q := [][]float32{basis(0)}
	g, err := NewIdentityGallery(q, []int64{1})
	if err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := g.IdentifyBatch(context.Background(), q, .5, 0, 1); err != nil {
			b.Fatal(err)
		}
	}
}
