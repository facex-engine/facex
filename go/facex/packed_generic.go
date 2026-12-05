//go:build !amd64 || purego

package facex

func packedDot(q *[OutputSize]byte, x *[OutputSize]int8) int32 {
	var s int32
	for i, v := range q {
		s += int32(v) * int32(x[i])
	}
	return s
}
