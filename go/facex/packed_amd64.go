//go:build !purego

package facex

//go:noescape
func packedDot(q *[512]byte, x *[512]int8) int32
