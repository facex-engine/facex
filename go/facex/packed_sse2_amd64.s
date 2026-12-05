//go:build !amd64.v3 && !purego

#include "textflag.h"

// Baseline amd64 has SSE2. Zero extend the query bytes and sign extend
// the row bytes before multiplying adjacent words into int32 lanes.
TEXT ·packedDot(SB), NOSPLIT, $0-20
	MOVQ q+0(FP), AX
	MOVQ x+8(FP), BX
	PXOR X0, X0
	PXOR X1, X1
	XORQ CX, CX
loop:
	MOVOU (AX)(CX*1), X2
	MOVOU (BX)(CX*1), X3
	MOVO X2, X4
	MOVO X3, X5
	PUNPCKLBW X1, X2
	PUNPCKHBW X1, X4
	PUNPCKLBW X3, X3
	PUNPCKHBW X5, X5
	PSRAW $8, X3
	PSRAW $8, X5
	PMADDWL X3, X2
	PMADDWL X5, X4
	PADDL X4, X2
	PADDL X2, X0
	ADDQ $16, CX
	CMPQ CX, $512
	JL loop
	PSHUFL $0x4e, X0, X2
	PADDL X2, X0
	PSHUFL $0xb1, X0, X2
	PADDL X2, X0
	MOVD X0, AX
	MOVL AX, ret+16(FP)
	RET
