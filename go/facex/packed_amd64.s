//go:build amd64.v3 && !purego

#include "textflag.h"

// Each adjacent pair is bounded by 2 * 255 * 63, so the signed
// saturating instruction is exact. All 512 products fit in int32.
TEXT ·packedDot(SB), NOSPLIT, $0-20
    MOVQ q+0(FP), AX
    MOVQ x+8(FP), BX
    VPXOR Y0, Y0, Y0
    VPCMPEQD Y3, Y3, Y3
    VPSRLW $15, Y3, Y3
    XORQ CX, CX
loop:
    VMOVDQU (AX)(CX*1), Y1
    VPMADDUBSW (BX)(CX*1), Y1, Y2
    VPMADDWD Y3, Y2, Y2
    VPADDD Y2, Y0, Y0
    ADDQ $32, CX
    CMPQ CX, $512
    JL loop
    VEXTRACTI128 $1, Y0, X1
    VPADDD X1, X0, X0
    VPHADDD X0, X0, X0
    VPHADDD X0, X0, X0
    VMOVD X0, AX
    MOVL AX, ret+16(FP)
    VZEROUPPER
    RET
