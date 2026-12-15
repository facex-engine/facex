import ctypes as c
import sys
from build_projection import SHAPES
import numpy as np
rng = np.random.default_rng(123989)
f = c.CDLL(sys.argv[1]).facex_try_projection
ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
f.argtypes = [ptr, ptr, ptr, c.c_int, c.c_int, c.c_int]
total = 0
for m, k, n in SHAPES:
    a = rng.normal(size=(m,k)).astype('f')
    b = rng.normal(size=((n+7)//8,k,8)).astype('f')
    # Float32 multiplication and addition each round separately, in K order.
    want = np.zeros((m,n),dtype='f')
    for t in range(k):
        want += a[:,t:t+1] * b[:,t,:].reshape(1,-1)[:,:n]
    guard = np.full(m*n+16, np.float32(1234.5), dtype='f')
    out = guard[8:-8].reshape(m,n)
    assert f(a,b,out,m,k,n) == 1
    assert np.all(out.view('u4') == want.view('u4')), (m, k, n)
    assert np.all(guard[:8]==1234.5) and np.all(guard[-8:]==1234.5)
    total += m*n
print('Checked 19 shapes and',total,'FP32 outputs bit for bit')
