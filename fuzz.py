"""Exact differential test of an OpenBLAS shared library.

All inputs are small integers (diagonals of solves are powers of two), so every
correct algorithm gives the exact result, whatever the order of the operations.
Everything a routine must not read (gaps between strided elements, padding of the
leading dimension, the unused triangle, y or C when beta is 0) holds NaN.
Every array touches an inaccessible page at its start or end.

usage: python fuzz.py LIB SECONDS SEED [routine,routine...]
Prints one JSON line per distinct failure signature and a summary.
"""
import ctypes as C, json, os, random, sys, time
import numpy as np

LIB, SECS, SEED = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
ONLY = set(sys.argv[4].split(',')) if len(sys.argv) > 4 and sys.argv[4] else None
rnd = random.Random(SEED)
rng = np.random.default_rng(SEED)
WIN = os.name == 'nt'
PAGE = 4096 if WIN else os.sysconf('SC_PAGESIZE')

lib = C.CDLL(LIB)
PRE = SUF = None
for pre in ('', 'scipy_'):
    for suf in ('', '64_', '_64'):
        if hasattr(lib, pre + 'cblas_dgemm' + suf):
            PRE, SUF = pre, suf
assert PRE is not None, 'no cblas_dgemm in library'
def raw(name):
    for n in (PRE + name + SUF, PRE + name):
        if hasattr(lib, n):
            return getattr(lib, n)
    return None
cfg = raw('openblas_get_config'); cfg.restype = C.c_char_p
core = raw('openblas_get_corename'); core.restype = C.c_char_p
I64 = b'USE64BITINT' in cfg()
INT = C.c_int64 if I64 else C.c_int32
setthr = raw('openblas_set_num_threads')
MAXT = raw('openblas_get_num_procs')()

# ---------- memory with guard pages ----------
ARENA = 48 << 20
class Arena:
    def __init__(self):
        if WIN:
            k = C.WinDLL('kernel32', use_last_error=True)
            k.VirtualAlloc.restype = C.c_void_p
            k.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32, C.c_uint32]
            k.VirtualProtect.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32, C.c_void_p]
            base = k.VirtualAlloc(None, ARENA + 2 * PAGE, 0x3000, 4)
            old = C.c_uint32()
            for p in (base, base + PAGE + ARENA):
                assert k.VirtualProtect(p, PAGE, 1, C.byref(old))
        else:
            c = C.CDLL(None, use_errno=True)
            c.mmap.restype = C.c_void_p
            c.mmap.argtypes = [C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_long]
            c.mprotect.argtypes = [C.c_void_p, C.c_size_t, C.c_int]
            anon = 0x1000 if sys.platform == 'darwin' else 0x20
            base = c.mmap(None, ARENA + 2 * PAGE, 3, 2 | anon, -1, 0)
            for p in (base, base + PAGE + ARENA):
                assert c.mprotect(p, PAGE, 0) == 0
        self.lo = base + PAGE
    def place(self, a):
        """copy a (1-d) next to a guard page; returns (address, view, kind)"""
        n = a.nbytes
        assert n <= ARENA - 4096
        kind = rnd.choice(('end', 'start', 'mid'))
        if kind == 'end':
            off = ARENA - n
        elif kind == 'start':
            off = 0
        else:
            off = 1024 + a.itemsize * rnd.randrange(0, 17)
        ad = self.lo + off
        v = np.frombuffer((C.c_char * n).from_address(ad), dtype=a.dtype) if n else a.copy()
        if n:
            v[:] = a
        return ad, v, kind
AR = [Arena() for _ in range(3)]

# ---------- exact arithmetic on complex integers ----------
def mm(a, b):
    if not (np.iscomplexobj(a) or np.iscomplexobj(b)):
        return (np.rint(a * 4).astype(np.int64) @ np.rint(b * 4).astype(np.int64)) / 16.0
    ar, ai, br, bi = (np.rint(x * 4).astype(np.int64) for x in (a.real, a.imag, b.real, b.imag))
    return ((ar @ br - ai @ bi) + 1j * (ar @ bi + ai @ br)) / 16.0

T = {'s': (np.float32, False), 'd': (np.float64, False), 'c': (np.complex64, True), 'z': (np.complex128, True)}
LIMIT = {'s': 2 ** 23, 'c': 2 ** 23, 'd': 2 ** 52, 'z': 2 ** 52}
def ints(shape, cplx, hi=4):
    a = rng.integers(-hi, hi + 1, size=shape).astype(float)
    if cplx:
        a = a + 1j * rng.integers(-hi, hi + 1, size=shape)
    return a
def scalar(cplx, pool=(0, 1, -1, 2, -3)):
    a = float(rnd.choice(pool))
    if cplx:
        b = float(rnd.choice((0, 0) + tuple(pool)))
        return complex(a, b)
    return a

def dim(big=1):
    r = rnd.random()
    if r < .03: return 0
    if r < .45: return rnd.randint(1, 20)
    if r < .80: return rnd.randint(1, 70)
    if r < .95: return rnd.randint(1, 200)
    return rnd.randint(1, int(420 * big))
def vlen():
    r = rnd.random()
    if r < .02: return 0
    if r < .50: return rnd.randint(1, 40)
    if r < .85: return rnd.randint(1, 300)
    if r < .97: return rnd.randint(1, 5000)
    return rnd.randint(5000, 60000)
def inc(zero=False):
    return rnd.choice((1, 1, 1, 1, 2, 3, 5, -1, -1, -2, -3))

NAN = float('nan')
def nanbuf(n, dt):
    a = np.empty(n, dtype=dt)
    a[:] = complex(NAN, NAN) if np.issubdtype(dt, np.complexfloating) else NAN
    return a
def vidx(n, ix):
    i = np.arange(n) * abs(ix)
    return i if ix >= 0 else i[::-1]
def pack_vec(x, ix, dt):
    n = len(x)
    b = nanbuf(1 + (n - 1) * abs(ix) if n else 0, dt)
    b[vidx(n, ix)] = x
    return b
def pack_mat(a, ld, dt, mask=None):
    """column major with padding; the last column ends at its last element"""
    m, n = a.shape
    b = nanbuf(ld * (n - 1) + m if m and n else 0, dt)
    if m and n:
        idx = (np.arange(m)[:, None] + ld * np.arange(n)[None, :])
        if mask is None:
            b[idx] = a
        else:
            b[idx[mask]] = a[mask]
    return b
def ldim(m):
    return max(1, m) + rnd.choice((0, 0, 0, 1, 2, 3, 7, 16))

class Case:
    pass
class Skip(Exception):
    pass
COL, ROW = 102, 101
TR = {'N': 111, 'T': 112, 'C': 113}
UP = {'U': 121, 'L': 122}
DI = {'N': 131, 'U': 132}
SD = {'L': 141, 'R': 142}

def cs(v, t, dt):
    """scalar argument: by value for real types, by pointer for complex types"""
    if T[t][1]:
        a = np.array([v], dtype=dt)
        KEEP.append(a)
        return C.c_void_p(a.ctypes.data)
    return (C.c_float if t in 's' else C.c_double)(v)
KEEP = []
VERB = 'VERB' in os.environ

def run(name, args, bufs, restype=None):
    """bufs: list of (array, expected array). args may hold indexes ('B', i)"""
    f = raw('cblas_' + name)
    if f is None:
        raise Skip
    f.restype = restype
    pl = [AR[i].place(b[0]) for i, b in enumerate(bufs)]
    a2 = [C.c_void_p(pl[a[1]][0]) if isinstance(a, tuple) else a for a in args]
    a2 = [INT(a) if type(a) is int else a for a in a2]
    a2 = [C.c_int(a.v) if isinstance(a, E) else a for a in a2]
    if VERB: print('CALL', name, [getattr(x, 'value', x) for x in a2], [p[2] for p in pl], flush=True)
    r = f(*a2)
    out = []
    for i, (b, ex) in enumerate(bufs):
        got = pl[i][1]
        if len(got) == 0:
            continue
        g = got.view(got.real.dtype); e = ex.astype(got.dtype).view(got.real.dtype)
        bad = ~((g == e) | (np.isnan(g) & np.isnan(e)))
        if bad.any():
            j = np.flatnonzero(bad)
            kind = 'nan' if np.isnan(g[j]).any() else 'value'
            if np.isnan(e[j]).any():
                kind = 'wrote-outside'
            out.append(dict(buf=i, bad=int(bad.sum()), first=int(j[0]), last=int(j[-1]), got=float(g[j[0]]), want=float(e[j[0]]), kind=kind))
    return r, out, [p[2] for p in pl]
class E:
    def __init__(self, v): self.v = v

def check_limit(t, *arrs):
    for a in arrs:
        if a.size and max(np.abs(a.real).max(), np.abs(a.imag).max()) > LIMIT[t]:
            raise Skip

# ---------- level 1 ----------
def l1(op, t):
    dt, cx = T[t]
    n = vlen(); ix = inc(); iy = inc()
    x = ints(n, cx); y = ints(n, cx)
    d = dict(n=n, ix=ix)
    ex_x = pack_vec(x, ix, dt)
    if op in ('axpy', 'axpyc', 'axpby', 'copy', 'swap', 'dot', 'dotu_sub', 'dotc_sub', 'rot', 'sdsdot', 'dsdot'):
        d['iy'] = iy
        by = pack_vec(y, iy, dt)
        if op in ('axpy', 'axpyc'):
            a = scalar(cx); d['a'] = str(a)
            r = y + a * (np.conj(x) if op == 'axpyc' else x)
            return d, run(t + op, [n, cs(a, t, dt), ('B', 0), ix, ('B', 1), iy], [(ex_x, ex_x), (by, pack_vec(r, iy, dt))])
        if op == 'axpby':
            a = scalar(cx); b = scalar(cx); d['a'] = str(a); d['b'] = str(b)
            r = a * x + b * y
            if b == 0:
                by = pack_vec(y * NAN, iy, dt)
            return d, run(t + op, [n, cs(a, t, dt), ('B', 0), ix, cs(b, t, dt), ('B', 1), iy], [(ex_x, ex_x), (by, pack_vec(r, iy, dt))])
        if op == 'copy':
            return d, run(t + op, [n, ('B', 0), ix, ('B', 1), iy], [(ex_x, ex_x), (nanbuf(len(by), dt), pack_vec(x, iy, dt))])
        if op == 'swap':
            return d, run(t + op, [n, ('B', 0), ix, ('B', 1), iy], [(ex_x, pack_vec(y, ix, dt)), (by, pack_vec(x, iy, dt))])
        if op == 'rot':
            c, s = float(rnd.choice((0, 1, -1, 2))), float(rnd.choice((0, 1, -1, 2)))
            d['c'] = c; d['s'] = s
            ty = C.c_float if t in 'sc' else C.c_double
            nm = {'s': 'srot', 'd': 'drot', 'c': 'csrot', 'z': 'zdrot'}[t]
            return d, run(nm, [n, ('B', 0), ix, ('B', 1), iy, ty(c), ty(s)], [(ex_x, pack_vec(c * x + s * y, ix, dt)), (by, pack_vec(c * y - s * x, iy, dt))])
        if op == 'dot':
            w = float((x * y).sum())
            r = run(t + op, [n, ('B', 0), ix, ('B', 1), iy], [(ex_x, ex_x), (by, by)], C.c_float if t == 's' else C.c_double)
            return d, ret(r, w)
        if op == 'dsdot':
            w = float((x * y).sum())
            return d, ret(run('dsdot', [n, ('B', 0), ix, ('B', 1), iy], [(ex_x, ex_x), (by, by)], C.c_double), w)
        if op == 'sdsdot':
            w = float((x * y).sum()) + 3
            return d, ret(run('sdsdot', [n, C.c_float(3), ('B', 0), ix, ('B', 1), iy], [(ex_x, ex_x), (by, by)], C.c_float), w)
        w = ((np.conj(x) if 'dotc' in op else x) * y).sum()
        o = np.array([NAN], dtype=dt)
        return d, run(t + op, [n, ('B', 0), ix, ('B', 1), iy, ('B', 2)], [(ex_x, ex_x), (by, by), (o, np.array([w], dtype=dt))])
    if op == 'scal':
        a = scalar(cx); d['a'] = str(a)
        if ix < 0:
            ix = -ix; d['ix'] = ix; ex_x = pack_vec(x, ix, dt)
        return d, run(t + op, [n, cs(a, t, dt), ('B', 0), ix], [(ex_x, pack_vec(a * x, ix, dt))])
    if op == 'rscal':
        a = float(rnd.choice((0, 1, -1, 2))); d['a'] = a
        ix = abs(ix); d['ix'] = ix; ex_x = pack_vec(x, ix, dt)
        return d, run({'c': 'csscal', 'z': 'zdscal'}[t], [n, (C.c_float if t == 'c' else C.c_double)(a), ('B', 0), ix], [(ex_x, pack_vec(a * x, ix, dt))])
    ix = abs(ix); d['ix'] = ix; ex_x = pack_vec(x, ix, dt)
    rt = C.c_float if t in 'sc' else C.c_double
    pre = {'s': 's', 'd': 'd', 'c': 'sc', 'z': 'dz'}[t]
    a1 = np.abs(x.real) + np.abs(x.imag)
    if op == 'asum':
        return d, ret(run(pre + 'asum', [n, ('B', 0), ix], [(ex_x, ex_x)], rt), float(a1.sum()))
    if op == 'sum':
        return d, ret(run(pre + 'sum', [n, ('B', 0), ix], [(ex_x, ex_x)], rt), float((x.real + x.imag).sum()))
    if op == 'nrm2':
        w = float(np.sqrt((a1 * 0 + x.real ** 2 + x.imag ** 2).sum()))
        r = run(pre + 'nrm2', [n, ('B', 0), ix], [(ex_x, ex_x)], rt)
        eps = 1e-5 if t in 'sc' else 1e-13
        if abs(r[0] - w) <= eps * w:
            r = (w,) + r[1:]
        return d, ret(r, w)
    if n == 0:
        raise Skip
    if op in ('amax', 'amin'):
        w = float(a1.max() if op == 'amax' else a1.min())
        return d, ret(run(pre + op, [n, ('B', 0), ix], [(ex_x, ex_x)], rt), w)
    # unique extremum half of the time, first index must win otherwise
    if rnd.random() < .5:
        k = rnd.randrange(n)
        x[k] = 9 if 'max' in op else (0 if op == 'iamin' else -9)
        ex_x = pack_vec(x, ix, dt)
    a1 = np.abs(x.real) + np.abs(x.imag)
    if op == 'iamax': w = int(np.argmax(a1))
    elif op == 'iamin': w = int(np.argmin(a1))
    elif op == 'imax': w = int(np.argmax(x.real))
    else: w = int(np.argmin(x.real))
    return d, ret(run('i' + t + op[1:], [n, ('B', 0), ix], [(ex_x, ex_x)], C.c_size_t), w)
def ret(r, w):
    v, out, k = r
    if not (v == w):
        out = out + [dict(buf='ret', got=float(v), want=float(w), kind='value', bad=1, first=0, last=0)]
    return v, out, k

# ---------- helpers for structured matrices ----------
def tri_mask(n, up):
    i, j = np.indices((n, n))
    return i <= j if up == 'U' else i >= j
def opm(a, tr):
    return a if tr == 'N' else (a.T if tr == 'T' else a.conj().T)
def full_from_tri(a, up, herm):
    n = a.shape[0]
    m = tri_mask(n, up)
    t = np.where(m, a, 0)
    d = np.diag(np.diag(a).real if herm else np.diag(a))
    s = t - np.diag(np.diag(a))
    return s + (s.conj().T if herm else s.T) + d
def herm_diag_nan(a, buf_idx):
    pass
def layout():
    return rnd.choice((COL, COL, COL, ROW))
def store(a, order, ld_extra, dt, mask=None):
    """returns (buffer, ld) for a in the given layout"""
    if order == ROW:
        a = a.T; mask = None if mask is None else mask.T
    ld = ldim(a.shape[0])
    return pack_mat(a, ld, dt, mask), ld

# ---------- level 2 ----------
def gemv(t):
    dt, cx = T[t]; o = layout(); m, n = dim(3), dim(3); tr = rnd.choice('NTC')
    a = ints((m, n), cx); al, be = scalar(cx), scalar(cx); ix, iy = inc(), inc()
    lx, ly = (n, m) if tr == 'N' else (m, n)
    x, y = ints(lx, cx), ints(ly, cx)
    r = al * mm(opm(a, tr), x[:, None])[:, 0] + be * y
    check_limit(t, r)
    if m == 0 or n == 0: r = y          # quick return
    y0 = y if be != 0 or m == 0 or n == 0 else y * NAN
    A, ld = store(a, o, 0, dt); X = pack_vec(x, ix, dt)
    d = dict(o=o, m=m, n=n, tr=tr, a=str(al), b=str(be), ix=ix, iy=iy, ld=ld)
    return d, run(t + 'gemv', [E(o), E(TR[tr]), m, n, cs(al, t, dt), ('B', 0), ld, ('B', 1), ix, cs(be, t, dt), ('B', 2), iy], [(A, A), (X, X), (pack_vec(y0, iy, dt), pack_vec(r, iy, dt))])
def band(a, kl, ku, o, dt):
    """band storage; a is dense and zero outside of the band"""
    if o == ROW:
        a = a.T; kl, ku = ku, kl
    m, n = a.shape
    ld = kl + ku + 1 + rnd.choice((0, 0, 1, 4))
    b = nanbuf(ld * (n - 1) + kl + ku + 1 if n and m else 0, dt)
    for j in range(n):
        i0, i1 = max(0, j - ku), min(m, j + kl + 1)
        if i1 > i0:
            b[ld * j + ku - j + i0: ld * j + ku - j + i1] = a[i0:i1, j]
    return b, ld
def bmask(m, n, kl, ku):
    i, j = np.indices((m, n))
    return (i - j <= kl) & (j - i <= ku)
def gbmv(t):
    dt, cx = T[t]; o = layout(); m, n = max(1, dim()), max(1, dim()); tr = rnd.choice('NTC')
    kl, ku = rnd.randint(0, rnd.choice((3, m + 2))), rnd.randint(0, rnd.choice((3, n + 2)))
    a = np.where(bmask(m, n, kl, ku), ints((m, n), cx), 0); al, be = scalar(cx), scalar(cx); ix, iy = inc(), inc()
    lx, ly = (n, m) if tr == 'N' else (m, n)
    x, y = ints(lx, cx), ints(ly, cx)
    r = al * mm(opm(a, tr), x[:, None])[:, 0] + be * y
    check_limit(t, r)
    A, ld = band(a, kl, ku, o, dt); X = pack_vec(x, ix, dt)
    d = dict(o=o, m=m, n=n, kl=kl, ku=ku, tr=tr, a=str(al), b=str(be), ix=ix, iy=iy, ld=ld)
    return d, run(t + 'gbmv', [E(o), E(TR[tr]), m, n, kl, ku, cs(al, t, dt), ('B', 0), ld, ('B', 1), ix, cs(be, t, dt), ('B', 2), iy], [(A, A), (X, X), (pack_vec(y if be != 0 else y * NAN, iy, dt), pack_vec(r, iy, dt))])
def ger(t, op):
    dt, cx = T[t]; o = layout(); m, n = dim(3), dim(3); ix, iy = inc(), inc(); al = scalar(cx)
    a, x, y = ints((m, n), cx), ints(m, cx), ints(n, cx)
    r = a + al * np.outer(x, y.conj() if op == 'gerc' else y)
    st = rnd.getstate(); A, ld = store(a, o, 0, dt); rnd.setstate(st); R, ld = store(r, o, 0, dt)
    X, Y = pack_vec(x, ix, dt), pack_vec(y, iy, dt)
    d = dict(o=o, m=m, n=n, a=str(al), ix=ix, iy=iy, ld=ld)
    return d, run(t + op, [E(o), m, n, cs(al, t, dt), ('B', 0), ix, ('B', 1), iy, ('B', 2), ld], [(X, X), (Y, Y), (A, R)])
def packed(a, up, o, dt):
    n = a.shape[0]
    if o == ROW:
        a = a.T; up = 'L' if up == 'U' else 'U'
    return np.concatenate([a[:j + 1, j] if up == 'U' else a[j:, j] for j in range(n)]).astype(dt) if n else np.empty(0, dt)
def symv(t, op):
    """symv hemv spmv hpmv sbmv hbmv"""
    dt, cx = T[t]; o = layout(); n = dim(2); up = rnd.choice('UL'); ix, iy = inc(), inc()
    herm = op[0] == 'h'; al, be = scalar(cx), scalar(cx)
    a, x, y = ints((n, n), cx), ints(n, cx), ints(n, cx)
    k = None
    if op[1] == 'b':
        k = rnd.randint(0, rnd.choice((3, n + 2)))
        a = np.where(bmask(n, n, k, k), a, 0)
    if herm:
        a = a - 1j * np.diag(np.diag(a).imag)
    F = full_from_tri(a, up, herm)
    r = al * mm(F, x[:, None])[:, 0] + be * y
    check_limit(t, r)
    d = dict(o=o, n=n, up=up, a=str(al), b=str(be), ix=ix, iy=iy)
    X = pack_vec(x, ix, dt); Yb = pack_vec(y if be != 0 else y * NAN, iy, dt); R = pack_vec(r, iy, dt)
    tail = [('B', 1), ix, cs(be, t, dt), ('B', 2), iy]
    if op[1] == 'p':
        A = packed(a, up, o, dt)
        ar = [E(o), E(UP[up]), n, cs(al, t, dt), ('B', 0)] + tail
    elif op[1] == 'b':
        at = np.where(tri_mask(n, up), a, 0)
        A, ld = band(at, 0 if up == 'U' else k, k if up == 'U' else 0, o, dt)
        ar = [E(o), E(UP[up]), n, k, cs(al, t, dt), ('B', 0), ld] + tail; d['k'] = k
    else:
        A, ld = store(a, o, 0, dt, tri_mask(n, up)); d['ld'] = ld
        ar = [E(o), E(UP[up]), n, cs(al, t, dt), ('B', 0), ld] + tail
    return d, run(t + op, ar, [(A, A), (X, X), (Yb, R)])
def syr(t, op):
    """syr syr2 spr spr2 her her2 hpr hpr2"""
    dt, cx = T[t]; o = layout(); n = dim(2); up = rnd.choice('UL'); ix, iy = inc(), inc()
    herm = op[0] == 'h'; two = op[-1] == '2'; pk = op[1] == 'p'
    a, x, y = ints((n, n), cx), ints(n, cx), ints(n, cx)
    if herm: a = a - 1j * np.diag(np.diag(a).imag)
    al = scalar(cx if two else (cx and not herm))
    cj = np.conj if herm else (lambda v: v)
    r = a + (al * np.outer(x, cj(y)) + cj(al) * np.outer(y, cj(x)) if two else al * np.outer(x, cj(x)))
    if herm: r = r - 1j * np.diag(np.diag(r).imag)
    X, Y = pack_vec(x, ix, dt), pack_vec(y, iy, dt)
    d = dict(o=o, n=n, up=up, a=str(al), ix=ix, iy=iy)
    if herm and not two: sa = (C.c_float if t == 'c' else C.c_double)(al)
    else: sa = cs(al, t, dt)
    if pk:
        A, R = packed(a, up, o, dt), packed(r, up, o, dt); ta = [('B', 2)]
    else:
        st = rnd.getstate(); A, ld = store(a, o, 0, dt, tri_mask(n, up)); rnd.setstate(st); R, ld = store(r, o, 0, dt, tri_mask(n, up))
        ta = [('B', 2), ld]; d['ld'] = ld
    return d, run(t + op, [E(o), E(UP[up]), n, sa, ('B', 0), ix] + ([('B', 1), iy] if two else []) + ta, [(X, X), (Y, Y), (A, R)])
def pdiag(n, cx):
    p = np.array([1, -1, 2, .5] + ([1j, -1j, 2j, -.5j] if cx else []))
    return p[rng.integers(0, len(p), n)]
def trv(t, op):
    """trmv tpmv tbmv trsv tpsv tbsv"""
    dt, cx = T[t]; o = layout(); n = dim(2); up = rnd.choice('UL'); tr = rnd.choice('NTC'); di = rnd.choice('NU'); ix = inc()
    solve = op[2] == 's'; k = None
    a = ints((n, n), cx, 3)
    if op[1] == 'b':
        k = rnd.randint(0, rnd.choice((3, n + 2))); a = np.where(bmask(n, n, k, k), a, 0)
    np.fill_diagonal(a, pdiag(n, cx))
    tm = tri_mask(n, up)
    f = np.where(tm, a, 0)
    if di == 'U':
        np.fill_diagonal(f, 1); a = a.copy(); np.fill_diagonal(a, NAN)
    x = ints(n, cx, 3); b = mm(opm(f, tr), x[:, None])[:, 0]
    check_limit(t, b * 4)
    xi, xo = (b, x) if solve else (x, b)
    d = dict(o=o, n=n, up=up, tr=tr, di=di, ix=ix)
    hd = [E(o), E(UP[up]), E(TR[tr]), E(DI[di]), n]
    if op[1] == 'p':
        A = packed(a, up, o, dt); ar = hd + [('B', 0)]
    elif op[1] == 'b':
        A, ld = band(np.where(tm, a, 0), 0 if up == 'U' else k, k if up == 'U' else 0, o, dt); ar = hd + [k, ('B', 0), ld]; d['k'] = k
    else:
        A, ld = store(a, o, 0, dt, tm); ar = hd + [('B', 0), ld]; d['ld'] = ld
    return d, run(t + op, ar + [('B', 1), ix], [(A, A), (pack_vec(xi, ix, dt), pack_vec(xo, ix, dt))])

# ---------- level 3 ----------
def d3():
    return dim(rnd.choice((.3, 1, 1, 2)))
def outmat(c, r, be, o, dt, mask=None):
    st = rnd.getstate(); A, ld = store(c if be != 0 else c * NAN, o, 0, dt, mask); rnd.setstate(st); R, ld = store(r, o, 0, dt, mask)
    return A, R, ld
def gemm(t, op):
    dt, cx = T[t]; o = layout(); m, n, k = d3(), d3(), d3(); ta, tb = rnd.choice('NTC'), rnd.choice('NTC'); up = None
    if op == 'gemmt': m = n; up = rnd.choice('UL')
    a, b, c = ints((m, k) if ta == 'N' else (k, m), cx), ints((k, n) if tb == 'N' else (n, k), cx), ints((m, n), cx)
    al, be = scalar(cx), scalar(cx)
    r = al * mm(opm(a, ta), opm(b, tb)) + be * c
    check_limit(t, r)
    A, la = store(a, o, 0, dt); B, lb = store(b, o, 0, dt)
    K, R, lc = outmat(c, r, be, o, dt, tri_mask(n, up) if up else None)
    d = dict(o=o, m=m, n=n, k=k, ta=ta, tb=tb, a=str(al), b=str(be), la=la, lb=lb, lc=lc)
    if up: d['up'] = up
    hd = [E(o)] + ([E(UP[up])] if up else []) + [E(TR[ta]), E(TR[tb])] + ([n, k] if up else [m, n, k])
    return d, run(t + op, hd + [cs(al, t, dt), ('B', 0), la, ('B', 1), lb, cs(be, t, dt), ('B', 2), lc], [(A, A), (B, B), (K, R)])
def symm(t, op):
    dt, cx = T[t]; o = layout(); m, n = d3(), d3(); sd, up = rnd.choice('LR'), rnd.choice('UL'); q = m if sd == 'L' else n
    herm = op == 'hemm'; a, b, c = ints((q, q), cx), ints((m, n), cx), ints((m, n), cx); al, be = scalar(cx), scalar(cx)
    if herm: a = a - 1j * np.diag(np.diag(a).imag)
    F = full_from_tri(a, up, herm)
    r = al * (mm(F, b) if sd == 'L' else mm(b, F)) + be * c
    check_limit(t, r)
    A, la = store(a, o, 0, dt, tri_mask(q, up)); B, lb = store(b, o, 0, dt); K, R, lc = outmat(c, r, be, o, dt)
    d = dict(o=o, m=m, n=n, sd=sd, up=up, a=str(al), b=str(be), la=la, lb=lb, lc=lc)
    return d, run(t + op, [E(o), E(SD[sd]), E(UP[up]), m, n, cs(al, t, dt), ('B', 0), la, ('B', 1), lb, cs(be, t, dt), ('B', 2), lc], [(A, A), (B, B), (K, R)])
def syrk(t, op):
    dt, cx = T[t]; o = layout(); n, k = d3(), d3(); up = rnd.choice('UL'); herm = op[0] == 'h'; two = '2' in op
    tr = rnd.choice('NC' if herm else ('NT' if cx else 'NTC'))
    sh = (n, k) if tr == 'N' else (k, n)
    a, b, c = ints(sh, cx), ints(sh, cx), ints((n, n), cx)
    al = scalar(cx and not (herm and not two)); be = scalar(cx and not herm)
    if herm: c = c - 1j * np.diag(np.diag(c).imag)
    cj = np.conj if herm else (lambda v: v)
    pa, pb = (a, b) if tr == 'N' else (cj(a).T, cj(b).T)
    r = (al * mm(pa, cj(pb).T) + cj(al) * mm(pb, cj(pa).T) if two else al * mm(pa, cj(pa).T)) + be * c
    check_limit(t, r)
    if herm: r = r - 1j * np.diag(np.diag(r).imag)
    A, la = store(a, o, 0, dt); B, lb = store(b, o, 0, dt); K, R, lc = outmat(c, r, be, o, dt, tri_mask(n, up))
    d = dict(o=o, n=n, k=k, up=up, tr=tr, a=str(al), b=str(be), la=la, lb=lb, lc=lc)
    rt = C.c_float if t in 'sc' else C.c_double
    sa = rt(al) if herm and not two else cs(al, t, dt); sb = rt(be) if herm else cs(be, t, dt)
    return d, run(t + op, [E(o), E(UP[up]), E(TR[tr]), n, k, sa, ('B', 0), la] + ([('B', 1), lb] if two else []) + [sb, ('B', 2), lc], [(A, A), (B, B), (K, R)])
def trm(t, op):
    dt, cx = T[t]; o = layout(); m, n = d3(), d3(); sd, up, tr, di = rnd.choice('LR'), rnd.choice('UL'), rnd.choice('NTC'), rnd.choice('NU')
    q = m if sd == 'L' else n; a = ints((q, q), cx, 3); np.fill_diagonal(a, pdiag(q, cx))
    tm = tri_mask(q, up); f = np.where(tm, a, 0)
    if di == 'U':
        np.fill_diagonal(f, 1); a = a.copy(); np.fill_diagonal(a, NAN)
    x = ints((m, n), cx, 3); F = opm(f, tr); p = mm(F, x) if sd == 'L' else mm(x, F)
    if op == 'trsm':
        al = rnd.choice((1., -1., 2., .5) + ((1j, -2j) if cx else ())); bi, bo = p / al, x
    else:
        al = scalar(cx); bi, bo = x, al * p
    check_limit(t, p * 16)
    A, la = store(a, o, 0, dt, tm); B, R, lb = outmat(bi, bo, 1, o, dt)
    d = dict(o=o, m=m, n=n, sd=sd, up=up, tr=tr, di=di, a=str(al), la=la, lb=lb)
    return d, run(t + op, [E(o), E(SD[sd]), E(UP[up]), E(TR[tr]), E(DI[di]), m, n, cs(al, t, dt), ('B', 0), la, ('B', 1), lb], [(A, A), (B, R)])
# ---------- extensions ----------
def omat(t, op):
    dt, cx = T[t]; o = layout(); m, n = dim(2), dim(2); tr = rnd.choice(('N', 'T', 'C', 'R')); al = scalar(cx)
    if m == 0 or n == 0: raise Skip
    a = ints((m, n), cx)
    r = al * {'N': a, 'T': a.T, 'C': a.conj().T, 'R': a.conj()}[tr]
    code = {'N': 111, 'T': 112, 'C': 113, 'R': 114}[tr]
    d = dict(o=o, m=m, n=n, tr=tr, a=str(al))
    if op == 'omatcopy':
        A, la = store(a, o, 0, dt); B, R, lb = outmat(r, r, 0, o, dt); d.update(la=la, lb=lb)
        return d, run(t + op, [E(o), E(code), m, n, cs(al, t, dt), ('B', 0), la, ('B', 1), lb], [(A, A), (B, R)])
    # in place: buffer large enough for both shapes; the final padding is not checked
    aa, rr = (a.T, r.T) if o == ROW else (a, r)
    la, lb = ldim(aa.shape[0]), ldim(rr.shape[0]); d.update(la=la, lb=lb)
    sz = max(la * aa.shape[1], lb * rr.shape[1])
    B = nanbuf(sz, dt); i, j = np.indices(aa.shape); B[i + la * j] = aa
    v = run(t + op, [E(o), E(code), m, n, cs(al, t, dt), ('B', 0), la, lb], [(B, B)])
    got = np.frombuffer((C.c_char * B.nbytes).from_address(LAST[0]), dtype=dt) if False else None
    return d, v
def geadd(t):
    dt, cx = T[t]; o = layout(); m, n = dim(2), dim(2); al, be = scalar(cx), scalar(cx)
    if m == 0 or n == 0: raise Skip
    a, c = ints((m, n), cx), ints((m, n), cx); r = al * a + be * c
    A, la = store(a, o, 0, dt); K, R, lc = outmat(c, r, be, o, dt)
    return dict(o=o, m=m, n=n, a=str(al), b=str(be), la=la, lc=lc), run(t + 'geadd', [E(o), m, n, cs(al, t, dt), ('B', 0), la, cs(be, t, dt), ('B', 1), lc], [(A, A), (K, R)])

# ---------- LAPACK routines that OpenBLAS implements itself (exact factorizations) ----------
def frun(name, args, bufs):
    f = raw(name + '_')
    if f is None: raise Skip
    f.restype = C.c_int
    info = INT(-999); keep = []
    pl = [AR[i].place(b[0]) for i, b in enumerate(bufs)]
    a2 = []
    for a in args:
        if isinstance(a, tuple): a2.append(C.c_void_p(pl[a[1]][0]))
        elif isinstance(a, str): q = C.create_string_buffer(a.encode()); keep.append(q); a2.append(q)
        elif isinstance(a, int): q = INT(a); keep.append(q); a2.append(C.byref(q))
        else: a2.append(a)
    if VERB: print('CALL', name, args, [p[2] for p in pl], flush=True)
    f(*a2, C.byref(info), C.c_size_t(1), C.c_size_t(1), C.c_size_t(1)) if name[1:] != 'laswp' else f(*a2)
    out = []
    if name[1:] != 'laswp' and info.value != 0:
        out.append(dict(buf='info', bad=1, first=0, last=0, got=info.value, want=0, kind='value'))
    for i, (b, ex) in enumerate(bufs):
        got = pl[i][1]
        if len(got) == 0: continue
        if got.dtype.kind == 'i': g, e = got, ex
        else: g = got.view(got.real.dtype); e = ex.astype(got.dtype).view(got.real.dtype)
        bad = (g != e) if g.dtype.kind == 'i' else ~((g == e) | (np.isnan(g) & np.isnan(e)))
        if bad.any():
            j = np.flatnonzero(bad); kind = 'nan' if np.isnan(g[j]).any() else 'value'
            if np.isnan(e[j]).any(): kind = 'wrote-outside'
            out.append(dict(buf=i, bad=int(bad.sum()), first=int(j[0]), last=int(j[-1]), got=float(g[j[0]]), want=float(e[j[0]]), kind=kind))
    return None, out, [p[2] for p in pl]
ITY = np.int64 if I64 else np.int32
def ldim_n():
    r = rnd.random()
    if r < .5: return rnd.randint(1, 60)
    if r < .85: return rnd.randint(1, 300)
    return rnd.randint(200, 900)
def nil_tri(n, up, cx, unit=False):
    """triangular matrix with a small exact inverse: D (I + N), N N = 0"""
    s = rng.integers(0, 2, n).astype(bool); N = ints((n, n), cx, 2) * (s[:, None] & ~s[None, :])
    N = np.where(tri_mask(n, up), N, 0); np.fill_diagonal(N, 0)
    d = np.ones(n) if unit else pdiag(n, cx); I = np.eye(n)
    return d[:, None] * (I + N), (I - N) / d[None, :]
def lap(t, op):
    dt, cx = T[t]; n = ldim_n(); up = rnd.choice('UL'); tm = tri_mask(n, up); d = dict(n=n, up=up)
    def pair(a, r, mask=None):
        st = rnd.getstate(); A, ld = store(a, COL, 0, dt, mask); rnd.setstate(st); R, ld = store(r, COL, 0, dt, mask); return A, R, ld
    if op in ('potrf', 'potf2'):
        if op == 'potf2': n = min(n, 150); tm = tri_mask(n, up); d['n'] = n
        L = np.where(tri_mask(n, 'L'), ints((n, n), cx, 1), 0); np.fill_diagonal(L, rng.choice([1., 2., 4.], n))
        a = mm(L, L.conj().T); check_limit(t, a * 16)
        A, R, ld = pair(a, L if up == 'L' else L.conj().T, tm); d['ld'] = ld
        return d, frun(t + op, [up, n, ('B', 0), ld], [(A, R)])
    if op in ('lauum', 'lauu2'):
        if op == 'lauu2': n = min(n, 150); tm = tri_mask(n, up); d['n'] = n
        a = np.where(tm, ints((n, n), cx, 3), 0); np.fill_diagonal(a, rng.integers(1, 4, n))
        r = mm(a, a.conj().T) if up == 'U' else mm(a.conj().T, a); check_limit(t, r)
        A, R, ld = pair(a, r, tm); d['ld'] = ld
        return d, frun(t + op, [up, n, ('B', 0), ld], [(A, R)])
    if op in ('trtri', 'trti2'):
        if op == 'trti2': n = min(n, 150); tm = tri_mask(n, up); d['n'] = n
        di = rnd.choice('NU'); a, r = nil_tri(n, up, cx, di == 'U'); d['di'] = di
        if di == 'U': a = a.astype(complex if cx else float); r = r.astype(a.dtype); np.fill_diagonal(a, NAN); np.fill_diagonal(r, NAN)
        A, R, ld = pair(a, r, tm); d['ld'] = ld
        return d, frun(t + op, [up, di, n, ('B', 0), ld], [(A, R)])
    if op == 'potri':
        a, ai = nil_tri(n, up, cx); r = mm(ai, ai.conj().T) if up == 'U' else mm(ai.conj().T, ai)
        # diagonal of a Cholesky factor is real and positive
        k = np.diag(a); s = (np.abs(k) / k); a = s[:, None] * a if up == 'U' else a * s[None, :]
        A, R, ld = pair(a, r, tm); d['ld'] = ld
        return d, frun(t + op, [up, n, ('B', 0), ld], [(A, R)])
    if op == 'trtrs':
        m = rnd.randint(1, 40); tr = rnd.choice('NTC'); di = rnd.choice('NU'); a = ints((n, n), cx, 2); np.fill_diagonal(a, pdiag(n, cx))
        f = np.where(tm, a, 0)
        if di == 'U': np.fill_diagonal(f, 1); a = a.copy(); np.fill_diagonal(a, 5)
        x = ints((n, m), cx, 2); b = mm(opm(f, tr), x); check_limit(t, b * 4); A, la = store(a, COL, 0, dt, tm); B, R, lb = pair(b, x); d.update(tr=tr, di=di, m=m)
        return d, frun(t + op, [up, tr, di, n, m, ('B', 0), la, ('B', 1), lb], [(A, A), (B, R)])
    m = max(1, rnd.choice((n, n, ldim_n()))); q = min(m, n); d = dict(m=m, n=n)
    if op == 'laswp':
        a = ints((m, n), cx); k1 = rnd.randint(1, m); k2 = rnd.randint(k1, m); ic = rnd.choice((1, 1, -1, 2, -2)); r = a.copy()
        p = rng.integers(1, m + 1, k2 - k1 + 1); ks = range(k2 - k1 + 1)
        for i in (ks if ic > 0 else reversed(ks)): r[[k1 - 1 + i, p[i] - 1]] = r[[p[i] - 1, k1 - 1 + i]]
        ip = np.full(k1 - 1 + len(p) * abs(ic) - abs(ic) + 1, 1, dtype=ITY); ip[k1 - 1 + np.arange(len(p)) * abs(ic)] = p; A, R, ld = pair(a, r); d.update(k1=k1, k2=k2, ic=ic, ld=ld)
        return d, frun(t + op, [n, ('B', 0), ld, k1, k2, ('B', 1), ic], [(A, R), (ip, ip)])
    # LU: |l_ij| < 1, so every pivot is unique; u_ii is a power of two
    L = np.where(np.arange(m)[:, None] > np.arange(q)[None, :], ints((m, q), cx, 1) / 4, 0); L[np.arange(q), np.arange(q)] = 1
    U = np.where(np.arange(q)[:, None] <= np.arange(n)[None, :], ints((q, n), cx, 2), 0).astype(complex if cx else float); U[np.arange(q), np.arange(q)] = pdiag(q, cx)
    a = mm(L, U); check_limit(t, a * 16); perm = np.arange(m); piv = np.array([rnd.randint(i, m - 1) for i in range(q)])
    # rows: LU = P_q ... P_1 A, so A = P_1 ... P_q LU, and the multipliers move with later swaps
    af = a.copy()
    for i in reversed(range(q)): af[[i, piv[i]]] = af[[piv[i], i]]
    F = np.where(np.arange(m)[:, None] > np.arange(n)[None, :], 0, 0).astype(U.dtype)
    F[:q] = U; F[:, :q] += L - np.eye(m, q)
    if op in ('getrf', 'getf2'):
        if op == 'getf2' and q > 200: raise Skip
        A, R, ld = pair(af, F); d['ld'] = ld
        return d, frun(t + op, [m, n, ('B', 0), ld, ('B', 1)], [(A, R), (np.zeros(q, ITY), (piv + 1).astype(ITY))])
    raise Skip

R = {}
def reg(n, f, *a):
    R[n] = lambda: f(*a)
for t in 'sdcz':
    cx = T[t][1]
    for op in ('axpy', 'axpby', 'copy', 'swap', 'scal', 'rot', 'asum', 'sum', 'nrm2', 'amax', 'amin', 'iamax', 'iamin') + (('axpyc', 'dotu_sub', 'dotc_sub', 'rscal') if cx else ('dot', 'imax', 'imin')):
        reg(t + op, l1, op, t)
    reg(t + 'gemv', gemv, t); reg(t + 'gbmv', gbmv, t); reg(t + 'geadd', geadd, t); reg(t + 'omatcopy', omat, t, 'omatcopy')
    for op in (('geru', 'gerc') if cx else ('ger',)): reg(t + op, ger, t, op)
    for op in (('hemv', 'hpmv', 'hbmv') if cx else ('symv', 'spmv', 'sbmv')): reg(t + op, symv, t, op)
    for op in (('her', 'her2', 'hpr', 'hpr2') if cx else ('syr', 'syr2', 'spr', 'spr2')): reg(t + op, syr, t, op)
    for op in ('trmv', 'tpmv', 'tbmv', 'trsv', 'tpsv', 'tbsv'): reg(t + op, trv, t, op)
    for op in ('gemm', 'gemmt') + (('gemm3m',) if cx else ()): reg(t + op, gemm, t, op)
    for op in ('symm',) + (('hemm',) if cx else ()): reg(t + op, symm, t, op)
    for op in ('syrk', 'syr2k') + (('herk', 'her2k') if cx else ()): reg(t + op, syrk, t, op)
    for op in ('trmm', 'trsm'): reg(t + op, trm, t, op)
for t in 'sdcz':
    for op in ('potrf', 'potf2', 'lauum', 'lauu2', 'trtri', 'trti2', 'potri', 'trtrs', 'laswp', 'getrf', 'getf2'): reg(t + op, lap, t, op)
reg('dsdot', l1, 'dsdot', 's'); reg('sdsdot', l1, 'sdsdot', 's')

names = [n for n in R if ONLY is None or n in ONLY]
seen, cnt, skipped = {}, {}, set()
t0 = time.time()
print(json.dumps(dict(core=core().decode(), config=cfg().decode(), procs=MAXT, seed=SEED)), flush=True)
case = int(os.environ.get('START', 0)) - 1
END = int(os.environ.get('END', 10 ** 12))
TRACE = open(os.environ['TRACE'], 'w') if 'TRACE' in os.environ else None
while time.time() - t0 < SECS and case + 1 < END:
    case += 1
    rnd.seed(SEED * 1000003 + case); rng = np.random.default_rng([SEED, case])
    n = rnd.choice(names); KEEP.clear()
    if TRACE:
        TRACE.seek(0); TRACE.write(f'{case} {n}            '); TRACE.flush()
    th = rnd.choice((1, 1, 2, 3, 4, 8)); th = min(th, max(MAXT, 1), int(os.environ.get('MAXTHREADS', 64))); setthr(th)
    try:
        d, (v, out, place) = R[n]()
    except Skip:
        skipped.add(n); continue
    except OSError as e:
        sig = (n, 'access violation')
        if sig not in seen:
            print(json.dumps(dict(case=case, routine=n, threads=th, error=str(e))), flush=True)
        seen[sig] = seen.get(sig, 0) + 1
        continue
    cnt[n] = cnt.get(n, 0) + 1
    for q in out:
        sig = (n, q['kind'], q['buf'], th > 1)
        seen[sig] = seen.get(sig, 0) + 1
        if seen[sig] <= 2:
            print(json.dumps(dict(case=case, routine=n, threads=th, place=place, **d, **{'!' + k: w for k, w in q.items()})), flush=True)
print(json.dumps(dict(done=True, core=core().decode(), calls=sum(cnt.values()), routines=len(cnt), missing=sorted(set(names) - set(cnt)), failures={' '.join(map(str, k)): f'{v}/{cnt.get(k[0], 0)}' for k, v in sorted(seen.items(), key=str)})), flush=True)
