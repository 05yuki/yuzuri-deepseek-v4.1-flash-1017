"""The row store with the cache taken at open: rows equal a plain pread (miss, then hit), and the whole cache is
resident when open returns. Usage: python3 row_store_populate_test.py <librow_store.so> <shard> <rows> <woff> <soff>"""
import ctypes as C, random, sys, time

so, path, rows, woff, soff = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
P, U = C.c_void_p, C.c_uint64
lib = C.CDLL(so)
lib.row_store_open.argtypes = [C.c_char_p, U, U, U, U, C.c_int]; lib.row_store_open.restype = P
lib.row_store_range.argtypes = [P, U, U]; lib.row_store_lookup.argtypes = [P]; lib.row_store_close.argtypes = [P]


class Work(C.Structure):
    _fields_ = [("store", P), ("ids", P), ("weights", P), ("scales", P), ("count", U)]


def rss_kb():
    for line in open("/proc/self/status"):
        if line.startswith("RssAnon"):
            return int(line.split()[1])


budget = 1 << 30
r0, t0 = rss_kb(), time.perf_counter()
st = lib.row_store_open(path.encode(), rows, woff, soff, budget, 0)
assert st, "open failed"
dt, grew = time.perf_counter() - t0, rss_kb() - r0
cache_kb = budget // (264 + 8) * 264 // 1024
print(f"open {dt:.2f} s, RssAnon +{grew} kB, cache {cache_kb} kB")
assert grew >= cache_kb, "the cache is not resident after open"
lib.row_store_range(st, 0, rows)
n = 256
ids = [random.randrange(rows) for _ in range(n)]
arr = (C.c_int64 * n)(*ids); w = (C.c_uint8 * (n * 256))(); s = (C.c_uint8 * (n * 8))()
work = Work(st, C.addressof(arr), C.addressof(w), C.addressof(s), n)
with open(path, "rb") as f:
    for rep in ("miss", "hit"):
        t0 = time.perf_counter(); lib.row_store_lookup(C.addressof(work)); ms = (time.perf_counter() - t0) * 1e3
        for i, rid in enumerate(ids):
            f.seek(woff + rid * 256); assert bytes(w[i * 256:(i + 1) * 256]) == f.read(256), (rid, "weight")
            f.seek(soff + rid * 8); assert bytes(s[i * 8:(i + 1) * 8]) == f.read(8), (rid, "scale")
        print(f"{rep}: {n} rows exact, {ms:.2f} ms")
lib.row_store_close(st)
print("ROW STORE POPULATE TEST OK")
