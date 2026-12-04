import os, sys, mmap, threading, random, hashlib, time
dev, nthreads, secs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
fd0 = os.open(dev, os.O_RDWR | os.O_DIRECT)
size = os.lseek(fd0, 0, os.SEEK_END); nblk = size // 4096
bad = [0]; ops = [0]
def pat(blk, ver, n):
    return b"".join(hashlib.blake2b(b"%d.%d" % (blk + i, ver), digest_size=64).digest() * 64 for i in range(n))
def run(t):
    fd = os.open(dev, os.O_RDWR | os.O_DIRECT)
    rng = random.Random(t); ver = {}
    lo = nblk * t // nthreads; hi = nblk * (t + 1) // nthreads - 64   # own region, so versions are known
    m = mmap.mmap(-1, 64 * 4096)
    end = time.time() + secs; n = 0
    while time.time() < end:
        b = rng.randrange(lo, hi); k = rng.choice([1, 1, 1, 2, 8, 64])
        if rng.random() < 0.5:
            v = rng.randrange(1 << 30)
            m[:k * 4096] = pat(b, v, k)
            os.pwritev(fd, [memoryview(m)[:k * 4096]], b * 4096)
            for i in range(k): ver[b + i] = (v, b, i)
        else:
            os.preadv(fd, [memoryview(m)[:k * 4096]], b * 4096)
            for i in range(k):
                got = m[i * 4096:(i + 1) * 4096]
                if b + i in ver:
                    v, b0, i0 = ver[b + i]
                    want = pat(b0 + i0, v, 1)
                else:
                    want = None
                if want is not None and got != want: bad[0] += 1
        n += 1
    # final pass over everything written
    for blk, (v, b0, i0) in ver.items():
        os.preadv(fd, [memoryview(m)[:4096]], blk * 4096)
        if m[:4096] != pat(b0 + i0, v, 1): bad[0] += 1
    ops[0] += n
ts = [threading.Thread(target=run, args=(t,)) for t in range(nthreads)]
[t.start() for t in ts]; [t.join() for t in ts]
print("ops", ops[0], "bad", bad[0]); sys.exit(1 if bad[0] else 0)
