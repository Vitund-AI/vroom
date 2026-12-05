#!/usr/bin/python3 -I
"""memsample.py PID PAGES [swapped]: write PAGES pages of PID's private memory, picked at
random from those it really holds in RAM, to stdout. Reads only; needs root."""
import os, random, struct, sys
pid, want = int(sys.argv[1]), int(sys.argv[2])
swapped = len(sys.argv) > 3 and sys.argv[3] == "swapped"  # only pages that are out on swap
spans = []
for line in open(f"/proc/{pid}/maps"):
    f = line.split()
    if "r" not in f[1] or f[1][3] != "p" or (len(f) > 5 and f[5] in ("[vvar]", "[vsyscall]", "[vdso]")):
        continue
    a, b = (int(x, 16) for x in f[0].split("-"))
    spans.append((a, b))
total = sum(b - a for a, b in spans) // 4096
pm = os.open(f"/proc/{pid}/pagemap", os.O_RDONLY)
mem = os.open(f"/proc/{pid}/mem", os.O_RDONLY)
out = sys.stdout.buffer
got = tries = 0
rng = random.Random()
while got < want and tries < want * 200:
    tries += 1
    k = rng.randrange(total)
    for a, b in spans:
        n = (b - a) // 4096
        if k < n:
            va = a + k * 4096
            break
        k -= n
    e = struct.unpack("Q", os.pread(pm, 8, va // 4096 * 8))[0]
    if e >> 61 & 1:  # a page of a file
        continue
    if not e >> (62 if swapped else 63) & 1:
        continue
    try:
        page = os.pread(mem, 4096, va)
    except OSError:
        continue
    if len(page) == 4096:
        out.write(page)
        got += 1
sys.stderr.write(f"pid {pid}: {got} pages from {tries} tries over {total * 4096 >> 20} MiB mapped\n")
