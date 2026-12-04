# vroom

Idle NVIDIA VRAM as a Linux block device: swap, scratch space, or a raw
device. One daemon per device copies between host memory and the card through
the CUDA driver API. `README.md` is the user-facing description and is kept
current; read it before changing behaviour.

## Layout

| Path | What it is |
|---|---|
| `vroom.c` | The whole daemon, one C file (~4100 lines). No build-time dependencies beyond libc and pthreads. |
| `vroomctl` | Bash front end: `add`, `remove`, `start`, `stop`, `list`, `stats`, `bench`, `selftest`. Writes `/etc/vroom/NAME.conf`, drives `vroom@NAME.service`. |
| `vroom@.service.in`, `vroom-sleep.service.in` | systemd units; `@SBINDIR@` is filled in by `make`. |
| `bench/swapbench.py` | Swap benchmark across backends (needs root). `bench/pagetouch.py` is its page-fault workload. |
| `packaging/` | Files for `make deb`. |
| `.github/workflows/check.yml` | CI: build with `-Werror`, `make check`, `shellcheck -S error vroomctl`. |
| `build/` | Ignored. Test binary, `check.log`, benchmark results (`swapbench*.jsonl`, `.log`). |

## Commands

```bash
make                 # build ./vroom and the unit files
make check           # 7 self-tests on a fake card under ASan/UBSan; no GPU, no root (~20 s)
sudo make install    # to /usr/local/sbin and /usr/local/lib/systemd/system
shellcheck -S error vroomctl
```

`make check` must pass before every commit. CI compiles with `-Werror`, so
build warnings are failures there. `build/` must not be on tmpfs: the spill
tests open their file with `O_DIRECT`.

One configuration by hand, as `make check` runs it:

```bash
ASAN_OPTIONS=detect_leaks=0 build/vroom-test --selftest --size 64 --compress 1.5
```

## How vroom.c is laid out

Sections are marked with `---- name ----` comments, in this order:

1. **CUDA driver API** resolved at run time with `dlopen("libcuda.so.1")`.
   `-DFAKE_CARD` swaps in `fk_*` functions backed by `malloc`, which is what
   the self-tests run on. zstd, LZ4 and libcrypto are also `dlopen`ed.
2. **VRAM** is allocated in 256 MiB chunks. `vram_rw` is a synchronous copy;
   `vram_send` queues an asynchronous copy on a stream, complete once
   `cu.StreamSynchronize(stream)` returns.
3. **Compressed store** (`--compress RATIO`): a log of 1 MiB segments. Each
   page is a record (32-byte `struct rec` header + data). Tables in RAM map
   page → record id → location. Identical pages share a record (keyed
   fingerprint). Everything stored is AEAD-encrypted. One lock, `cs.lock`.
4. **Plain encrypted device** (`--encrypt`, `ps_*`): fixed slots, no tables.
5. **NBD backend**, then **ublk backend** (`ublk_queue`, io_uring).
6. **Self-tests** (`selftest`, `selftest_compress`) and `main`.

Threads in a compressed ublk daemon: one thread per queue, 6 helpers
(`slow_reader`) for work a queue must not block on, one keeper
(`keeper_thread`: cleaning, compress-later, spill, rehydrate), plus stats and
signal threads.

### Request paths on a compressed device

- **Read**: `cs_read_send` (look up under the lock, queue copies) →
  one `StreamSynchronize` for the whole batch → `cs_read_done` (decrypt,
  decompress). Reads that touch the spill file go to helpers.
- **Write, normally**: `cs_write_send` seals the page uncompressed, reserves
  log space, queues the copy; after the wait `cs_write_done` makes the records
  visible. The keeper compresses them later (`squeeze_one`).
- **Write, when free segments are short** (`nfree <= ahead`), or on a device
  with `--spill`, or with `VROOM_NO_DEFER`: handed to a helper, `cs_write`
  compresses on arrival.

## Invariants that are easy to break

These each cost a debugging session. Keep them.

- **Bytes on the card before the tables say so, for every stream.** A
  synchronous `cuMemcpyHtoD` from ordinary (not page-locked) memory may return
  before a small copy is applied, and streams created non-blocking are not
  ordered against it. `log_append` therefore writes on the caller's stream and
  waits. Buffers that feed the card should come from `cu.MemAllocHost`.
- **A segment being read from is never reused.** `cs.busy[seg]` is raised
  under the lock in `cs_read_send` and dropped lock-free in `cs_read_done`;
  `log_next` never opens a busy segment.
- **A segment with records still arriving is never read by the keeper.**
  `cs.coming[seg]` covers the gap between `cs_write_send` and `cs_write_done`;
  `clean_one`, `squeeze_one` and `evict` skip such segments.
- **`idx_reserve` before writing, never between writing and `idx_insert`**
  (see its comment): a rebuild in between indexes a record twice.
- **In `ublk_queue`, classify each completion once.** Reads are answered
  before the batch's writes start, after which the kernel may reuse a tag;
  `iod[tag]` then describes a different request. Hence the `wmask` pre-pass.
- **A queue thread must not exit holding requests.** The kernel then cannot
  stop the device and only a reboot clears it. An unexpected completion error
  is `die()`, so that process exit lets the kernel fail the requests.
- **Spill order depends on segment age (`cs.seq`).** Anything that rewrites
  records makes them look new. This is why compress-later is off with
  `--spill`; an attempt to carry age through the rewrite was reverted.
- **Never call the libraries for the first time under memory pressure.**
  `ct_init` exercises compress/encrypt once at thread start for this reason.

## Conventions

- One C file, kernel-style formatting (tabs, 120 columns), `-Wall -Wextra`
  clean. No new build-time dependencies; optional libraries are `dlopen`ed.
- Comments are plain prose that say why, written for someone who has not seen
  the code. Match the existing voice; do not add comments that restate code.
- User-visible messages and the README avoid jargon and internal names.
- Commit subjects describe the change in plain words, e.g.
  `Compressed devices: answer the write first and compress afterwards`. The
  body says what changed and why, and quotes benchmark numbers when the
  commit is about speed.
- Report measurements with every run, not only the median; the compile
  benchmark has run-to-run spread of several seconds and day-to-day drift, so
  compare only within one benchmark invocation.

## Switches for experiments

Daemon options not exposed by `vroomctl add` are set by appending a line to
`/etc/vroom/NAME.conf` and restarting `vroom@NAME.service`.

| Variable | Effect |
|---|---|
| `VROOM_NO_BATCH=1` | Every copy waited for individually (pre-batching behaviour). |
| `VROOM_NO_DEFER=1` | Compress every write on arrival. |
| `VROOM_SQUEEZE_PCT=N` | Card fill at which compress-later starts (default 50). |
| `VROOM_ALGO=lz4` | LZ4 instead of zstd (`--algo`). |
| `VROOM_ZLEVEL=N` | zstd level (negative allowed) or LZ4 acceleration. |
| `VROOM_CIPHER=chacha20` | ChaCha20-Poly1305 instead of AES-256-GCM. |
| `VROOM_COUNT=1` | Count repeated writes (diagnostic). |

## Testing on a real card

`make check` uses a fake card and NBD, so it does not exercise ublk, real
CUDA stream ordering, or timing. After changing a request path, also test on
a GPU:

```bash
sudo vroomctl add vtest --size 1024 --raw --compress --ratio 3
sudo python3 bench/verify.py /dev/ublkbN 32 40     # N from /etc/vroom/vtest.conf
sudo grep -E 'REREAD|MENDED|UNREADABLE' /run/vroom/ublkbN.stat
sudo vroomctl remove vtest
```

- Use `--raw` for test devices. The default is `--swap`, which the kernel then
  owns: direct writes fail with "Text file busy".
- `bad 0` from `verify.py` is necessary but not sufficient: `REREAD` must stay
  0 too. A non-zero value means a read saw stale bytes and was retried.
- Always give test commands a `timeout`. A daemon bug shows up as a hang.
- Remove test devices when done and confirm with `ls /dev/ublkb*`.

Benchmark (about 5 minutes per backend with 3 runs):

```bash
sudo python3 bench/swapbench.py --runs 3 --workloads compile,touch \
    --backends vroom,vroom-now,vroom-plain --out build/swapbenchN.jsonl
```

## Known issues

- The 64 MiB spill self-test fails intermittently when pinned to one core
  (`taskset -c 0`) with "writes did not resume once the spill worked again".
  It predates compress-later (fails on `b0d9ae5` too) and is not diagnosed.
  It could fail CI occasionally.
- Compress-later is disabled on devices with `--spill`.
- `vroomctl add` has no `--algo` or zstd-level option; those are config-file
  only.
