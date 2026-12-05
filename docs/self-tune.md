# Self-tuning: a design note

Status: direction agreed 2026-12-05; steps 1 and 2 built (pull request 4). Step 2 does not yet count pages compressed and soon discarded.

## The problem

vroom has several numbers fixed in the source that were chosen on two
machines (a Ryzen 9 9900X with an NVMe SSD, RTX 3070 and RTX 4090). The
right value of each depends on the machine: how fast the CPU compresses,
how fast the card copies, how fast the spill disk reads one page and one
megabyte. On a different machine a fixed value can be badly wrong. The
read-ahead from the spill file was: on a SATA SSD with four readers it made
reading back three times slower than having none (110 s against 38 s),
while on NVMe it made no difference worth the name.

The aim is that a device set up with no options is close to the best
configuration for the machine it is on, and that the person can see what
was chosen and why, and overrule it.

## What could be tuned

| Setting | Today | Depends on | How it would be found |
|---|---|---|---|
| Read-ahead from the spill file | adaptive since 0.6.0; `VROOM_NO_READAHEAD` | disk: time of a 1 MiB read against a 4K read; number of readers | measured while running (done); a slow disk could have it off from the start |
| Compressor and level | zstd level 1; `--algo lz4`, `--zlevel` | CPU speed against the card's copy speed; how well the data compresses | not tuned: settled by the survey below |
| Compress on arrival or afterwards | afterwards without a spill, on arrival with one | CPU to spare; whether there is a spill | follows from the two above |
| Queues / threads | 1 queue (ublk), 4 connections (NBD); `--threads` | whether the driver serialises copies on this card and driver version | timed at setup |
| Spill water marks | 90% and 70%; `--high`, `--low` | how bursty writes are; how fast the disk takes them | observed while running |
| When to start compressing (`squeeze_pct`) | card half full | how fast pages are overwritten or discarded | observed while running |
| Free segments kept in hand (`ahead`, `spare`) | 1/32 and 1/8 of the card | write rate against cleaning rate | observed while running |
| Promised size (`--ratio`) | 1.5, or 2.2 with a spill | how well this machine's swap compresses | cannot be changed on a live device; advice only |

Not to be tuned: anything that affects what is safe. The cipher, the
integrity check, single-copy matching, the refusal of writes when full and
the precautions against deadlock stay as they are whatever a tuner finds.

## Two ways to do it

**At setup.** `vroomctl tune NAME` (and `vroomctl add --tune`) measures the
card and the spill disk for some tens of seconds and writes what it chose
into `/etc/vroom/NAME.conf`, with a comment line per value saying what was
measured.

- For: simple; the result is a file a person can read, edit and keep; the
  daemon gains no new behaviour; easy to test, since a measurement in gives
  a setting out.
- Against: it measures a quiet machine with made-up data, not the workload.
  It is right for what depends only on hardware and wrong for what depends
  on how the device is used. It goes stale if the disk or the driver
  changes.

**While running.** The daemon measures as it works and adjusts itself, as
the read-ahead now does.

- For: it follows the real workload and keeps up with change.
- Against: harder to test and to explain when it does the wrong thing; a
  rule that feeds on its own effect can swing (the first adaptive
  read-ahead settled at break-even by its own cost model and was still
  twice as slow as it should have been, until it was made to need paying
  twice over). Every such rule needs a bound, a visible state in `vroomctl
  stats`, and a switch to turn it off.

## Proposal

Both, each for what it suits, in three steps. Each step is useful alone.

**Step 1: `vroomctl tune` for what depends on hardware.** No change to the
daemon beyond options it already has.

1. *Measure.* Extend `vroom --bench`/`--selftest` with a short probe that
   prints, as `KEY=value` lines: the card's copy time for 4K and for 1 MiB;
   the compressors' speed and ratio on sample pages (zstd levels 1 and 3,
   LZ4); the spill disk's time for a 4K read, a 1 MiB read and a 1 MiB
   write with direct I/O; throughput with one queue and with several.
   Sample pages: synthetic by default; with `--sample-swap`, pages read
   from a file the person supplies, since reading live swap needs care and
   is a separate question.
2. *Choose.* `vroomctl` turns those into settings by rules written down in
   one place, for example:
   - LZ4 if zstd level 1 on this CPU is slower than the card's copy by more
     than some factor, otherwise zstd;
   - read-ahead off from the start if a 1 MiB read costs more than N 4K
     reads;
   - the queue count that measured fastest, if it beat one queue by more
     than the noise.
3. *Record.* The values go into the `.conf` with the measurement beside
   each. `vroomctl tune NAME --dry-run` prints them and changes nothing.
   A value the person has set by hand is kept and reported, not replaced.

Needs: `vroomctl` options for what today is only an environment variable
(`VROOM_ALGO`, `VROOM_ZLEVEL`, `VROOM_NO_READAHEAD`), so that there is one
documented name for each.

**Step 2: show what the running device would like changed.** `vroomctl
stats` gains a few lines of advice from counters that already exist or are
cheap: writes that waited for room (water marks too high, or the disk too
slow), pages spilled and brought straight back (marks too close), pages
compressed and then discarded soon after (`squeeze_pct` too low), the
ratio achieved against the ratio promised. Advice only: nothing changes
itself. This is where it is found out whether the fixed values are wrong
in real use, which the roadmap already made the condition for learning the
water marks.

**Step 3: adjust while running, only where step 2 showed a need.** One
setting at a time, each with: a range it cannot leave, a slow rate of
change, its present value in `vroomctl stats`, and a switch that fixes it.
The water marks are the likely first.

## What it costs and what could go wrong

- A probe that writes to the spill disk must use only a file it has made,
  never an existing one, and never a whole disk unless it is the device's
  own labelled spill disk and the device is stopped.
- The probe needs VRAM and must refuse, not shrink a running device, if
  there is not enough free.
- Rules chosen on three machines (the two above and a Ryzen 7 1700X with a
  SATA SSD) may be wrong on a fourth. The measurements are kept in the
  `.conf` so that a wrong choice can be seen and reported.
- Timings on a busy machine mislead. The probe should repeat each
  measurement and say when they disagree.

## Decided (owner, 2026-12-05)

1. **Opt-in.** A plain `vroomctl add` does not tune. Two flags at create
   time:
   - `--tune-once`: measure and choose when the device is added, and never
     again unless `vroomctl tune NAME` is run by hand;
   - `--auto-tune`: the same, and measured again by itself at the next
     start after the NVIDIA driver version or the spill disk has changed.
   `vroomctl tune NAME` does it for a device that already exists.
2. **Advice in `vroomctl stats` is wanted** (step 2), ahead of anything
   that adjusts itself.
3. **Synthetic sample data** for choosing a compressor, shaped on what has
   been observed: real swap from a host running several VMs compressed 2.2x
   to 2.5x with one page in eight a copy of another, which is what the
   self-test's data already is. A survey of real swap on the two test
   machines can refine it later.
4. **Out of date** is handled by the flag chosen at create time (1).

## Survey of real pages (2026-12-05)

Decision 3 said a survey could refine the sample. It was done on the host
of six VMs, with `vroom --probe --probe-sample` and `bench/memsample.py`.
Figures are for pages that are neither zeros nor copies:

| Pages | zeros | copies | zstd level 1 | LZ4 |
|---|---|---|---|---|
| four VMs, in RAM (200,000) | 11.7% | 6.7% | 2.84x, 8.8 us | 2.14x, 3.9 us |
| a VM running tests, in RAM (40,000) | 5.0% | 3.2% | 2.66x, 8.6 us | 2.06x, 3.8 us |
| the same VM, swapped out by the kernel (40,000) | 0.5% | 3.3% | 2.26x, 8.2 us | 1.82x, 3.7 us |

What follows from it:

- **The compressor comes off the list of things to tune.** LZ4 is twice as
  quick on real pages, not six times, and stores a quarter more. zstd level
  1 stays; level 3 gains 2% for 11% more time.
- **What the kernel swaps out compresses worse than what is in RAM**, and
  has almost no pages of zeros (the kernel does not write those to swap).
  2.26x, or 2.35x counting copies, agrees with the 2.2x to 2.5x seen in
  five days of real use. One page in six does not compress at all.
- **The made-up sample is not representative** (LZ4 beats zstd on it). It is
  still used to time the card and for nothing that depends on ratio. A
  default `--ratio` of 2.2 with a spill is about right; 1.5 without one is
  cautious, which is what it should be.
- One VM, one workload, one run. The per-VM spread in RAM was 2.34x to
  3.31x.
