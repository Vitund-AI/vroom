# Self-tuning: a design note

Status: proposal, nothing built. Written 2026-12-05.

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
| Compressor and level | zstd level 1; `--algo lz4`, `--zlevel` | CPU speed against the card's copy speed; how well the data compresses | timed on sample data at setup |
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

## Open questions

1. Should `vroomctl add` tune by default, or only when asked? By default
   makes a plain `add` take longer (how long is acceptable?) and makes two
   machines behave differently with the same command.
2. Is advice in `stats` (step 2) wanted, or should the daemon simply
   adjust?
3. Sample data: is synthetic good enough for choosing a compressor, or is
   reading a sample of real swap worth the care it needs?
4. Should a tune be redone by itself when the driver version or the spill
   disk changes, or only reported as out of date by `vroomctl list`?
