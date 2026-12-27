# CUDA postprocessing on pupspark, 2026-12-26

## End-to-end wall time

Each run processed one annotated capture on the GB10, from process start
through the last output write. This includes motion and exposure estimation,
all full-resolution linear DNGs and JPEGs, the stack, and diagnostics.

| Capture | Rows at 4096 px high | Python | Previous CUDA | Adaptive CUDA | Python / adaptive |
| --- | ---: | ---: | ---: | ---: | ---: |
| CR400BF, 2026-12-20-08-14-29 | 3 × 26,764 | 171.69 s | 29.04 s | 26.29 s | 6.53× |
| CR400AF-AZ, 2026-12-19-08-13-36 | 6 × 26,563 | 341.28 s | 46.85 s | 47.30 s | 7.22× |
| CR400AF-S, 2026-12-20-07-00-27 | 5 × 38,513 | 450.33 s | 62.72 s | 71.98 s | 6.26× |

Across all three captures, total time fell from 963.30 s in Python to
145.57 s with adaptive CUDA, a 6.62× speedup. The previous CUDA runs
totaled 138.61 s. The largest increase was 9.26 s for the AF-S, which
previously skipped the noise filter.

These are single completed runs on a shared machine. Other jobs were
keeping the GPU around 95% busy. The AF-S sampling rate varied from
39 to 61 tiles per second even within the previous CUDA run. The timings
include contention and cannot isolate the cost of filtering.

## Reproduction

- Use `134b2b0` for the last Python implementation, `9986626` for the previous
  CUDA implementation, and `382a646` for adaptive CUDA.
  Build each CUDA revision separately in Release mode for architecture 121.
- Use the same Python 3.12 environment and set `OPENBLAS_NUM_THREADS`,
  `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to 2. Copy the inputs to local
  NVMe before timing. Leave the operating system page cache in place.
- Run `python python/postprocess.py CAPTURE --output-dir EMPTY_DIRECTORY`
  in a fresh process with a separate destination for each run. For the BF
  and AF-AZ add `--justify --justify-padding original`. For the AF-S add
  `--pad-output-to-equal-widths`. Add `--low-light` only on the AF-AZ
  with the two older implementations.

## Image checks

The AF-AZ and CRH2A (2026-12-20-08-27-49) both used analog gain 20.
Their metered 98th percentiles were 16,267 and 59,143 counts respectively.
A fixed gain threshold would group them together despite the difference in
exposure. The new filter uses the noise estimate in relation to display
brightness and local contrast.

On the first full-size JPEG of the BF and AF-AZ, we sampled a flat body
panel and nearby lettering. The table compares the previous CUDA treatment with automatic
development. Values are in 8-bit grayscale codes.

| Capture | Panel variation, previous → automatic | Lettering edge contrast, previous → automatic |
| --- | ---: | ---: |
| CR400BF | 1.31 → 1.08 | 54 → 54 |
| CR400AF-AZ | 0.98 → 1.22 | 13 → 13 |

For both measurements the vertical range was [2125, 2295). The horizontal
origin was 8550 for the BF and 13760 for the AF-AZ. Within [150, 660)
relative to that origin, take horizontal differences 12 pixels apart to
reduce the effect of interpolation, divide by √2 and take the median of
the row standard deviations. Within [1010, 1980) take the 99.6th percentile
of absolute one-pixel horizontal differences. These are local checks and
include surface texture and JPEG compression.

Thirteen of the fourteen DNGs had identical hashes between CUDA versions.
The only differing samples were in the 73 randomly padded columns on the
left of the first AF-S row. All captured linear pixels matched.
