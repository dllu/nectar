Nectar
====

![Shinkansen N700A](https://upload.wikimedia.org/wikipedia/commons/thumb/5/56/Line_scan_photo_of_Shinkansen_N700A_Series_Set_G13_in_2017%2C_car_01.png/1280px-Line_scan_photo_of_Shinkansen_N700A_Series_Set_G13_in_2017%2C_car_01.png)

![Caltrain](https://i.dllu.net/caltrain317_4c6c80561b5156c3.jpg)

Nectar records passing trains with an Alkeria NECTA line-scan camera.
On the Jetson touchscreen you can [inspect raw frames](#review-captures),
[process a capture](#processing-from-the-touchscreen) and zoom from the
whole train down to the lettering on a cab.

![The Jetson viewer at 78% zoom, showing the blue cab stripe and CRH2A-4070 lettering](docs/screenshots/crh2a-cab.webp)

## Prerequisites

1. Alkeria Necta USB3 camera with proprietary binary drivers version 1.11. If you are using Arch Linux, you can install them using the PKGBUILD in the `arch-linux` directory. If on Ubuntu, just install using the deb file that you download from the Alkeria Download Area.
2. [imgui](https://github.com/ocornut/imgui) 1.91.9 and above
3. SDL2
4. libjpeg-turbo development files for the capture UI (`libjpeg-turbo8-dev` on Ubuntu)

## Capture with a measured dark reference

The Jetson application uses video mode 1 and the 12-bit ADC. It verifies
zero DSNU (dark offsets), unity PRNU (pixel gains) and unity digital gain
in volatile camera memory before acquisition. It retains the sensor's
analog black offset and leaves camera flash alone. Each `imNNNNNN.bin`
has 256 consecutive pairs of 4096-pixel lines, little-endian Raw16 with
the 12 useful bits left aligned. Calibration and display processing leave
these files untouched.

The toolbar shows live temperatures in °C during capture, recording and
review. **Camera** is the current NECTA reading. **Dark ref** shows the
temperature when the selected dark was measured. The Jetson readings show
CPU, GPU and the hottest available SoC sensor. A dash means no recent
reading is available.

![Capture controls showing the Raw16 black offset, shutter, gain and live temperatures](docs/screenshots/capture-controls.png)

Here the camera has warmed to 48 °C since the dark reference was measured
at 44 °C. The amber **Recalibrate** warning flags that difference.

1. Let the camera reach operating temperature. Select a shutter and CDS
   setting. The default is 100 µs (1000 ticks), CDS on and analog gain 10.
   The **100 us** button restores that shutter after a slider change.
   For trains moving at the apparent speeds of the December 2026 examples,
   100 µs limits motion to roughly two full-resolution pixels. More light
   or a wider aperture can help keep the shutter short.
2. Fully cover the lens. Choose **Calibrate dark** and then **Current gain**
   or **All gains 0-20**. Leave the cap on until the confirmation appears.
   A sweep covers the selected CDS setting and shutter. Repeat with CDS off
   if needed. Cancel stops after the current gain and retains completed profiles.

   ![Lens cap calibration dialog with the current shutter and gain, single-gain calibration and a full gain sweep](docs/screenshots/dark-calibration.png)

3. Remove the cap. Check the four live R, G1, G2 and B histograms. Each
   counts all 4096 ADC codes, with a logarithmic count scale and exact
   percentages at 0 and 4095. The preview subtracts the selected reference
   for display. Both histograms and saved files use the original samples.
   Choose the lowest gain that gives adequate signal while protecting
   important highlights. The 4095 indicator only measures ADC saturation
   for new uncorrected captures. Legacy files may saturate at lower codes.
4. Record as usual. The application keeps profiles in
   `~/pictures/linescan/.dark/` and copies the selected profile into each
   recording. Transfer the whole recording directory, including
   `capture_settings.txt` and `dark_profile.txt`. Metadata includes the
   read-back settings, camera serial, temperature, profile ID, line-period
   register, complete block count and lost-frame count. When at least two
   blocks were saved, `measured_line_period_ns` is the mean host arrival
   interval per line pair. USB jitter and dropped frames can affect it.

Each dark uses 1,024 line pairs per site and a separate 512-pair check.
The camera app rejects zeros, site means above 640 native ADC counts
and validation RMS drift above four counts. A dim light leak can still
bias a measurement. The library matches serial, analog black offset, CDS
and analog gain, with fixed 12-bit ADC and unity digital gain. It prefers
the selected shutter, then the nearest available shutter. A repeat at the
same settings replaces that library entry. Previous recordings retain
their own copies. Recalibrate if **Nearest** appears, if the temperature
warning appears (difference over 3 °C), or after a change of conditions.
Without a matching dark the camera can still record. The UI flags this
and postprocessing warns that the black pedestal remains.

## Review captures

Open **Review captures** on the touchscreen. A capture is marked
**Processed** when `raw/<capture>_stack.jpg` exists in the capture root.
The list and the open capture check for new or replaced stacks once a second.

![Two processed captures with View raw and View stack buttons, followed by two raw-only captures](docs/screenshots/capture-list.png)

**View raw** opens the sensor frames. Use **Frame** to find the subject
and **Zoom preview position** to move the magnified strip. Frame 22 of
this CRH2A capture shows the windscreen crossing the sensor. The four
histograms below the strip show the recorded values for each Bayer phase.

![CRH2A frame 22 with the windscreen enlarged below the full sensor strip and four color histograms](docs/screenshots/raw-frame.webp)

**View stack** fits the whole train on screen. Drag to pan, pinch or scroll
to zoom, or use **+** and **-**. Double-tap a detail to see it at **1:1**
and double-tap again to return to **Fit**. Tap **Raw frames** to return to
the same frame and zoom position.

![All eight cars of CRH2A-4070 in four rows with the central gangways aligned](docs/screenshots/crh2a-stack.webp)

The viewer loads an overview first, then decodes the visible area at higher
resolution after you stop moving. This lets you inspect stacks larger than
the GPU's texture limit.

## Postprocess

Build the [native renderer](#building-the-native-renderer) once on each CUDA
host. Both the launcher and the Python entry points use this same pipeline.

```sh
build/cuda/nectar-postprocess /path/to/capture
```

The old `python/preview.py` command and `import preview` remain available.
For a new recording with a measured dark, the processor subtracts the
8,192 site means in signed floating point before motion, jitter, white
balance, resampling and output. The speed editor and swing tools also
read the reference. The estimated legacy row and clipped-shadow corrections
are skipped when using a measured dark. Old recordings follow the original
pipeline. Applying a new dark to old files would subtract black twice.

Each profile is a text header of `key=value` lines followed by
`mean_u16 sigma_u16` and 8,192 rows in physical line order. Mean and sample
standard deviation use stored 16-bit units. Divide by 16 for ADC counts.
To supply a matching reference for an uncalibrated new recording, pass
`--dark-profile /path/to/profile.txt`. To inspect the uncorrected data,
use `--no-dark`. The processor checks capture identity and sensor settings
and rejects a missing or mismatched declared profile.

### CUDA on the Jetson and desktop

From the repository on a machine with the CUDA build installed, run

```sh
build/cuda/nectar-postprocess 2026-12-20-08-14-29 --justify --justify-padding original
build/cuda/nectar-postprocess 2026-12-20-07-00-27 --pad-output-to-equal-widths
build/cuda/nectar-postprocess 2026-12-20-08-27-49 --pad-output-to-equal-widths
build/cuda/nectar-postprocess 2026-12-19-08-13-36 --justify --justify-padding original
```

The launcher runs `python/postprocess.py` using the interpreter selected at
build time. For an unannotated capture, pass just the capture directory.
Short capture names use `/mnt/dataz/pictures/linescan` where available and
`~/pictures/linescan` on the Jetson. Final images default to the `raw`
subdirectory of that root. Use `--output-dir` to keep a separate copy.

#### Processing from the touchscreen

In [Review captures](#review-captures), tap **Postprocess** from either
the raw frame or the stack.
JPEG processing adjusts to the measured noise and highlights. When a capture has
`speed_constraints.json`, **As annotated** uses its existing cuts. **Pad ends**
fills the short outer rows. **Justify rows** adjusts the interior sampling
grid and extends the ends with original background where available. Use
justification only for physically equal interior spans. Both padding options
require annotated cuts.

![CUDA postprocessing dialog for the CR400AF-AZ with Justify rows selected](docs/screenshots/cuda-layout.webp)

Tap **Start** to process the whole capture. Progress and **Cancel job** stay
available from the review and list screens. The job pauses during recording
and dark calibration, and resumes afterward. Quitting cancels an active job.
A successful run replaces this capture's DNGs, JPEGs and stack in `raw/`
beside the capture directories. Existing XMP edits follow the chunk numbers,
so check crops and local adjustments after changing cuts.

#### Processing stages

CUDA measures integer and fractional green displacements, C++ integrates
the fitted log-speed spline, and CUDA samples the green plane for skew.
The native renderer reads Raw16 tiles, subtracts measured dark offsets,
applies flat-field, column and row corrections, compensates pitch and skew,
integrates the moving aperture, and fuses the aligned green taps. It recovers
legacy clipped shadows before quantizing linear camera RGB. A second pass
denoises the linear samples for both exports and applies color, sharpening
and sRGB encoding to JPEGs. Neighboring samples extend across tile boundaries. Python still
coordinates the job, estimates calibration and motion models, fits splines
and annotations with SciPy, and handles metadata, encoding and file replacement.
Small floating-point differences in speed estimates can shift the precise
position of sharp edges. Random edge padding can differ on every run.

Pass `--profile` to print elapsed time and cumulative Raw16 read calls and
bytes at each stage. The counts include reads served by the operating
system's page cache. Run one job at a time on the Jetson. A command with
multiple captures processes them in sequence. One background writer saves
the DNG while the stack preview is reduced, then encodes the row JPEG
as the next row is sampled. Stack rows use a temporary file with explicit
writes and a sequential read for the final JPEG encode.

#### Building the native renderer

Use CMake 3.18 or later, a C++17 compiler, Python development headers and
the CUDA toolkit. The camera SDK and display libraries are only required
when building the capture UI. The Orin Nano build uses CUDA 12.6 and
architecture 87. On the GB10 use CUDA 13 and architecture 121.

```sh
export PATH=/usr/local/cuda/bin:$PATH
uv sync --frozen --group cuda
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release \
  -DNECTAR_CAPTURE=OFF -DNECTAR_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build/cuda -j2
PYTHONPATH=python .venv/bin/python -m unittest -v test_cuda_renderer
```

For a headless install, the interpreter can instead be a dedicated environment
with NumPy 2, SciPy, Bottleneck, LZ4, Matplotlib, Pillow, tifffile, tqdm,
`opencv-python-headless>=4.13` and pybind11. Set `Python_EXECUTABLE` to
that interpreter. The deployed Jetson uses `build/postenv/bin/python`.
The camera UI can be built separately. It looks for the launcher in
`build/cuda/` by default, or its own build directory when built with
`-DNECTAR_CUDA=ON`. Set `-DNECTAR_POSTPROCESS=/absolute/path/to/nectar-postprocess`
when configuring the camera build to use a different launcher.

## Flat-field experiment

Aim at a uniform, diffuse, evenly illuminated target that fills the sensor.
Use steady light, focus, aperture and lens position. With a matching dark
at each gain, record at least four complete blocks for every CDS and gain
combination to compare. Keep light and exposure fixed across the comparison
and avoid clipped samples. Check the four plane statistics for temporal
signal-to-noise, edge falloff and local site variation.

```sh
uv run python python/flat_field.py /path/to/flat1 /path/to/flat2
uv run python python/flat_field.py /path/to/flat1 --output lens.npz
uv run python python/postprocess.py /path/to/capture --flat-field lens.npz
```

The optional NPZ contains per-site signal and noise in 12-bit counts and
multipliers for response correction. The processor checks camera and gain
compatibility and applies the multipliers after dark subtraction. The
two greens share a target. A common scale caps the largest multiplier at
one to preserve DNG headroom, so linear values may be lower. The target's
lighting pattern is part of the reference. Use a new flat after changing
optics or aperture, and leave this option off for an unverified reference.

## Previewing slow subjects

Run `python/postprocess.py` as usual. The preview probes the displacement between
the two green planes at powers-of-two column strides and uses the selected
scale for motion detection, speed correlation, and skew estimation. If there
are too few supported measurements, it doubles the stride and tries again.
The fitted step and reconstruction aperture are expressed in original Bayer
columns. A slow subject therefore contributes multiple original exposures to
each full-resolution output pixel.

The first pass reads Raw16 frames sequentially. It also gathers level and row
statistics and retains the reduced green image for the stripe mask when the
bin boundaries align. On Linux the raw cache defaults to a third of available
memory. If frames exceed this budget, the processor tries lossless LZ4
compression and rereads uncached frames as needed. Use `--raw-cache-gib 1`
to set a 1 GiB budget or `--raw-cache-gib 0` to disable the capture-wide
cache. A small working set still covers adjacent tile overlaps. Allow extra
memory for analysis, one full-resolution print row, and JPEG buffers.

## Speed-constraint annotations

The raw speed-constraint editor displays the Bayer-binned capture and autosaves
circle, equal-width, and sequence-cut annotations beside the raw data:

```sh
uv run python python/speed_constraints.py /path/to/capture
```

Use the column selector in the toolbar to show all columns or one in every
2, 4, 8, and so on. You can also start with `--column-stride 8`. The default
detail window spans 4096 displayed columns, so at 1/8 it covers 32,768
original Bayer columns. Click the navigator to center the window. The editor
reads each raw frame once at startup and keeps the complete Bayer-binned RGB
image in RAM (three bytes per pixel). Seeking and changing the display stride
use that image directly.
The navigator wraps into multiple rows as needed, and its divider can be
dragged vertically. Use Left/Right to slide by 256 displayed columns,
Ctrl+mouse-wheel to zoom, F to enable persistent fitting, F8 to hide the
navigator, and F9 to hide
the annotation panel. Fit mode is enabled initially and refits whenever the
window is resized; manual zoom or 100% mode disables it. The **Rotate 180°**
checkbox rotates both detailed and
navigator views without changing saved coordinates; it starts checked for
pre-2026 captures and unchecked for 2026-and-later captures so both camera
mounting eras appear upright. The default output is `speed_constraints.json`
in the capture directory; an existing file is loaded when the tool starts.

`postprocess.py` loads that file automatically. Circle and equal-width annotations
refine the correlation-derived speed spline without changing its direction,
using a fixed, uniformly spaced spline basis. Each equal-width group has a
jointly fitted common output width. The default dimension uncertainty is 2.5 displayed
pixels. For example, at 1/8 it is 20 Bayer columns horizontally and 2.5 Bayer
rows vertically. The editor records the stride for each annotation and saves
its coordinates at the original Bayer scale. Older annotations use stride 1.
For a measured ellipse, an optional positive `dimension_sigma_pixels` on the
circle in JSON sets the uncertainty of each diameter in displayed pixels.
Resizing the ellipse by hand restores the default.

Sequence positions replace motion-region detection and define one output
DNG/JPEG per adjacent pair. The first and last positions also bound speed
fitting: only complete correlation windows inside those bounds are eligible.
Featureless background windows are rejected as undefined unless they contain
both real horizontal structure and an absolute, distinct correlation peak, so
padded background cannot pull the manual fit. Pass `--no-speed-constraints`
to render with the legacy automatic behavior for comparison. Pass
`--equal-length-chunks` to use only the first
and last annotated positions and split that corrected output range into nearly
equal chunks smaller than `OUTPUT_CHUNK_TARGET`, ignoring intermediate cut
positions. Pass `--pad-output-to-equal-widths` to retain every annotated cut
and pad slices to the width of the widest one.

For two cars per row, this padding mode can align all the central gangways.
Annotate one continuous chain of whole-car segments, placing cabs in their
own equal-width group. Set the interior cuts exactly at every second join
and leave some background beyond both noses. With exactly two segments per
row the renderer centers each pair on its shared join. It uses twice the
longest half-row width, including the lead space, and overlaps adjacent rows
without stretching them.

Pass `--justify` to give all full-resolution DNG and JPEG slices a common
width. The stacked JPEG uses the same slices at half resolution. The fit keeps
the annotated start and end fixed and balances interior cut movement against
horizontal scaling. Each cut has a prior of 20 displayed columns at its own
annotation stride, and the scale prior is 4%. Each interior slice gets a
constant offset to its log-speed spline during raw sampling. The first and
last slices keep their native scale and fill any missing width with randomly
sampled columns from their outside edges.
For a print layout, choose cuts that give the middle slices similar native
lengths and leave both end slices shorter. This keeps horizontal scaling
small and lets the captured background fill the ends.

The 16-car CR400AF-AZ below uses **2 / 3 / 3 / 3 / 3 / 2** cars per row.
The first three rows show how the extra space ahead of the nose keeps the
gangways aligned with the cars below.

![Top three rows of the CR400AF-AZ stack with room ahead of the cab and aligned gangways](docs/screenshots/cr400af-az-rows.webp)

With `--justify --justify-padding original`, the end slices use contiguous
background from outside the annotated cuts. The renderer extends the speed
spline at a constant speed from each end cut. If the capture ends early, the
renderer fills the remaining width by randomly sampling whole columns from
the outermost 128 available columns, including the slice edge when fewer than
128 background columns are available. Use the default
`--justify-padding random` when the captured margins contain other moving
objects you want to omit.

Output orientation follows the camera mounting date: captures before 2026 are
not rotated, while captures from 2026 onward are rotated 180 degrees. Override
the automatic choice with `--flip-output-180` or `--no-flip-output-180`.
The `_stack.jpg` places the earliest part of the capture on top. It uses
half resolution by default. For 32 or more prints, the stack shrinks further
to stay within the JPEG encoder's 65,500-pixel limit.
Full-resolution JPEGs and DNGs are numbered from left to right so they
can be concatenated horizontally in filename order.

Each capture is rendered into a temporary staging directory. Only after the
complete DNG/JPEG set and stack preview succeed does `postprocess.py` replace that
capture's prior outputs, including chunks that no longer exist. Existing
Darktable `.dng.xmp` and RawPuppy `.dng.rawpuppy.xmp` sidecars are carried
forward by `NECTA` chunk number and renamed for the new DNG hash. Each editor
keeps its most recently modified sidecar per chunk. Choose a separate
`--output-dir` to preserve an older render.

## Color and linear DNGs

The linear DNG stores the three reconstructed 16-bit camera channels after
demosaicing, motion correction, automatic shadow recovery and denoising.
Use `--no-denoise-dng` to save the reconstruction before denoising, for
example to apply a different filter in a raw developer. This leaves both
JPEG sizes unchanged. The original sensor mosaic is in the `.bin` frames.
The exporter records the estimated or reference white balance
in `AsShotNeutral` as an editable starting point for raw developers. Changing
it in a raw developer leaves the stored samples intact. The exporter does
not apply white balance, a tone curve or display sharpening to the DNG.
The D65 color matrix includes the sensor's
unequal daylight response, while the forward matrix takes white-balanced
camera RGB to D50 XYZ. Both exports share one denoising pass. The DNG
rounds the result to 16-bit counts. JPEG development uses the floating-point
result directly, applies any explicit color reference, white balance and
camera profile, then sharpens, scales the exposure and encodes sRGB. The
individual JPEGs and stack retain full-resolution chroma (4:4:4, quality 99).
To derive the nominal profile,
we combined the published sensor quantum efficiency and solid RGB filter
transmission curves at 5 nm intervals from 400 to 700 nm. Under D65 this
predicts a native white of `(1.16927, 1, 0.72297)`. We fitted the matrix to
the average reflectances of 24 ColorChecker patches, using the CIE 1931 2°
observer and constraining balanced white to stay neutral. Lens transmission
and the individual camera can differ from this model. [Alkeria NECTA User Guide, figures 3.2 and 3.3](https://www.argocorp.com/linescancamera/Alkeria/common/download/NECTA/document/DOC-NECTA-User_Guide-v2.4.pdf)
and [BabelColor spectral data](https://babelcolor.com/colorchecker-2.htm).

Green reconstruction aligns the two phases in capture time and sensor height.
A signal-weighted mean keeps the surviving measurement when one phase clips
to zero. A five-column median estimates the local difference in phase response
separately at each sensor height. Native-row detail that varies within that
window contributes additional contrast, weighted by the camera pitch at the
exposures that supplied it.

### Shadow recovery

When the two green phases disagree systematically and blue is weak in the
same shadows, the exporter estimates the readout difference at each sensor
height. Blue shares the weaker readout. The measured difference and the
signal-weighted green value estimate how much blue may be missing. Near
black, surviving channels supply brightness and texture. Bright, unclipped
surfaces moving through the scan supply a neutral color ratio. If there are
too few such surfaces, the estimate uses the capture's white balance.

This reconstruction raises deficient channels in camera units and fades
out above the affected shadows. Fully black pixels remain black. Where a
channel clipped, its original color is uncertain. Saturated colors in deep
shadow can become less vivid. The recovered values are stored once in the
linear DNG and used for both JPEG sizes. Use `--no-auto-shadow` to disable
automatic recovery in all three outputs. An explicit color reference takes
precedence and retains its JPEG-only correction and DNG white balance metadata.

### Denoising and automatic JPEG development

All captures use the same processing steps. The exposure pass samples up
to 48 evenly spaced frames, using small squares of neighboring sites of the
same Bayer phase. Differences between the two diagonals cancel smooth
brightness gradients and additive offsets shared by rows or columns.
The median absolute difference at several brightness levels estimates
how the noise variance changes with signal. A matching lens-cap profile
supplies the read noise when available.

The processor adjusts the noise model for green fusion and the median
resampling radius across the train. This approximates the reduction in
noise from combining exposures. Local speed changes and correlations
between adjacent output columns can affect its accuracy. A local Wiener filter
compares measured noise with the variation in each 21 by 7 window and
estimates how visible the grain will be after white balance and exposure.

CUDA then uses **same-row non-local means**. A stationary line scanner
sees repeated windows, doors and background stripes at the same height.
For each horizontal scanline of a print, CUDA sorts patches from the
Wiener estimate by brightness in noise-adjusted camera units. It compares
up to 32 neighbors on either side in that ordering, even if their positions
are thousands of columns apart. Nine RGB samples spread over a 9 by 5
area distinguish edges and colors. Only centers on the same scanline
contribute original linear RGB samples to the weighted average.

Where matches are poor, the average disagrees strongly with the original
pixel, or little noise is visible, the processor stays close to the local
estimate. The search is approximate and stays within each print. The noise
model is less reliable where channels clipped or where very little of the
image has a smooth surface. See the [capture comparisons and timings](python/experimental-docs/2026-12-27-row-nlm.md).

The 98th and 99.9th percentiles determine how gradually highlights approach
white. The transition widens when there is more detail above the nominal
white point. Both the full-size and stacked JPEGs use these adjustments.
The DNG retains the linear highlight values. Older commands containing
`--low-light` continue to work and get the same automatic processing.

The same CR400AF-AZ cab at 60% zoom shows the result on a dim capture
at analog gain 20. Look for the small train number below the window band.

![CR400AF-AZ-2314 cab at 60% zoom with red and gold stripes and a legible train number](docs/screenshots/cr400af-az-cab.webp)

### Explicit neutral reference

An explicit neutral reference overrides automatic shadow compensation. If spot-balancing
a white surface leaves a darker neutral surface tinted, place
`color_reference.json` beside that capture's raw frames. Measure two unclipped
neutral areas under the same illumination in **reconstructed camera counts**
from an initial DNG. The following values are from dim and bright lower steam
in the November 22 Big Boy capture.

```json
{
  "dark_rgb": [3634, 2956, 1359],
  "light_rgb": [31375, 28010, 20371],
  "shadow_chroma_threshold": 3000
}
```

The difference between the patches sets the suggested white balance. Their
relative offsets correct level-dependent color in the JPEGs. Where a channel has clipped to
black, the correction is bounded by the signal in the other channels. Color
in that interval is an estimate. The optional `shadow_chroma_threshold` tapers
saturation where even the strongest white-balanced channel falls below the
threshold. For this capture, 3,000 counts is about twice the largest fitted
channel offset in green-equivalent units. Omitting the field preserves full
shadow saturation in the reference correction.

When the highlights already have a good white balance, a shadow reference can
retain it. Use the initial DNG's `AsShotNeutral`, a measured dark neutral, and
`shadow_fade_end` in green-equivalent 16-bit camera counts. The offset has full
strength at the dark patch and fades smoothly to zero at the endpoint. A pixel
above that level in any balanced channel retains all three original counts.
The preview also retains the original exposure metering. The optional chroma
taper is useful when a channel clips to zero in a dark neutral.

The [measured capture references](python/color_references/) record the source
DNG, patch coordinates, and gain and shutter settings. The preview uses a
bundled reference when the capture directory name and recorded settings match.
A local `color_reference.json` takes precedence. The November 21 reference
uses the silver trucks of a passenger car, with a chroma taper for the
black-clipped blue channel. The June 16 reference uses a shaded Nankai bogie.
Its blue channel retains detail, so it uses only the relative offsets.

To reproduce the four-row layout from the Nectar repository, run

```sh
capture=/mnt/dataz/pictures/linescan/2026-11-22-17-17-19
uv run python python/postprocess.py "$capture" \
  --speed-constraints-file "$capture/four-row-print/speed_constraints.json" \
  --justify --justify-padding original --output-dir "$capture/four-row-print-color"
```

## Vertical stripes

The two Bayer columns can have independent additive readout errors. The
preview measures each offset on stationary, unclipped background bands.
It checks that red agrees with the first green, blue agrees with the second
green, and separate groups of rows see the same fluctuations. A close
match between the two greens at any lag can indicate moving scene detail.
If these checks fail, the preview falls back to the band-based jitter model.

The correction runs in sensor coordinates before motion estimation and
reconstruction, so it affects the linear DNGs and both JPEG sizes. Pass
`--no-jitter` to disable it. The original `.bin` frames are unchanged.

## Horizontal sensor lines

The Necta used here has a narrow band of alternating offsets at native
sensor rows 2586–2633 (zero-based). Several offsets reverse sign at high
gain. During the raw scan, `postprocess.py` checks the vertical differences in
each Bayer plane against three measured patterns. It skips correction when
none matches. Smooth patches in the capture refine the matched offsets.

The renderer subtracts the offsets before pitch correction and demosaicing,
including on the captured background used for padding. Where a negative
offset clipped a sample to black, the renderer estimates it from the nearest
usable rows of the same Bayer phase in that column. Fine detail lost to
clipping cannot be recovered exactly. The correction affects linear DNGs and
both JPEG sizes. Use `--no-row-calibration` to disable it independently of
`--jitter` and JPEG noise reduction.

## Camera vibration compensation

`postprocess.py` corrects pitch vibration by default. It tracks stationary ground
in the bottom 128 sensor rows of the upright image using normalized vertical
cross-correlation on one raw green plane. The fit removes a slow baseline
(Gaussian sigma of 256 capture-time columns) and tapers the correction to zero
where the ground lacks a distinct match. Each Bayer plane is sampled at its
fractional source height before the horizontal dewarp combines scan columns.

Use `--vibration-rows N` to adjust the ground strip height in full-resolution
pixels (minimum 32). Choose a strip containing stationary detail. For a capture
where the subject fills the bottom edge, or for a comparison render, pass
`--no-vibration-compensation`. The separate `--jitter` option controls
exposure stripes.
