# Isolated image runtime

WildLlama invokes the MIT-licensed
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) runner in a
separate process. The exact source and official Windows CUDA12 archive are pinned
in `runtime-lock.json`. This revision includes the Qwen Image 2.1 Turbo custom
sigma schedule fixes introduced in October 2026.

`scripts/prepare-wildimage.ps1` verifies the official archive SHA256, extracts it
into a private directory, and copies only the NVIDIA CUDA runtime DLLs from an
already installed toolkit. It records every executable/library SHA256 and the
vendor source paths in `wildimage-runtime.json`. It never installs software or
writes downloads into C:. Do not put these ggml DLLs beside the text runner.

The payload retains upstream `stable-diffusion.cpp.txt`, `ggml.txt`, `cutlass.txt`
and the toolkit CUDA EULA when present. The NVIDIA libraries remain governed by
NVIDIA's CUDA Toolkit license. The normal Windows runtime may also use the system
MSVC runtime already installed on the computer; no redistributable is installed
by this script.

Model licenses are separate: the AtomicChat Turbo denoiser is tagged
`qwen-research`; its Uncensored Qwen3-VL encoder is tagged `apache-2.0` on the
publisher's model cards. Recipe entries pin each repository revision, expected
size and SHA256. No weights are committed or downloaded by a read-only status
request. Model installation is an explicit resumable API action.

The Windows conditioning-cache/RAM-budget build uses `scripts/build-wildimage.ps1`.
It requires an existing PowerShell 7.2+, MSVC 14.39, a CUDA toolkit and CMake installation;
it does not install tools or fetch source, dependencies or weights. Supply a checkout
at the pinned source revision with its pinned submodules already present:

```powershell
./scripts/build-wildimage.ps1 `
  -SourceDirectory G:/build/wildimage/source `
  -BaseRuntimeDirectory G:/build/wildimage/released `
  -BuildDirectory G:/build/wildimage/build `
  -Destination G:/build/wildimage/runtime `
  -PrepareOnly
```

Preparation creates import libraries from the released GGML DLL exports, checks
their recorded hashes, and runs a small CPU-only ABI probe. The imported CMake
targets propagate `GGML_MAX_NAME=160`, matching this release rather than the GGML
header's default of 64. The probe verifies the tensor structure overhead, a
130-character tensor name and one CPU tensor value before configuring the build.
The tracked conditioning, bounded-RAM and CUDA patches/headers are applied to the external source
checkout; the full vendored tree remains outside Git.

The RAM overlay exports configuration and managed host-allocation functions without
changing the existing C parameter struct layout. CLI decoding, model/weight storage,
CPU workspaces, tensors and exact conditioning payloads share the DLL's budget.
`--max-ram 0` selects bounded physical-memory Auto; explicit ceilings are never
increased. `--vram-reserve` supplies the active image profile's free GPU headroom
in GiB (default 0.25, exactly 256 MiB); explicit zero remains zero. The native
capacity check applies it after device initialization. `--stage-components on`
permits sequential phase eviction of host weights.
Failed jobs classify GPU-memory exhaustion as exit 75 and RAM exhaustion as 76;
successful jobs remain exit 0 after recovered allocation probes. The caller may
retry only GPU failures with RAM-backed GPU computation, then CPU computation.
`--disable-segmented-compute` keeps the first GPU-resident attempt monolithic;
CPU graphs retain bounded segmentation. The build replaces both native clients
and the image DLL together and advertises `features.ram_budget` only in that payload.

Remove `-PrepareOnly` to compile the CLI, image core and custom CUDA operations.
CUDA 12 can reuse the release backend. For CUDA 13, prepare the pinned archive
with `scripts/prepare-wildimage.ps1 -BuildInputsOnly`, then build `ggml-cuda`
from the pinned image `ggml` submodule using `GGML_CUDA=ON`,
`GGML_BACKEND_DL=ON`, `GGML_CUDA_GRAPHS=ON`, and `GGML_MAX_NAME=160` in
the C, C++ and CUDA compiler definitions. Pass the resulting `ggml-cuda.dll`
as `-CudaBackendPath` and set `-CudaDirectory` or `CUDA_PATH` to the same
toolkit. The packaged image backend and CUDA runtime must use the same major
version. Custom image kernels target architectures 80, 89 and 120 by default;
set `-CudaArchitectures 120` for a build specific to Blackwell GeForce.

All build outputs, temporary files, CUDA cache and the destination must be outside
C:. The destination must differ from the base runtime. Files are replaced by
unlinking the old destination entry, so an existing hard link cannot overwrite
the released payload. The new manifest records the source revision, imported DLL
hashes, patch/header hashes, every packaged file hash and the conditioning-cache
capability. This script prepares a separate payload and does not install it.

## Exact FP8 activation packing

`0003-fp8-shared-packing.patch` and `native/wildimage_fp8.{h,cu}` add explicit
packing/matmul graph nodes for contiguous, scaled E4M3 linear layers on CUDA
devices with FP8 support (compute capability 8.9+). Sibling projections share
one activation reduction and conversion. Every execution recomputes that data;
nothing is reused across denoising steps or images. Vector loads have a scalar
fallback for unaligned input views. Unsupported weights, layouts, backends,
scales and forced-F32 operations retain the ordinary linear path. LoRA, weight
scaling and bias application keep their original order.

The extension retains FP32 accumulation/output and the native global-amax E4M3
conversion, uses zero cuBLASLt workspace and declares its temporary tensors to
the existing allocator. GPU work uses the backend stream and supports graph
capture/replay. `WILDIMAGE_DISABLE_FP8_PACK=1` selects the original path for A/B
diagnostics; it is not needed for normal operation.

The pinned upstream runtime includes compute-workspace, RoPE and ConvRot
improvements from commit `5f8c19f98ddb84e301bb8725b5260ec79e768e22`. Measurement
preserves separate external allocations and view ownership, invalidates when
their addresses change, and avoids reserving copy scratch for fresh outputs.
WildLlama's RAM accounting is applied to the unified execution engine.

GPU regression tests live in `native/test_fp8.cu`. After preparation, configure
`native/CMakeLists.txt` with `ggml_DIR=<build>/imports`,
`SD_SOURCE_DIRECTORY=<prepared-source>`, Release and the matching CUDA
architecture. Build and run `test-fp8` with the isolated runtime on `PATH`.
It compares exact FP32 outputs against native FP8 multiplication, checks shared
packing, changes inputs after capture, and covers zeros, unaligned views,
realistic projection dimensions and fallback conditions. Run only with an idle,
authorized GPU. Use the full benchmark script for image pixel parity and speed;
a matrix test alone does not establish end-to-end performance.

## INT8 workspaces and final decode

`0005-int8-workspaces.patch` removes redundant output-copy scratch from INT8
projection operations; ConvRot and gated-residual improvements are included upstream.
Existing buffers/views retain alias protection; quantization scales,
CUTLASS tile selection, accumulation and model weights are unchanged. The
quantization path rejects a stale no-alias plan instead of overrunning scratch.
`test-int8-workspace` checks packed activation/scale parity, zero input, aliased
views and stale plans. `benchmark-int8` compares existing CUTLASS tile choices
without changing production dispatch; microbenchmarks do not establish image speed.

`0006-final-decode-staging.patch` finishes all runners and releases reloadable,
unpinned inactive weights after sampling (including every batch and hires pass)
and before final VAE decode. It acts only with `stage_components`; it preserves
VAE weights, blocks shared with active components, source metadata and reload
support. This also frees GPU-resident denoiser weights that ordinary disk-backed
phase eviction left allocated during decode. It does not evict between denoising
steps or cache approximate activations.

The optional `test-image-staging` target requires `SD_RUNTIME_LIBRARY` to point
at the built image import library. Invoke it explicitly with denoiser, encoder,
VAE paths and the runtime directory on an idle authorized GPU. It generates two
fixed-seed images in one context and compares decoded pixels after weight eviction
and reload.
Full-image A/B validation must also cover the existing FP8/LoRA editing path.

### Wan diffusion diagnostics

Set `WILDLLAMA_WAN_TIMINGS=1` when starting Wildllama to log weight preparation
and graph execution time for each segmented Wan diffusion evaluation. Standalone
`sd-cli` runs also need `WILDLLAMA_VIDEO_PROGRESS=1`. Both intervals use wall
time at existing segment boundaries. Graph execution can overlap weight uploads.


### Wan video execution controls

Video profiles accept `attention_backend` values `cute` (default) and `sage_fp8`.
Wan RAPID uses SageAttention2 for every diffusion self-attention and cross-attention
block when selected. Queries and keys use INT8, probability/value products use FP8,
and accumulation uses FP32. Each head sees every key. Image-to-video retains the
two independent text and reference softmaxes and sums their outputs. Both use
the same quantized queries and reuse one K/V workspace in stream order. The
Sage FP8 kernel widens its FP16-rounded output to FP32 as it writes, so it can
add the reference contribution without allocating a separate output tensor.
On compatible CUDA graphs, the FP8 packer reads the projected values using their
original strides and rounds to FP16 on load. This avoids a separate FP16 value
tensor while preserving the existing rounding and FP8 output.
For single-video cross-attention, CUDA packs the projected queries directly
from their head strides. It also packs keys directly when the text or reference
has up to 512 tokens and computes the key means and value scales together.
Larger head groups are split to limit temporary projection storage. From
16,384 key tokens, the
key means and value scales share a tiled reduction in the existing key scratch
buffer. Text/vision encoders and VAE run at their usual precision. This mode
requires a compatible CUDA device even when weights are offloaded to RAM. An
unsupported attention operator reports the rejected constraint and tensor
layouts. SageAttention FP8 stays selected through GPU memory recovery. The
gallery records observed kernels separately from the profile preference.

On a single CUDA GPU, a segmented Wan SageAttention job first tries to reuse
the incoming residual for the final addition when the device budget is tight
and that residual has no later readers. If device memory reclamation still
leaves too little room, the runner selects the smallest mapped allocation
that fits. A head concatenation can reuse earlier activation storage when
its dependencies establish that every reader of the original data has finished.
Before pinning new pages, the runner checks the combined host requirement for
activations, pending CPU workspace and weights against the RAM budget and
available system memory. On Windows it also checks available commit. CUDA
reads and writes the mapped host pages directly.
Pinned pages count against the host budget. Consecutive Wan blocks can reuse
them. The runner releases the pool before entering a segment that cannot use
it, or at the end of the evaluation. This keeps global attention, precision and sampling intact.
PCIe transfers can add time on this path. A block can still exceed either budget.

Wan I2V builds the four conditioning mask channels directly in the final
reference tensor. A retry can copy the cached VAE reference into that tensor
without creating another latent. When a job has an explicit RAM limit, its
shared reference and checkpoint mappings count toward the same limit as the
native runner. Under a tight limit the saved diffusion step takes priority
over the optional reference cache.

The CUDA reference encoder carries the stationary early-layer activation between
eight-group graphs within a single spatial tile. Reuse requires the validated
Wan VAE layout, a bitwise-zero input tail, and a replacement activation that
fits within the size of the displaced causal history. The runner releases it at
the end of each tile. Set `WILDLLAMA_WAN_DISABLE_PREFIX_CACHE=1` for an A/B run.

The Wildllama process environment also controls decode tiling and Windows read-ahead.

* `WILDLLAMA_WAN_DECODE_TILES=adaptive` tries a larger tile on the axis that
  reduces overlapping work most. The planner checks free and configured memory,
  preserves explicit tile settings, and can shorten the temporal group when
  headroom is limited. A failed trial allocation retries the original layout.
  Spatial context changes at tile boundaries can change the decoded pixels.
* Windows Wan video generation with weight tiering enabled uses bounded file
  read-ahead by default. One low-priority worker maps small windows of the next
  GPU segment's weights and submits up to eight ranges together, with up to 32 MiB
  total per request, even when auto-fit selects buffered reads. Physical memory,
  system commit and the host budget bound each request.
  Set `WILDLLAMA_WAN_FILE_HINT=0` to disable it. With timing diagnostics enabled
  the runner reports the first accepted hint.

The offline native fixture in `tests/wan_backend_benchmark.cpp` compares full
attention using the installed GGML backend and the matching compiled media
objects. Pass the backend DLL directory, query length, key length, head count,
and a fixture output path or `-`. Use `conv` in place of the query length for a
3D convolution, with the next two arguments giving width and channel count.
Saved input and output tensors are FP32 in GGML order. One optional dispatch
override, `WILDLLAMA_WAN_NATIVE_SHAPE`, applies only to tiled Wan D128
self-attention on an exact `GPU name/CUDA driver API version/Q/K/heads` match.
Benchmark a new backend and compare generated frames before selecting an override.

## Qwen Image 2.1

The denoiser computes timestep modulation once per forward pass and shares it
across transformer blocks. Its rotary cache key describes the text segments and
image grids. On a miss the runner writes rotations into the final tensor,
reusing the entries shared by each row and column. ER-SDE moves completed
predictions into its history buffers.

When CUDA Flash Attention accepts a 128-channel head and a cached FP16 prefix,
the runner assembles keys and values at the same precision used by the original
attention operation. Other configurations use the existing attention path.
`tests/qwen_image_positions_test.cpp` checks edit layouts, circular coordinates
and the host allocation limit. `tests/qwen_cached_flash_test.cpp` compares GPU
outputs byte for byte against the original graph.

CUDA devices with the WildImage FP8 extensions can pack cached values and
fresh values directly into the Flash Attention input. One pass copies the
cached half bits and converts the fresh FP32 values. The key path retains
the backend's rotary fusion. The same fixture checks the packed half bits,
including an unaligned target and repeated graph execution.

Runtime linear LoRAs with an effective gain of exactly one pass their FP32
projection directly to the adapter sum. Other gains use the normal scaling
operation, including per-module alpha and the user's adapter strength.

On supported CUDA devices, Qwen Image 2.1 combines a scalar projection scale
with the SwiGLU activation or the gated residual addition. Each kernel reads
the projected values once and preserves the original FP32 operation order.
Reference and target tokens can use separate residual gates during editing.
`tests/qwen_scaled_projection_test.cpp` compares these kernels with the
original GPU graph, including unaligned views and graph reuse.

The CUDA LoRA path can combine scalar scaling, the adapter sum, RMS
normalization and rotary encoding for private Q and K projections. The
kernel rounds the product and sum separately. The cached K variant writes
the final FP16 layout expected by Flash Attention. Unsupported shapes and
backends retain the original graph. See `tests/qwen_lora_rope_test.cpp`.

On a single CUDA device, a monolithic graph can write its FP16 prefix casts
directly into cache storage. Admission includes the final cache, and entries
become visible only after successful execution. A job that previously ran
without caching may now fit. The two paths can produce slightly different
pixels for the same seed. No sampling parameters or cache precision change.

The server requests sequential publication for both gallery and chat batches.
Each seed is sampled, decoded and saved before the next one starts, within
the same native series. This keeps progress and cancellation at image boundaries.

For nonsequential Omni Turbo edits with a single unit-strength preset, the runner
can condition up to two seeds together by default. It samples one trajectory
at a time, resets the diffusion prefix between seeds and streams each decoded
raster to a bounded writer. A repeated group can reuse the prompt encoding
keyed by the prompt, settings and reference contents. The optional in-memory
cache retains at most two encodings, each limited to 32 MiB for edits. Masked
edits, sequential requests, different prompts and older runners stay on the
single-edit path. In an even group the first result waits for both trajectories.

Qwen staged CUDA loads use 8 MiB transfer windows for large unchanged tensors,
including native FP8. Up to eight workers can pin one window each while reading
a file. This storage counts against the RAM budget and falls back to buffered
reads if unavailable. BF16 weights destined for FP16 use an in-place table
derived from GGML's conversion functions for all 65,536 input patterns.
On FP8 CUDA devices the LoRA SwiGLU kernel computes the absolute maximum
while writing the full FP32 result. The next projection reuses that maximum
for FP8 packing. Both outputs belong to the graph and refresh on every step.
Once a graph uses FP8, the 4096-channel normalization kernel can likewise
provide the maximum to the shared packer for subsequent projections. The
original activation and the packed data have separate consumers.

For single-frame Qwen 2.1 VAE convolutions, a CUDA kernel reads eight
adjacent spatial positions at a time. It performs channel RMS normalization,
gain and SiLU in the original planar layout. It follows the channel summation
order of GGML's 256- and 1024-thread kernels. Other layouts and unsupported
widths use the existing graph. The exact comparisons are in
`tests/qwen_vae_rms_test.cpp` and `tests/qwen_scaled_projection_test.cpp`.

Windows uses a synchronous file handle per worker and falls back to the stream
reader if opening the native handle fails. For comparisons set the relevant
variable to `0` before starting the server. The switches are
`WILDIMAGE_QWEN_LORA_ROPE`, `WILDIMAGE_QWEN_DIRECT_PREFIX`,
`WILDIMAGE_QWEN_REFERENCE_GROUP`, `WILDIMAGE_QWEN_WINDOWED_READS`,
`WILDIMAGE_QWEN_STREAM_WEIGHTS`, `WILDIMAGE_QWEN_PINNED`,
`WILDIMAGE_QWEN_GATE_MAX`, `WILDIMAGE_QWEN_NORM_MAX`,
`WILDIMAGE_QWEN_VAE_RMS` and `WILDIMAGE_QWEN_NATIVE_READS`.

### MiniMax H3 W4A8 on CUDA

Patch 0094 accelerates the W4A8 projections surrounding attention and the
feed-forward layers. It leaves the selected attention backend, video length,
sampling schedule and precision unchanged. Each CUDA block decodes the 256
possible E4M3 scales once. Four scales share one aligned read. The kernel
still applies each scale to its own 16-element dot product in the same order.

Up to 64 rows use a smaller tile. Large projections group token tiles that
read the same weights so they can reuse L2 without a persistent allocation.
Smaller matrices retain the original traversal. The existing CUDA capability,
layout and alignment checks and the DP4A fallback still apply.

Compile `tests/minimax_w4a8_test.cu` with NVCC for the target GPU (SM80 or
later), C++17, the patched source's `src` and `thirdparty/cutlass/include`
directories. The test compares output bits with a scalar reference, including
partial tiles, a partial stripe, signed scales and optional bias.

Patch 0095 batches the four W4A8 projections across adjacent MiniMax video
spans on CUDA with Flash Attention. Normalization, timestep modulation and
residual gates stay specific to each span. The final block still reads every
key and value and projects only the required output suffix. The feed-forward
network processes independent rows in stripes to bound intermediate storage.
This leaves attention global across the full sequence.

The runner checks each block's weights before batching. Split projections,
active weight adapters, noncontiguous spans, SageAttention and other
backends retain the separate projections. On SM120 and newer the W4A8
kernel also hints upcoming packed weights to L2 for the striped and short
tiles. This uses no additional model storage.

Run `minimax_target_queries_test --batch-w4a8` against the patched native
objects and GGML CUDA backend. It compares the output bits with separate
projections for full and suffix output, with and without reference spans,
including inputs longer than one feed-forward stripe.

Patch 0096 lets MiniMax H3 video on Windows prepare pages of mapped weights
while the CUDA uploader copies earlier tensors. Up to four readers share
one 128 MiB look-ahead window and leave a thread for the uploader. They
read only existing host mappings and join before the staging group exits.
The window limits speculative reads, not the total Windows file cache.
Small transfers, low memory, fewer than three configured threads, writable
model mappings and disabled prefetch keep the original transfer path.
Attention, projection kernels, sampling and VRAM admission stay unchanged.

Patch 0097 reduces repeated work in MiniMax H3. On SM120+ with CUDA 12+
the 128-row W4A8 kernel overlaps activation copies with weight unpacking,
loads warp fragments directly from shared memory and converts pairs of
finite E4M3 scales exactly through half. Scaling and accumulation stay
in float, with one scale per group of 16. Short tiles and earlier devices
keep the scalar loads and scale table. Run `minimax_w4a8_test.cu` against
the scalar reference to check both paths and partially filled tiles.

For staged H3 video with CUDA Flash Attention, a single fixed prompt can
run its projection and text refiner once before denoising. The session
ends before loading the remaining weights. Only the request's own text
tensor changes. This saves about 1.49 GiB of simultaneous weight storage
on Sulphur3. The second upload session costs time, so this path requires
at least 4096 video tokens and eight sampling intervals. CFG, LoRAs,
hires, SageAttention and multi-stage sampling keep inline refinement.

Patch 0098 reuses activations across 128 W4A8 output columns on SM120.
The wide tile loads 16 packed bytes per lane at a time. Striped projections
keep the channel scale in a register across K tiles. Unstriped projections
build their codebook with a half warp. The kernel keeps the original
16-element scaling groups and FP32 accumulation order. It needs no new
global workspace or persistent weight copy.

This path requires at least 1024 rows, both matrix dimensions of at least
4096 and multiples of 128, and enough shared memory for two wide blocks
per SM. The previous dispatch handles smaller projections, incompatible
shapes and other devices. The W4A8 scalar test also forces the wide
kernel on partial tiles to cover padding and the final stripe.

Patch 0099 lets MiniMax H3 video write the final modality directly from
the feed-forward stripes. With CUDA Flash Attention and batched W4A8
projections, the short prefix keeps its original per-span gates. The
remaining rows use the same FP32 multiply and add as the existing residual
kernel. This skips the full projection concatenation tree and a second
copy of the video output. The original graph handles small outputs, more
than four stripes, a prefix reaching the first stripe boundary and
unsupported layouts. The wide W4A8 kernel also stores adjacent FP32
results as one aligned pair. Four-byte-only destinations keep scalar stores.

Run `minimax_device_epilogues_test --striped-tail` for the stripe boundaries,
`minimax_target_queries_test --batch-w4a8` for the complete block and
`minimax_w4a8_test.cu` for the projection reference. Include a long I2V
clip at the configured geometry so the energy comparison covers the
segmented transformer and the full video decoder.

### MiniMax H3 video in revision 79

Patches 0117–0120 keep the sampling schedule, attention span, precision
and output format. Each switch below accepts `0` to isolate the previous
path. Leave it unset for automatic selection.

* `WILDIMAGE_H3_SPLIT_QKV` lets large W4A8 Flash Attention blocks read
  three views of the original projection and share one quantized input.
  `WILDIMAGE_H3_VIDEO_WORKSPACE` separates the embedding from the first
  block and prepares ordinary feed-forward inputs before their projections.
* `WILDIMAGE_H3_JOIN_CONVROT` writes eligible video activations and row
  scales directly into ConvRot storage. It preserves the normalization
  reduction order and handles stripes that cross a prefix or timestep
  boundary. Other shapes keep the two-stage graph.
* `WILDIMAGE_H3_W4_PANELS` expands a bounded panel of weights once for
  many rows on the wide CUDA path. The extra workspace is at most
  52.5 MiB and can be reused by other operations. The codebook, group
  scales and FP32 accumulation order stay the same.
* `WILDIMAGE_H3_REUSE_Q` lets the SM120 register kernel overwrite its
  private query tile after the last read. ConvRot consumes the head-major
  result directly. The register kernel can also compute the requested
  suffix without a full FP32 output. It retains every key and value.
  Set `WILDIMAGE_H3_FLASH_REG_Q=0` to disable the register kernel.
* `WILDIMAGE_H3_DECODER_COMPACT` lets the SM120 video decoder consume
  the original FP16 GEMM results directly. Fused epilogues widen values
  in registers. Residuals remain FP32. An explicit cuBLAS compute type
  keeps the standard projection path.
* `WILDIMAGE_H3_EARLY_WEBM` uses one CPU worker to encode completed RGB
  frames during decoding. It reserves host budget before starting and
  keeps up to 32 MiB of VP8 data. The muxer writes packets and audio in
  order and encodes any remaining frames. Cancellation, retry and teardown
  join the worker before releasing the frames.
* `WILDIMAGE_H3_ENCODER_BORDER` prepares spatial reflection and causal
  zero frames together for the H3 video encoder. This avoids separate
  concatenations for each channel. Run `minimax_encoder_border_test` to
  compare both border layouts with the original graph.

Run `minimax_flash_key_test` with and without query reuse. Check partial
tiles with `minimax_w4a8_test`, compare packed rows and decoder outputs
with `minimax_join_convrot_test` and `minimax_compact_decoder_test`,
and exercise packet and frame lifetimes
with `minimax_early_webm_test` and `minimax_video_output_test`.

To compare video builds, use identical model files, prompts, references,
seed, attention backend and memory limits. Report process time separately
from staging and sampling. Run the following check from this directory
with FFmpeg on PATH. It compares both compressed packets and decoded
frames, including audio and timestamps. Pass the final frame count after
trimming. Repeat with a smaller VRAM budget to cover segmented runs.

```sh
python tests/minimax_video_parity.py before.webm after.webm --frames 141
```

For thermal comparisons, record the change in the GPU energy counter per
clip, initial and peak temperature, fan speed and time above a fixed
temperature. Lower energy per clip can coexist with full power during
denoising.

### MiniMax H3 video in revision 84

Patch 0125 changes how staged video weights reach CUDA on Windows. Each
reader opens a private cursor on the same read-only file handle and reads
directly into its 2 MiB upload window. Up to four windows are charged to
the host budget. GGML consumes each strip before its window is reused.
Matching native FP8 storage is eligible. Conversion, writable mappings,
archives and split buffers keep their existing loaders. A failed read
falls back to the mapping before the staged tensors become visible.
Set `WILDIMAGE_H3_BUFFERED_UPLOAD=0` to compare the original upload path.

Near the end of diffusion, the runner may hint the file cache to prepare
read-only decoder pages. It counts remaining calls in motion or shared
context order. The hint is skipped under memory pressure, with prefetch
disabled or with `WILDIMAGE_H3_DECODER_HINT=0`. It creates no disk cache
and keeps the normal component eviction order. OS file cache and process
working set are separate measurements.

The W4A8 panel kernel now covers eligible stripes from 1024 rows. Tiny
tails still use direct unpacking. For standard 1797-row decoder tiles on
36-SM SM120 with cuBLASLt 13.11.0, the runner can reuse zero-workspace
FP16 plans with a single K reduction. Other shapes and devices use
the existing GEMM. Set `WILDIMAGE_H3_DECODER_LT=0` to disable the plans.

Run `minimax_video_streaming_test` for scheduling, headroom and cursor
checks, then `minimax_w4a8_test` and `minimax_compact_decoder_test` for
numerical parity. Compare a complete video and a resume from the previous
revision using `minimax_video_parity.py`. Keep checkpoint data, prompts
and the seed fixed across runs.

### MiniMax H3 video in revision 85

Patch 0126 keeps the model, sampler, output precision and checkpoint
format unchanged. The following switches are for comparing individual
paths. Set a switch to `0` before starting the runner to disable that path.

* `WILDIMAGE_H3_ASYNC_UPLOAD` overlaps file reads and uploads to a single
  CUDA device on Windows. Each reader uses up to two budgeted 1 MiB
  windows and drains its own stream before releasing them. If the second
  window is unavailable, the reader uses the synchronous transfer.
* `WILDIMAGE_H3_BUFFERED_UPLOAD` also covers unconverted video weights
  when the host budget prevents mapping the file. At most four readers
  feed the device. With read-only mappings, `WILDIMAGE_H3_PREFETCH_UPLOAD`
  can stage a large upcoming segment in the background. Activation waits
  for all readers. Failed transfers discard the private staging buffers
  and use the ordinary segment loader.
* `WILDIMAGE_H3_COMPACT_QKV` groups whole heads in large SM120 W4A8
  projections. The last query groups use progressively less scratch so
  that the output and the FP32 temporary fit in the attention workspace.
  `WILDIMAGE_H3_FFN` bounds the first feed-forward projection to 3072
  rows per batch and runs the same SwiGLU and ConvRot operations. Each
  path checks the graph, tensor layout and device before matching.
* `WILDIMAGE_H3_VIDEO_WORKSPACE` reuses disjoint slices of a fresh
  projection for large residuals and adjusts feed-forward stripe sizes.
  `WILDIMAGE_H3_FLASH_REG_Q` now covers eligible sequences from 2048
  rows. Panel changes retain FP32 accumulation in its original order.
* `WILDIMAGE_H3_AUDIO` runs the H3 audio resampling filters directly
  on SM120. The upsampler preserves the half rounding and reduction
  order without materializing a zero-interleaved waveform.
* `WILDIMAGE_H3_TILE_REPLAY` reuses the same execution plan across
  compatible unsegmented spatial tiles. Each tile still gets fresh
  input, cancellation checks and its own result. With
  `WILDIMAGE_H3_SPATIAL_FRAMES`, the reader copies the 17 body frames
  and 5 tail frames of each eligible 28-frame tile. The decoder still
  computes all frames. Blending and audio timing stay unchanged.

Run `minimax_audio_filter_test`, `minimax_flash_test`,
`minimax_w4a8_test`, `minimax_video_frames_test`,
`minimax_video_streaming_test` and `wan_video_tiles_test`. Compare complete WebM streams at both
small and large sizes, a multi-window run and a partial checkpoint from
the preceding build. Include constrained-memory and cancellation checks.

### MiniMax H3 video in revision 86

Patch 0127 keeps full temporal and spatial attention, including text,
reference, audio and continuation tokens. The ordinary graph stays
available for other layouts, devices and incompatible adapters. These
paths do not change the sampler, number of steps or checkpoint format.

* On SM120 the W4A8 projections can normalize, rotate and pack Q and K,
  and pack V directly. For large eligible sequences, the Flash Attention
  kernel consumes a stripe of queries at a time and still reads **all** K
  and V positions. It preserves absolute RoPE positions and writes the
  original per-row ConvRot scales. The last layer may omit query rows
  that no downstream operation reads.
* The first feed-forward projection interleaves gate and up channels in
  the temporary weight panel. SwiGLU writes only the activated half, with
  the same FP32 rounding as the separate operation. The maximum FP32
  buffer drops from 336 to 252 MiB. Eligible output projections apply
  each segment's own gain and residual directly, including spans that
  cross a stripe boundary. For short packed sequences the fused FC1
  kernel tiles the rows internally. Larger sequences use three aligned
  stripes so FC2 can consume each activation without concatenation.
* CUDA workspace planning accounts for the destination alignment of
  staged host weights, retaining view offsets and separate allocations.
  When H3 video transitions retire a large workspace of a different size,
  the runner clears idle CUDA buffers. Weights and live tensors stay in
  place. Unchanged workspace shapes keep the normal reuse path.
* For the video decoder's 1,797-row tiles on the validated 36-SM SM120
  configuration, a packed Flash Attention kernel reproduces the pinned
  GGML stream-K reduction boundaries. A separate fused feed-forward kernel
  requires the matching cuBLASLt build, SM120 tensor-map support and
  contiguous operands. It keeps the half-precision projection boundary
  before the FP32 bias and activation.

For A/B checks, set the relevant switch to `0` before launching the native
runner. The switches do not change the model file.

| Switch | Path disabled |
| --- | --- |
| `WILDIMAGE_H3_DIRECT_QKV` | Projection directly into packed attention heads, including query stripes |
| `WILDIMAGE_H3_QUERY_STRIPES` | Bounded query batches |
| `WILDIMAGE_H3_PAIRED_FFN` | Paired feed-forward panels |
| `WILDIMAGE_H3_W4_RESIDUAL` | Gated output projections |
| `WILDIMAGE_H3_DECODER_FLASH` | Packed video decoder attention |
| `WILDIMAGE_H3_DECODER_MLP` | Fused video decoder feed-forward projection |

Run the revision 85 checks plus `minimax_compact_decoder_test`,
`minimax_w4_epilogues_test` and `minimax_w4_residual_test`. Repeat the W4
checks with `WILDIMAGE_H3_W4_TMA=0`. Verify complete outputs against the
previous build with `tests/minimax_video_parity.py`, including encoded
packet timing, decoded frames and audio. Use the same model, seed, inputs,
steps and window plan. Report overall time separately from kernel timings.

### MiniMax H3 video attention

The MiniMax video profile accepts `flash` (the default), `sage`, `flash4`
and `cudnn`. Older profiles with an empty value or `auto` retain the original
Flash path. Read `attention_backends` on the video config response before
offering an optional choice. The record's `attention_used` describes the
observed diffusion kernels. It can be `mixed` if only some layers used the
requested kernel. Older records may contain only a preference.

The optional paths target the Windows CUDA 13 build for SM120 and the
MiniMax H3 W4A8 audiovisual diffusion layout with 56 heads of width 128.
They use half inputs and outputs with FP32 accumulation. All keys and
values stay visible to every query. The direct projection splits queries
into stripes so that separate input and output views fit the existing
scratch budget. The prompt refiner, VAE, window history and Wan keep their
own dispatch. The runner falls back to its regular Flash kernels when
the layout or plan is unsupported. It propagates execution errors.

For staged H3 video, auto-fit also applies the configured VRAM reserve
before placing weights and splitting the graph. The tighter of the original
budget and free memory minus that reserve wins. This is a planning limit.
Driver allocations, library caches and other applications can change
observed free VRAM during execution.

On streamed W4A8 blocks the QKV planner also checks the layout after
upload. A weight can start at an odd byte offset inside the mapped file
and still land on an aligned CUDA address. The planner retries only for
host weights that must be copied. Resident weights, the activation,
strides and view offsets still have to pass the device checks.
Build `tests/minimax_staged_split_test.cpp` with the patched headers and
`ggml-base` to exercise this decision without a GPU.

* `flash4` embeds three forward kernels built from FlashAttention-4 for
  SM120. The offline compiler checks the PTX architecture, parameter
  layout, block size and accumulator instructions. Starting at 2048 keys
  the runner tries a 64 × 64 TMA kernel. It keeps Q in registers, overlaps
  K and V transfers with arithmetic, masks the last tile and matches the
  original H3 softmax reduction order. Short sequences and unavailable
  tensor maps use the original 64 × 80 or 128 × 96 FA4 kernels.
* `cudnn` loads cuDNN's graph API from the runner directory on demand.
  The runner retains up to six SDPA plans per live session. It accepts
  only plans with zero additional execution workspace. Library code and
  the CUDA context can still affect measured memory.

During MiniMax sampling the device session survives the destruction of
individual layer graphs. The sampler releases it before decoding, including
on cancellation. The cache holds kernels and plans only. Activations,
reference frames and model weights follow their existing lifetimes.

Revision 89 also reuses temporary storage on eligible MiniMax video paths.
On a single CUDA device, a staged video also drops idle cached buffers when
it retires a workspace of at least 128 MiB for a different size. Matching
workspaces stay reusable. This leaves live weights and attention plans intact.

Revision 90 optimizes the MiniMax `flash4` selection. Eight lanes share
one W4 query or key head, keeping both sides of each rotary pair in the
same lane. On long sequences the planner can join three adjacent feed-forward
spans if they share weights, scales and modulation and fit the existing
scratch budget. A staged model checks capacity and evicts weights before
submitting a block. It then prepares the next block while that GPU work
is running. A missing or cancelled prefetch retains the normal load path.

The video decoder has a separate fast path for 1797-row, 32-head D64 tiles
on 36-SM SM120 devices. It uses TMA, skips idle warps on the five-row tail
and preserves the decoder's original accumulation and split reductions.
Eligible projections fuse QKV packing and the residual write with their
matrix products on the validated cuBLASLt version. Other shapes keep the
existing decoder. None of these choices change the number of steps,
the attention span, reference conditioning or audio generation.

Each switch below defaults to automatic selection. Set a switch to `0`
to isolate a change during a comparison.

| Switch | What the runner reuses |
| --- | --- |
| `WILDIMAGE_H3_FLASH_TMA` | TMA for Flash and FA4 key and value tiles, and the FA4 decoder fast paths. W4 projection TMA has its own switch. |
| `WILDIMAGE_H3_FLASH_PREFETCH` | Time during the current CUDA block to prepare the next MiniMax FA4 block on one device. |
| `WILDIMAGE_H3_W4_STRIPES` | Expanded W4 panels within a single Q or paired FFN projection when the full table fits after the live tensors in the existing workspace. |
| `WILDIMAGE_H3_REGISTER_ROTATION` | Values in registers across ConvRot and row quantization on aligned head-major attention or paired SwiGLU results. |
| `WILDIMAGE_H3_REUSE_CUT` | The preceding hidden state after the attention gate has read it, only for a full, single-output residual chain with no later consumer of the input. |
| `WILDIMAGE_H3_UPLOAD_REUSE` | Two 1 MiB upload strips per reader on Windows CUDA, up to four readers. The sampler owns the RAM reservation. Each transfer retains its buffers until all readers have drained their streams. |

Run `minimax_w4_epilogues_test` with and without TMA to check scaled
attention, odd tails, byte padding, packed activations and row scales.
The staged split test also checks that partial views, aliased sources
and existing outputs cannot overwrite a cached hidden state.
Run `minimax_prefetch_test` with the patched runtime objects to check
admission, ordering, cancellation and low-memory fallback on CPU.

To include both paths, create an isolated CPython 3.12 environment on a
data drive and install `scripts/minimax-fa4-requirements.txt`. Pass its
absolute interpreter path to `scripts/build-wildimage.ps1` using
`-MiniMaxAttentionPython` together with the usual build arguments. Use
a clean destination when switching packages. The script adds the kernels,
private cuDNN DLLs and notices to the runtime. Python and Torch are only
needed at build time. Omit the option to build the standard package.

Compile `tests/minimax_sdpa_test.cpp` and `native/wildimage_h3_attention.cpp`
as C++17 with `WILDIMAGE_H3_SDPA`, the native, CUDA and generated
`h3-sdpa` include directories and the CUDA driver import library.
Run with `--large` beside the staged DLLs, then with `--missing-cudnn` in
an empty test directory. The checks compare sampled rows of every head
against a double-precision softmax and check the full output for nonfinite
values and out-of-bounds writes. Repeat the revision 86 video parity test
for `flash`. For new kernels compare complete videos, including motion and
audio. Different floating-point reduction orders can change a seeded clip.

### MiniMax H3 video in revision 91

Patch 0131 keeps the original sampler, attention kernels and full VAE tile
grid. The CUDA reader blends tiles in their original order in one rolling
FP32 strip. It converts a pixel to RGB only after the final contribution.
Equal temporal groups replay one graph with the same position and
normalization inputs, keeping five transition frames in FP32 on the GPU.

The extra allocation is optional. It checks live device capacity and the
configured reserve after graph placement, with a hard ceiling of 256 MiB.
At 768 × 1024 with 256-pixel tiles it uses 99 MiB for one decoder group or
144 MiB for multiple groups, independent of clip length. Segmented graphs,
insufficient space and unsupported layouts keep the host reader.
Set `WILDIMAGE_H3_SPATIAL_MERGE=0` to compare the two paths.

With the conditioning cache enabled, staged CUDA generation can reuse a
still reference before visual noise. Its key includes the runtime and model
namespace, actual resized pixels, device and encoder tiling. WildLlama
keeps the still key independent of chapter text. Editing a prompt still
invalidates text conditioning. Older servers use the narrower prompt key. A new seed
always produces its own noise. Each entry uses at most 2 MiB of the shared
cache and cannot evict an existing prompt to make space. Set
`WILDIMAGE_H3_REFERENCE_CACHE=0` to skip this reuse.

On SM120 the first two encoder stages can also fuse normalization, padding
and direct convolution for video stills. Only the current plane is stored.
The two zero history planes are supplied in registers, with the same FP32
accumulation order. Split-K shapes retain GGML. To disable this path, set
`WILDIMAGE_H3_STILL_CONV=0`. Run `minimax_encoder_border_test.cpp` to check
the original multi-frame and the single-frame convolutions against GGML.

Link `minimax_spatial_test.cpp` and `minimax_reference_test.cpp` with the
patched runner objects. The spatial test compares CUDA RGB and FP32 overlap
bytes against the host across one to three groups. Give the reference test
a new temporary directory to check keys, budget, disabled mode and file
cursors. Compare real clips with `minimax_video_parity.py` using identical
seeds and settings, including a repeat with a different seed.

### MiniMax H3 video in revision 92

WildLlama CUDA requests for `flash` (including the default) can now use
the tiled decoder transfers and fused projections previously reserved for
`flash4`. This affects the VAE after sampling.
The same device, shape, driver and cuBLASLt checks still apply. Set
`WILDIMAGE_H3_DECODER_TILES=0` to compare the original classic Flash path.
This switch leaves the existing FA4 path unchanged.

The Windows build compiles the static WebP encoder with whole-program
optimization. Patch 0132 selects a private copy of the pinned VP8 scorer.
For non-DC 4×4 prediction, a flat block incurs a 140-unit penalty and a
nonflat block has at least one AC level with a fixed cost of at least 256.
The encoder can therefore skip a candidate when even its minimum score
would tie or lose to the current winner. The selected prediction, quality
setting and packet order stay the same. Recheck both cost constants before
updating the submodule.

Link `minimax_vp8_test.cpp` with the staged static WebP and SharpYUV
libraries using MSVC and `/LTCG`. Pass the absolute path to the unmodified
matching `libwebp.dll` to compare encoded bytes. Run
`minimax_decoder_projections_test.cpp` with `WILDLLAMA_VIDEO_PROGRESS=1`
and `WILDLLAMA_H3_ATTENTION=flash` both with and without tiled transfers.
Verify both audio and video with `minimax_video_parity.py`.

### MiniMax H3 video in revision 93

The packed H3 sampler updates the prediction and Euler state in place on
the host. Plain single-prediction CFG can transfer ownership of its output.
Other guidance modes keep their existing guidance calculation. Motion
windows skip copying the prefix that the history pass replaces. The video
pipeline can reuse its initial latent for window storage or for restoring
a fully sampled clip. Checkpoint validation and the audio shift still apply.

Build `minimax_packed_euler_test.cpp` and `minimax_windows_test.cpp`
separately with C++17, assertions enabled, the prepared `src` include
directory and `src/core/parallel.cpp`. Run both executables. On Windows
the latter also tests shared-memory recovery. Pass `--bench` to the
former to measure just the host prediction and Euler update against the
original tensor expressions. These timings exclude inference and encoding.
