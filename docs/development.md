# Development

Install prerequisites:

- [Go](https://go.dev/doc/install)
- [CMake](https://cmake.org/download/) 3.24 or newer
- C/C++ compiler: Clang on macOS, Visual Studio 2022 C++ tools on Windows, or GCC/Clang on Linux
- [Ninja](https://github.com/ninja-build/ninja/releases) in `PATH` is recommended, especially on Windows

For pure Go iteration against an existing native payload, run Ollama from the repository root:

```shell
go run . serve
```

> [!NOTE]
> Ollama includes native code compiled with CGO.  From time to time these data structures can change and CGO can get out of sync resulting in unexpected crashes.  You can force a full build of the native code by running `go clean -cache` first. 

## Native build model

The experimental GPU-exclusive MoE path has an isolated local build and numerical
regression workflow in [GPU-first inference](gpu-first-moe-inference.md) and
[memory validation](gpu-first-memory-validation.md). It uses the same pinned
llama.cpp compatibility patch stack; its laboratory listener and model manifests
are separate from production.

For a fresh checkout, or after changing native code, build from the repository root. On macOS arm64, this builds Metal inference. On all other platforms this builds CPU-only inference. It builds the Go binary at the repository root and installs the native runtime payload under `build/lib/ollama`.

```shell
cmake -B build .
cmake --build build --parallel 8
./ollama serve
```

To install into a standard prefix layout:

```shell
cmake --install build --prefix /path/to/install
```

On all platforms except macOS arm64, to build GPU backends select the backends explicitly:

```shell
cmake -B build . -DOLLAMA_LLAMA_BACKENDS="cuda_v13;vulkan"
cmake --build build --parallel 8
```

Supported backend values are `cuda_v12`, `cuda_v13`, `rocm_v7_1`, `rocm_v7_2`, `vulkan`, `cuda_jetpack5`, and `cuda_jetpack6`.

Use standard CMake architecture overrides to narrow GPU builds for local hardware:

```shell
# CUDA
cmake -B build . -DOLLAMA_LLAMA_BACKENDS=cuda_v13 -DCMAKE_CUDA_ARCHITECTURES=native

# ROCm / HIP
cmake -B build . -DOLLAMA_LLAMA_BACKENDS=rocm_v7_2 -DCMAKE_HIP_ARCHITECTURES=gfx1100
```

You can tune GGML build options by setting `GGML_*` values during configure. For example, to disable CUDA flash attention kernels for local debugging:

```shell
cmake -B build . -DOLLAMA_LLAMA_BACKENDS=cuda_v12 -DGGML_CUDA_FA=OFF
```

### CUDA host waits

Small contiguous FP32 expert products can use indexed matvec when floating
matmul cannot tile their shape. Expert IDs stay on the GPU and are read again
on CUDA graph replay. Set `GGML_CUDA_MOE_F32_VEC=0` for an A/B control with the
synchronized fallback. With `GGML_CUDA_GRAPH_DEBUG=1`, the CUDA backend reports
the type, token count and expert count when a synchronized product prevents capture.

Start a runner with `WILDLLAMA_CUDA_SYNC_TRACE=1` to print counts and wall time
for ordinary and large-batch host waits when its CUDA backends shut down. The
trace measures the scheduler's CUDA stream fences and includes no prompt data.
Compare process CPU time separately from the trace's elapsed wait time.
The native server also groups the measured fences by its prefill, forward,
target readback, draft, draft catch-up, verification and rollback scopes.
Work submitted outside those scopes is included only in the backend totals.
The phase trace never changes the wait policy.

`WILDLLAMA_CUDA_PREFILL_BLOCKING=1` enables experimental blocking waits on
NVIDIA CUDA when a context synchronization has at least 128 evaluation tokens
queued. It records a host-wait event on the existing stream when work is still
pending. Other fences retain their existing synchronization behavior. Compare
prompt and generation timings, process CPU time, and output tokens against the
same build with the option off before enabling it for a workload.

`WILDLLAMA_CUDA_TARGET_BLOCKING=1` is a separate experiment for the target
output fence of a single-slot generation batch. The CUDA backend limits the
blocking policy to that host call. Prompt batches, the MTP draft and the
sampler keep their original synchronization paths. The phase trace reports
these waits independently of the selected policy.

For single-slot Qwen35 with Q8_0 KV, two MTP proposals and one SM120 GPU,
the launcher enables the target and prefill waits plus
`WILDLLAMA_CUDA_DRAFT_OUTPUT_BLOCKING`. The latter sleeps at the host readback
of draft output. Each switch accepts an explicit `0` override. The native
runner used directly enables these waits only when requested.

## macOS (Apple Silicon)

Additional prerequisites:

MLX Metal requires the Metal toolchain. Install [Xcode](https://developer.apple.com/xcode/) first, then:

```shell
xcodebuild -downloadComponent MetalToolchain
```

## Windows

Additional prerequisites:

- [Visual Studio 2022](https://visualstudio.microsoft.com/downloads/) including the Native Desktop Workload
- (Optional) AMD GPU support
    - [ROCm](https://rocm.docs.amd.com/en/latest/)
- (Optional) NVIDIA GPU support
    - [CUDA SDK](https://developer.nvidia.com/cuda-downloads?target_os=Windows&target_arch=x86_64&target_type=exe_network)
- (Optional) Vulkan GPU support
    - [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) - useful for AMD/Intel GPUs
- (Optional) MLX engine support
    - [CUDA 13+ SDK](https://developer.nvidia.com/cuda-downloads)
    - [cuDNN 9+](https://developer.nvidia.com/cudnn)

For Ninja builds, run CMake from a Developer PowerShell/Command Prompt or another shell where the Visual Studio compiler is available.

Windows build scripts also accept extracted CUDA toolkits outside Program Files.
They validate `nvcc --version`, skip removed/runtime-only directories and consult
persisted user/machine settings when an open terminal still has an obsolete
`CUDA_PATH`. A valid process override stays first. `-CudaDirectory` is explicit
and fails if unavailable; `-CudaVersion` in the native validation build pins the
requested minor/build instead of silently switching. Release presets retain
their existing same-major fallback. Verify lookup with
`scripts/tests/test-cuda-toolkit.ps1`; it neither installs CUDA nor loads the GPU.

For a mixed Windows installation, stage the primary CUDA backends in separate
`lib/ollama/cuda_v12` and `lib/ollama/cuda_v13` directories. Build both from
the same patched llama.cpp revision. Use CUDA 12 for a Pascal target such as
`61`. Verify the device code with `cuobjdump --list-elf` before installing.

The NemoChonk / Muse Glimmer companion has its own GGML ABI. To add a Pascal
build alongside an existing companion, run `scripts/build-nemochonk.ps1`
with `-SideBySide`, a fresh source and build directory, and the CUDA 12 toolkit.
Set `WILDLLAMA_CUDA_ARCHITECTURES` to include the actual device target.
Install the complete `nemochonk/cuda_v12` directory with its `engine.json`
and the matching primary CUDA 12 runtime DLLs. The default companion takes
priority on supported devices. The alternate must match the default source
and patch and pass file verification. Automatic placement can fall back to
CPU when no build supports the GPU. Explicit GPU requests report an error.

WildImage uses a separate GGML ABI. For a Pascal system, prepare a CUDA 12
WildImage package with `scripts/build-wildimage.ps1 -CudaArchitectures 61`
and the pinned image backend. Install the complete output in
`lib/wildimage/cuda_v12` beside the default package. Keep the configured path
on the default `sd-cli.exe`. The Windows service checks source revisions,
native inputs and the alternate binaries before selecting that directory.
Builds targeting only pre-SM70 cards omit the SM80 CuTe and CUTLASS paths.
They use the standard GGML and cuBLAS operations when available. Memory
limits and the profile's CPU fallback policy still apply.

> Building for Vulkan requires VULKAN_SDK environment variable:
> 
> PowerShell
> ```powershell
> $env:VULKAN_SDK="C:\VulkanSDK\<version>"
> ```
> CMD
> ```cmd
> set VULKAN_SDK=C:\VulkanSDK\<version>
> ```

## Windows (ARM)

Windows ARM does not support additional acceleration libraries at this time.

## Linux

Additional prerequisites:

- (Optional) AMD GPU support
    - [ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/quick-start.html)
- (Optional) NVIDIA GPU support
    - [CUDA SDK](https://developer.nvidia.com/cuda-downloads)
- (Optional) Vulkan GPU support
    - [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) - useful for AMD/Intel GPUs
    - Or install via package manager: `sudo apt install vulkan-sdk` (Ubuntu/Debian) or `sudo dnf install vulkan-sdk` (Fedora/CentOS)
- (Optional) MLX engine support
    - [CUDA 13+ SDK](https://developer.nvidia.com/cuda-downloads)
    - [cuDNN 9+](https://developer.nvidia.com/cudnn)
    - OpenBLAS/LAPACK: `sudo apt install libopenblas-dev liblapack-dev liblapacke-dev` (Ubuntu/Debian)
> [!IMPORTANT]
> Ensure prerequisites are in `PATH` before running CMake.

## Inkling 2 Mini (optional)

GGUFs declaring `inkling2_loop` use an architecture-specific llama.cpp engine
beside the primary runner, in `lib/ollama/inkling2/`. Selection uses model
metadata, including for renamed models. Keep the engine's GGML libraries in
that directory. The CUDA 13.5 dependencies can be shared with the main install.

On Windows x64 with CUDA 13, install the pinned, checksum-verified release:

```powershell
./scripts/install-inkling-engine.ps1 -InstallRoot F:/WildLlama
```

For a CUDA 12 companion, keep the pinned Windows installation and build
the same release from its unmodified source with the CUDA 12 native
environment and the target device architecture. Use separate directories.

```powershell
./scripts/build-inkling-cuda12.ps1 -SourceDir $source -BuildDir $build -StageDir $stage
```

The optional package lives under `lib/ollama/inkling2/cuda_v12/`. It uses
the primary CUDA 12 runtime DLLs and private GGML plugins. Selection checks
the release, source revision, target and file hashes before scheduling.

For a matching CPU, Metal or Linux build, install the server and its backend
libraries from [llama.cpp b12728](https://github.com/ggml-org/llama.cpp/releases/tag/b12728)
into the same directory relative to the primary runner. The verified Windows
path supports text, native chat tools and the external BF16 vision projector.
The engine accounts for the vision graph during GPU fitting. Leave the custom
WildLlama MoE SSD weight budget unset for this engine. An explicit positive
budget prevents loading because upstream cannot enforce it.

## Muse Glimmer 1.5 and DFlash-2

The GGUF architecture `muse-glimmer` uses the same pinned runner as
NemoChonk. Build it with the command below. The Muse template comes from
the target GGUF. The projector is optional and is initialized on demand.

For `/api/pull`, pass the target in `hf_file` and the companion in `hf_draft`
at the same `hf_revision`. The catalog lists assistants separately in
`drafts`. Each assistant is bound to the manifest and checked against
the target before use. The optional `hf_projector` is a separate layer.
Set `speculative_type` to `draft-dflash2` with `draft_num_predict` at 15.
The target verifies all proposals. The assistant uses a small FP16 sliding
cache even when the target uses FP8. With automatic layer placement, the
runner reserves room for the companion before fitting the target.

For coding on a 16 GiB Blackwell GPU, the validated configuration uses an
IQ3_S target, Q4_0 assistant, one slot, 131072 total context tokens, a
512-token batch and a 256-token physical batch. Use Flash Attention and
FP8 KV on supported GPUs. The recommended sampling values are temperature
1, top-p 0.95, top-k 64, min-p 0 and repeat penalty 1. The supported effort
levels for the 1.5 template are low, medium, high (default) and xhigh.

At 15 proposals with one GPU-backed slot and a physical batch of at least
128, a match of 12 input tokens can propose a verified copy of up to 31
tokens, then up to 127 after a complete match. Misses use DFlash-2. An
index uses up to 512 KiB per slot and contains only input offsets.
Use `WILDLLAMA_MUSE_LOOKUP=0` to disable this path or
`WILDLLAMA_MUSE_TOPK=0` to disable the exact top-k shortlist.
For dense IQ3_S tiles of 9–16 tokens on SM 12.0, the Muse process also
stages a 2 KiB codebook per thread block and unpacks high bits and scales
from register words. Set `WILDLLAMA_MUSE_GRID=0` to use the ordinary
kernel. The SM 12.0 prompt kernel also shares the IQ3_S codebook across
the block on wider tiles. It keeps the original weights and arithmetic.

For sampled Muse text, one CUDA slot with 15 DFlash-2 proposals can
verify a tree in the same 16 rows as a linear draft. Each token sees
only the prompt and its own ancestors. The verifier uses the actual
proposal probabilities and the target sampler, then retains just the
accepted path in both caches. Branch priorities affect the amount of
work reused, never the target distribution. The extra random draws
can change the output for a fixed seed. Greedy decoding, grammars,
incompatible sampling modes and unsupported cache layouts keep the
linear path. Set `WILDLLAMA_MUSE_TREE=0` to disable tree verification
and its short prompt checkpoint optimizations. The tree code adapts
[glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo/tree/c1aef6c98a207876c9cf0c3b61d26fbdb01f2e64)
under the [MIT license](../llama/nemochonk/LICENSE.glimmer-turbo).

When fitting layers automatically with this profile, reserve another
16 MiB for the exact CUDA shortlist. It retains full FP32 scores on
the GPU for ties and raw score requests. Ineligible batches use the
ordinary transfer. Set `WILDLLAMA_MUSE_PACK=0` to disable it.
The single-slot CUDA runner requests blocking host waits and passive
OpenMP workers. Use `WILDLLAMA_MUSE_BLOCKING=0` and
`OMP_WAIT_POLICY=ACTIVE` to override those settings for the runner.
On a machine with an available CUDA GPU, pass `-TestCuda` to the
companion build script to compare packed scores and their full backup
with a CPU reference, including ties and non-finite scores.

By default `LLAMA_ARG_CTX_CHECKPOINTS` retains
up to eight sliding-window snapshots for prompt reuse.

### Ternary Muse weights

The Muse runner also consumes TQ1_G (GGML type 144, 58 bytes per
256 weights). Its per-group gains, input scales and rotations differ from
TQ1_0. The GGUF metadata reader and the runner dispatch on the tensor type.
Mixed models retain their other native tensor types. The loader applies the
LoRA branch to the original activations and transforms the base branch only.
A DFlash-2 assistant that borrows the target's embedding and output
projection also borrows their transforms.

The format and reference implementation come from
[LoyalAI](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/tree/1942c4667ec1ac4ba2c64513739f3b99390ab983).
The placement of the adapter follows the
[LoRA integration patch](https://huggingface.co/kelsey1337/Loyal-Puli-1.5-30B-abliteration-lora/tree/b794e06d37b8f29012a556f44db07df83c64c137).
The local CUDA path operates on packed trits. It uses integer dot products
and a fast Hadamard transform. The SM 6.1 graph override is scoped to
the packed Muse child process.

Use the regular model API to attach a local LoRA and optionally a matching
DFlash-2 assistant. With `speculative_type=auto` and a positive
`draft_num_predict`, the scheduler checks space for the target, assistant
and both caches before launching a packed Muse target on one CUDA device.
When headroom is insufficient the assistant stays on disk. The stored
configuration is preserved for a later launch. Explicit
`speculative_type=draft-dflash2` allows testing a specific placement.
Use the same patch for both CUDA generations and stage each build into
an empty destination. Verify both engine receipts before deployment.

## NemoChonk Nano (optional)

The GGUF architecture key `nemochonk` selects the companion runner in
`lib/ollama/nemochonk/`. Build it in Native mode alongside the primary
server. Use an empty stage and dedicated source and build directories.
The script pins llama.cpp and verifies the patch before compiling.

```powershell
. ./scripts/enter-windows-build-env.ps1 -Mode Native
$root = Join-Path $env:WILDLLAMA_BUILD_ROOT 'nemo'
./scripts/build-nemochonk.ps1 -SourceDir "$root/src" -BuildDir "$root/build" -StageDir "$root/stage"
```

Deploy the staged companion directory as a unit with a matching WildLlama
executable. The companion uses its own GGML libraries, a pinned Mistral
chat template and the installation's CUDA dependencies. The template handles
tools, images and `low`, `high` or `max` reasoning. Import all GGUF shards
and the compatible projector together, keeping their original names.

For large MoEs, use `LLAMA_ARG_CPU_MOE=1`, `LLAMA_ARG_MOE_CACHE_MIB=auto`
and a positive fit target. The companion sizes the expert cache after
accounting for context and compute buffers. The host weight limit covers
all text weights outside VRAM. Leave additional RAM for the OS, runtime,
checkpoints and optional projector. In resident mode, allow enough RAM
for every host expert. The companion does not implement the primary engine's
bounded SSD paging, GPU-exclusive mode or managed VRAM cap.
`LLAMA_ARG_MOE_CACHE_CPU_SHARE` sets the fraction of cache misses computed
on the CPU after the GPU cache fills. Measure this per system.
`WILDLLAMA_NEMO_THREADS` sets the CPU thread count (1–256) for the
prompt and generation unless the request sets `num_thread`.
`WILDLLAMA_NEMO_LOOKUP` selects the expert cache lookup location
(`host` or `device`). Leave either setting empty for automatic selection.
Host lookup still computes resident experts on the GPU.

For an external NemoChonk MTP head, start with one proposal. On a single
CUDA device with automatic placement, the companion compares the two Q8_0
vocabulary tensors byte for byte at load time. It reuses matching tensors
for the lifetime of the pair and returns saved device space to the automatic
expert cache. Different weights are loaded separately. Explicit cache sizes
and fit margins still apply. Compare generation time on your workload
after loading and check how often the target accepts a proposal.

To test cache-only MTP passes with a loaded model, set `WILDLLAMA_NEMO_TEST_PORT`
to the loopback port of an isolated NemoChonk `llama-server` with an active
draft head. Run `go test ./llm -run '^TestNemoChonkMTPTransition$' -count=1`.
This check sends short synthetic prompts, including one larger than the draft
microbatch. Without that port it skips the integration check.

With on-demand vision, the first image loads one host copy of the projector.
Encoder workspaces are released after each batch. Insufficient device scratch
space selects CPU encoding. The model retains its full context allocation.

## MLX Engine (Optional)

The MLX engine enables running safetensor based models. On macOS arm64, MLX is enabled by default. On other platforms, MLX backends are selected with `OLLAMA_MLX_BACKENDS`.

### CUDA

Requires CUDA 13+ and [cuDNN](https://developer.nvidia.com/cudnn) 9+.

```shell
cmake -B build . -DOLLAMA_MLX_BACKENDS=cuda_v13
cmake --build build --parallel 8
```

### Local MLX source overrides

To build against a local checkout of MLX and/or MLX-C (useful for development), set environment variables before running CMake:

```shell
export OLLAMA_MLX_SOURCE=/path/to/mlx
export OLLAMA_MLX_C_SOURCE=/path/to/mlx-c
```

On macOS arm64:

```shell
OLLAMA_MLX_SOURCE=../mlx OLLAMA_MLX_C_SOURCE=../mlx-c cmake -B build .
cmake --build build --parallel 8
```

For CUDA:

```powershell
$env:OLLAMA_MLX_SOURCE="../mlx"
$env:OLLAMA_MLX_C_SOURCE="../mlx-c"
cmake -B build . -DOLLAMA_MLX_BACKENDS=cuda_v13
cmake --build build --parallel 8
```

## Docker

```shell
docker build .
```

### ROCm

```shell
docker build --build-arg FLAVOR=rocm .
```

## Running tests

To run tests, use `go test`:

```shell
go test ./...
```

## Library detection

Ollama looks for native helper binaries and acceleration libraries in installed and local development layouts:

* `../lib/ollama` for standard installs where `ollama` is under `bin/`
* `./lib/ollama` for Windows release-style payloads and local dist output
* `.` for macOS release artifacts that colocate helpers with `ollama`
* `build/lib/ollama` and `dist/<platform>/lib/ollama` for local development builds

If the libraries are not found, Ollama will not run with any acceleration libraries.

## Hugging Face GGUF downloads

Model names allow 96 characters so valid Hub repository names are accepted.
When the Hub registry reports a sharded GGUF repository, the puller resolves
the requested quantization through the Hub file API and downloads each shard
through the existing resumable, SHA-256-verified blob downloader. Import keeps
the original shards instead of merging or copying their weights. A single
`mmproj` GGUF is included automatically when the repository provides one.

## MiniMax H3 video continuation

The local server needs FFmpeg and FFprobe on PATH, with libvpx and libopus.
The media runner must advertise `minimax_video_history` and `minimax_video_windows`.
Send the binary clip with a Content-Length of up to 16 GiB to
`POST /api/videos/sources`. Consume newline-delimited JSON until `source` or
`error`. Preview with `GET /api/videos/sources/:id` (range requests supported).
Delete the temporary copy with `DELETE` on the same URL when detaching it.
Queued jobs and resumable checkpoints retain their inputs.

Use the MiniMax `i2v` job endpoint with `source_id`, `include_source` and an
`extension` in the long-video format with motion enabled. Omit the image asset.
The server reads dimensions and duration from the prepared copy. Seconds and
window prompts describe new material only. Only the last 5, 22, 39 or 56 frames
and corresponding stereo audio enter the first sampling window. The final mux
removes duplicate frames and blends 30 ms of sound at the seam.
A compatible 24 fps VP8 input can keep its video packets after a full
keyframe and timestamp check. The normal crop, scale and transcode path
handles other inputs. See [MiniMax long video](minimax-h3-long-video.md)
for continuation, recovery and hardware-specific controls.

## Image model library

`GET /api/images/library` returns `models_dir`, numeric `revision`, `components`
and `pipelines` arrays. Components have opaque path-derived `id`, `name`, `path`,
`roles`, byte `size`, `ready`, `managed`, optional pinned Hugging Face `source_url`,
`profile_ids`/`profile_names`, `pipeline_ids`, `can_delete` and `delete_reason`.
Pipelines have `id`, `name`, profile references, `component_ids`, `can_remove` and
`remove_reason`. The scan reads manifests and file metadata only; it does not hash
weights, load models or contact the network. Unreferenced installed files remain
visible. Links and hidden incoming downloads are skipped. `truncated: true`
indicates an incomplete or ambiguous inventory and disables physical deletion.

`POST /api/images/library/delete` accepts `{kind: "component" | "pipeline", id,
revision, delete_files, confirm_profiles}`. A pipeline with profiles requires
`confirm_profiles: true`; removal drops those profiles and selects the first
remaining profile as default, or an empty default when none remain. With
`delete_files: false`, only the pipeline registration is removed. Physical
deletion preserves externally referenced files and components shared by another
pipeline/profile. Components can only be deleted explicitly with
`delete_files: true` when unreferenced and inside the configured model root.
Running/queued/still-stopping jobs block these operations. Unknown IDs return 404;
stale revisions, missing confirmation and unsafe references return 409.

A successful response includes `removed`, `deleted_files`, `retained_files`,
updated `config` and `library`. Deletion uses confined, individual file renames
and unlinks, never recursive directory removal. `library-delete.json` is a small
durable transaction receipt: startup restores staged files if configuration was
not published, or completes deletion after publication. Configuration/imports
and library mutations are serialized; requests prepared against an old revision
cannot enqueue generation after their profile/components have been removed.

Adding models reuses `/api/images/models/install`, `/import` (manifest references),
`/inventory` and `/copy` (verified local copies); LoRAs reuse
`/api/images/loras/install`. This library does not advertise architecture support
beyond the existing pinned runner. CPU regression checks:
`go test -race ./server -run '^TestImage' -count=1`.

Windows text-runner load logs report the minimum observed physical and commit
headroom per stage in MiB. Commit headroom measures how much additional memory
Windows can promise the process. Use page-out counters to diagnose actual
paging. Under host pressure the native loader bounds advisory file prefetch;
model mapping, context length and GPU layer placement keep their configured values.

## FLiTo 4-Step DMD (research only)

Read [the model license](../mesh/LICENSE_MODEL) and [component notices](../mesh/NOTICE.md).
On Windows x64 the 3D worker reuses the local narration tts interpreter (Python 3.12, CUDA PyTorch,
Pillow, scipy, numpy, safetensors and onnxruntime). No voice or audio weights are loaded.
After building the Go server, run `./scripts/install-mesh.ps1 -WildllamaRoot F:\WildLlama` with the appropriate
installation root and optionally `-ModelsDir`. Private FlexiCubes and simplification libraries go in
`runtime/mesh`, scripts in `lib/mesh`, and the five original pinned assets in `<models>/3d/apple-FLiTo`.
Model installation can also be repeated from Wildgoose. The generator needs a BF16-capable CUDA GPU.

The desktop posts a local PNG, JPEG or WebP to `/api/meshes/generate` with JSON options in
`X-Wildllama-Mesh`. NDJSON progress ends with an object ID or an error. Disconnecting cancels the
process tree. The GPU lease starts after upload. The 256³ surface is always decoded before optional
simplification. The target is approximate and never upsamples a smaller original. One folder per
successful object in `<parent of models>/meshes` holds the original image, thumbnail, metadata and GLB.
OBJ and PLY are converted offline on demand. No server uploads to third parties.

Tests use `go test ./imagegen ./server -run 'TestMesh|TestImageGPUGate'` in the Windows Go
environment and `<tts-python> -B mesh/test_mesh.py <installation>/runtime/mesh`.
