# Local image generation

WildLlama can run a separate diffusion pipeline through its own HTTP API. The
bundled `stable-diffusion.cpp` runner runs in a child process with its own ggml
libraries. It does not replace the text runner or load image DLLs into it.
Existing chat, completion, embedding, model profiles and text memory controls
retain their existing interfaces.

Image progress reports the current stage, not an estimated percentage of the
whole request. Tensor selection headers are distinct from transfer counters.
After a transfer completes, the active encode/decode/sampling stage resumes even
if its GPU graph emits no intermediate progress. `timings.phase_started_at`
allows a live stage clock; absent counters mean indeterminate progress.

Native terminal bars are flushed at their ANSI end marker, without waiting for
the next step's carriage return. `progress.sampling_current`/`sampling_total`
retain completed denoising steps through component transfers and final decoding;
they reset on a new batch image or retry. These counters are distinct from the
current stage's tensor/tile counters. `GET /api/images/jobs?limit=20&summary=true`
provides bounded polling without prompt/profile snapshots or filesystem scans.

`GET /api/images/assets/:id/:filename/metadata` returns the immutable positive
and negative prompts (including profile prefixes), CFG, steps, sampler, profile
and model identity alongside the output's dimensions and seed. These facts live
in the per-asset SQLite catalog independently of the 200 recent jobs. Existing
outputs are upgraded from historical job snapshots where available; unavailable
old settings return `generation: null`, never current profile defaults. Metadata
is fetched on demand, is not added to gallery polling payloads, and is deleted
with the asset. Optional `session_id` enforces the same chat ownership.

## Existing local models

The Image tab can inspect a local model folder and copy selected components into
WildLlama without a network download. Copy jobs stream and verify each file,
preserve its source, and publish a bundle only after all selected files succeed.
Cancellation removes only the job's own unfinished copies. Component paths,
precision, byte counts, compatibility hints and adapter strengths are visible.

A Qwen Image 2.1 base pipeline can use its FP8 diffusion model, Comfy tensorwise
INT8/ConvRot text encoder, BF16 VAE and compatible local LoRA. An encoder containing
the matching vision tower can supply both text and reference-image conditioning
from the same physical file. Header inspection distinguishes this from a
text-only GGUF encoder that needs a separate projector.

Profiles keep their own sampling settings. The supplied local Comfy profile uses
Euler/simple, 25 steps and CFG 1; it does not inherit the Turbo sigma schedule.
LoRAs are explicit `{path, scale}` entries: zero disables an adapter. Quantized
model adapters apply at runtime rather than expanding and rewriting the base
weights. Model quantization, base/Turbo training and LoRA strength are independent
choices.

## MOSS-Image SFT

The MOSS recipe installs the pinned Q8 diffusion model, Heretic DHQ Qwen3.5
9B encoder, official FLUX.2 VAE and MOSS tokenizer, and both published F16
LoRA checkpoints. The download is 11,903,865,129 bytes. The saved profile
starts with the current 1,750-step LoRA at 0.8, the author's prompt trigger,
1024 × 1024, Euler/discrete, 30 steps and CFG 3. The 2,000-step variant is
available in the LoRA library for manual substitution at 0.7.

The profile defaults to exclusive GPU use and staged components. The recipe
provides text-to-image generation. For reference edits, select the optional
[MOSS-Image-Edit-HQ armV5 adapter](https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ)
in the profile's MOSS edit slot. The download is 495,529,280 bytes and uses the
normal verified LoRA transfer queue. An edit uses the existing VAE to encode the
references at up to 384 pixels on the long edge. Output resolution is set
independently. The generator's selected LoRAs remain active in either mode.

The native path backports [stable-diffusion.cpp PR 2203](https://github.com/leejet/stable-diffusion.cpp/pull/2203)
at `a613c58f216a58a66534204174a55c5ac1657557` onto the pinned WildImage source.
The image runtime advertises `moss_edit` after building that patch. Profiles
only load the edit adapter when a request includes references.

## RAM backing and sequential components

New image profiles enable `offload_to_cpu` as a fallback policy. A GPU-resident
attempt runs first. With `stage_components`, the encoder and VAE load on demand
and release their GPU copies between phases while the denoiser stays on the GPU
across sampling steps. After all sampling and hires passes, inactive reloadable
weights (including the resident denoiser) are released before final VAE decode,
avoiding overlap with its large compute buffer. A later generation can reload
them; protected/shared blocks are preserved. Only a classified GPU memory failure
moves weights to RAM backing while retaining GPU computation. Inactive host weights can be evicted and
loaded again from their original files under pressure. `stage_components` also
releases an inactive component's weights at the phase boundary; it can remain
enabled together with RAM backing. Conditioning, references and latents required
by the next phase remain available. Explicit `encoder_on_cpu` and `vae_on_cpu`
choose CPU computation independently. With RAM offload disabled, sequential mode
retains its previous lazy disk-backed behavior.

The active image profile supplies both memory settings. `max_ram_mib=0` selects
bounded Auto: available physical RAM minus the larger of 1 GiB or 5% of total
physical RAM. An explicit RAM value is a ceiling and is only reduced if that
available allowance is smaller. Explicit RAM/VRAM values are never increased or
borrowed from a text profile. Admission may reduce the job's temporary GPU target
without changing the saved profile.

The native RAM ledger admits managed tensor storage, reference decoding, host
weights, CPU workspaces/cache and conditioning payloads before allocation. Copy,
growth and scratch buffers reserve their overlapping lifetimes. Graph cuts run
within either GPU or CPU capacity; inactive reloadable weights are reclaimed first.
This is a managed allocation budget, not an operating-system process RSS quota:
library/driver overhead, small metadata and reclaimable filesystem cache remain
outside its scope. Unknown/insufficient automatic RAM never becomes unlimited.

The image profile's free-VRAM headroom defaults to 256 MiB. This is a free-memory
margin, not a 256 MiB allocation ceiling. When RAM fallback is enabled, an
unavailable GPU can select CPU initially. A classified GPU memory failure can
advance through clean contexts: GPU-resident weights, RAM-backed weights with GPU
computation, then CPU computation if GPU working data still cannot fit. Every
attempt preserves references/order, seed, model precision and sampling settings. A completed PNG,
cancellation, RAM-budget failure or unrelated error never triggers that retry.
CPU execution can be much slower. If the working data cannot fit either allowance,
the job reports a memory error instead of exceeding its managed budget.

### Exact conditioning cache on SSD

The private patched runner can persist prompt-encoder outputs using the
`conditioning_cache_mib` budget (default 256 MiB; 0 disables it). It stores the
original float32/int32 tensor bits, without quantization or approximate reuse.
The cache has checksummed entries, bounded allocations, atomic publication,
cross-process locking and LRU eviction. Unsupported conditioning structures or
cache/filesystem failures use the normal encoder path. No persistent GPU tensor
or RAM model cache is added.

Keys include the native runtime manifest, effective profile, model file identities,
encoder/LoRA/reference content hashes and every actual conditioning parameter.
Reliable filesystem change times invalidate weight-digest memoization, including
same-size edits with a restored mtime. The first unchanged encoder signature may
need a full file read; its real progress is reported separately from generation.
Sampling seeds, steps, CFG, sampler, sigmas, scheduler, profile IDs and live
RAM/VRAM admission budgets do not invalidate
deterministic conditioning; model, adapter, encoder and backend changes still do.
The current memory budget is still enforced when reading a cached entry.
The supported lazy
disk parameter backend can avoid encoder computation on a hit; actual loading
time and peak memory still depend on the selected model and backend.

`sage_attention` is an optional diffusion kernel. It uses reduced-precision
attention on supported CUDA devices and can produce different pixels at the
same seed. Existing profiles default to Flash Attention without Sage.
`scripts/benchmark-wildimage.py` compares fixed-seed jobs, timings, sampled
device memory and decoded pixels before enabling a kernel.

`scripts/build-wildimage.ps1` applies the maintained patch to the pinned source and
uses the released GGML DLLs after an ABI/name-length probe. Only image-core/CLI
code is rebuilt; the text engine and the released GGML CUDA kernels are separate.
Supported scaled FP8 projections share activation packing inside a generation,
with FP32 accumulation and the original LoRA/scaling order. This is exact
intermediate computation sharing, not an image cache or skipped denoising steps.
See `third_party/wildimage/README.md` for native tests and kernel fallback rules.

## Qwen Image 2.1 Omni

For two to four inputs, the server links numbered Portuguese and English
references such as `imagem 1` or `second photo` to Qwen's `<image1>` and
`<image2>` visual slots in every positive prompt. The original request,
quoted text and negative prompt stay intact. The optional `reference_focus`
array follows `reference_images` order. Each entry is either `{}` for the
whole image or an original-pixel rectangle with `x`, `y`, `width` and
`height` (minimum 8 × 8). The runner receives one lossless temporary crop
per selected input for both encoders, reused across a series. The original
first image still determines the canvas when preserving reference size, and
must be whole when it is also the inpaint base.

The [Omni FP8 recipe](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized)
uses 35 steps, CFG 5 and ER-SDE with Simple. WildImage follows the
[ComfyUI Qwen Image 2.1](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/supported_models.py)
time grid for this combination. Simple selects from 10,000 shifted times
with mu 0.69. ER-SDE starts slightly below sigma 1 to keep the signal-to-noise
calculation finite. Explicit sigmas and flow shifts keep their own schedules.

The 8-step Turbo LoRA preset uses Euler, CFG 1 and a resolution-dependent
schedule. Negative guidance is inactive at CFG 1. Switching off the preset
restores the saved sampling settings. LoRA loading tags leave no extra
line breaks in the Omni prompt.

Qwen Image 2.1 edits share the same working pixels between the vision encoder
and the VAE. When the reference grid changes, WildImage filters premultiplied
colors with Lanczos before converting back to straight alpha. Matching grids
bypass filtering. The runner processes full-size references one at a time.
These changes can affect pixels at a fixed seed. Keep the runner revision
with the generation settings for comparisons.

## Qwen Image 2.1 Turbo

The supported download recipes assemble a complete pipeline:

| Component | Source |
| --- | --- |
| Diffusion model | [AtomicChat/Qwen-Image-2.1-Turbo-GGUF](https://huggingface.co/AtomicChat/Qwen-Image-2.1-Turbo-GGUF) |
| Text encoder | [AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF) |
| VAE | The Qwen Image **2.1** VAE from [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) |
| Vision projector | The matching encoder repository's projector, needed for reference-image editing |

The encoder repository alone is not an image generator. Other Qwen Image/Wan VAE
files cannot be substituted for the 2.1 VAE. Recipes record exact source revisions,
component roles, lengths and SHA-256 digests. Downloads resume in the image model
directory; a pipeline becomes ready only after its required components validate.
Weights and generated files remain outside the Git repository.

The Turbo preset uses **Euler, 8 steps, CFG 1** and its matching sigma schedule.
Width and height must be multiples of 32. Advanced overrides remain configurable;
changing a distilled model's steps or guidance is not automatically an improvement.

Each profile can enable `preserve_reference_size` (default `false`). With one or
more references, the first original's verified pixel dimensions select the nearest
supported output size. Each axis rounds to a multiple of 32 within 64–4096; if the
original exceeds 4096 on either axis, both axes first scale proportionally to fit.
For example, 1920×1080 selects 1920×1088, and 8192×4096 selects 4096×2048. The
native pipeline resamples its working tensors normally: the uploaded original is
not modified, copied, padded or cropped. Width/height request overrides are ignored
only while this preference and a reference are both present. Without a reference,
the profile defaults and normal request overrides retain their existing behavior.
Job generation summaries record the effective native width/height and the profile
preference; retries with the same request ID preserve the original job snapshot.

## GPU coordination

The default **exclusive** mode closes admission for new text inference, waits for
active HTTP streams to finish, unloads resident text models and confirms their
removal before generating. It saves the image before restoring the previous text
models and their effective profiles. Restore failures are reported separately and
do not delete a successful image. Conversation messages are unaffected, although
an unloaded model's KV cache must be rebuilt on its next turn.

Requests may set `count` from 1 to 8. Images run sequentially under one GPU lease,
with one unload/restore cycle for text; results are published durably one by one.
`results` contains the ordered batch, while `result` remains its first output for
older clients. Explicit seeds increment safely through the batch. Later failures
or cancellation preserve already completed images and still attempt restoration.
Cancelling a queued request records its terminal state immediately and releases
its queue slot. Surviving requests retain FIFO order; a cancelled request does
not unload or restore a text model when the worker reaches it.

An explicit `defer_text_restore` request can defer a successful full batch's text
warmup until the next text request. Failure or early cancellation retains normal
restoration. Completion and late cancellation have a single synchronization point
so a committed deferred success cannot become a cancelled job without restoration.
Jobs retain chat IDs, parent asset IDs and effective generation summaries for
recovery and reference-image follow-ups; API queries can filter by session ID.

The queued job rechecks runner availability before unloading text. Restoration
briefly observes released GPU memory to allow delayed CUDA accounting to catch up,
then lets the normal text scheduler restore the saved profiles. Other programs
cannot extend that observation into an indefinite wait. Models requested with
`keep_alive=0` remain on demand instead of receiving an unnecessary warm reload.

Outputs receive a full PNG integrity check, including compressed pixels and
checksums, after checking the requested dimension bounds. Validation buffers are
not retained between jobs. If the runner finishes saving before a late
failure or cancellation, the validated image remains available alongside the
operation's error and any restoration warnings.

**Auto** uses the safe exclusive policy unless coexistence can be established.
Explicit **simultaneous** mode checks available GPU memory and permits matching
resident text runners. Loading or reconfiguring another text runner is refused
while an image job is active. This avoids a background embedding or chat request
unexpectedly consuming the memory admitted for the image.

| Image setting | Scope |
| --- | --- |
| `max_vram_mib` | Diffusion runner fitting/streaming target. It is **not** a hard driver-wide CUDA allocation quota. |
| `vram_reserve_mib` | Active image profile's free-GPU margin, default 256 MiB, checked by admission and native allocations. Explicit zero stays zero; other programs can still allocate memory afterward. |
| `max_ram_mib` | Active image profile's managed host allocation ceiling; 0 uses bounded Auto with a physical-memory reserve. |
| `offload_to_cpu` | Permit RAM-backed weights with GPU staging, then CPU computation only after classified GPU memory failures. The initial attempt prefers GPU residency. Defaults to true for new profiles. |
| `encoder_on_cpu`, `vae_on_cpu` | Explicit CPU computation for those components. |
| `stage_components` | Release inactive component weights between phases. Works with RAM backing; without RAM offload, preserves lazy disk-backed execution. |
| `vae_tiling` | Optional VAE memory reduction, separate from diffusion sampling. |
| `preserve_reference_size` | Choose the nearest supported canvas from the first reference's pixel dimensions; defaults to `false` and leaves original files unchanged. |
| Text `moe_ram_limit_mib` / `gpu_vram_limit_mib` | Continue to apply to their documented text-runner scopes; they do not become diffusion-process limits. |

There is no claim of a process-wide RSS cap, system-wide swap prevention or
guaranteed fit from GGUF file sizes. Resolution, workspaces, VAE, conditioning,
projector, CPU placement and other applications all affect the actual footprint.

The runner uses its compatible Flash Attention and staged/offloaded execution.
Text-only MTP, paged KV, speculative verification and text CUDA graph patches
are not applied to a diffusion architecture. Approximate denoising skips are not
silently enabled. The optimization shared with the text product is resource
coordination, bounded work, validated configuration and visible lifecycle state.

## API

All endpoints are additive under `/api/images`:

- `GET /config`, `PATCH /config`: persisted configuration and named profiles.
- `GET /models`: installed pipeline bundles, recipes and runner availability.
- `POST /models/install`, `POST /models/import`: validated recipe installation or
  a local pipeline manifest.
- `POST /models/inventory`, `POST /models/copy`: bounded local component inspection
  and asynchronous, verified copying without modifying source files.
- `POST /jobs`, `GET /jobs`, `GET /jobs/:id`: asynchronous generation and progress.
- `POST /jobs/:id/cancel`: cancellation, child cleanup and text restoration.
- `GET /assets/:job_id/:filename`: registered generated image assets.
- `POST /assets`: upload a PNG, JPEG or WebP reference image for editing. The
  server validates and registers its own copy; the user's original is unchanged.
- `GET /loras`, `GET /loras/files?repository=owner/repo`, `POST /loras/install`:
  inspect the adapter library, preview immutable Hugging Face file metadata and
  explicitly download one selected adapter. Size and revision are shown before
  download. Checksums and LoRA layout validate before publication; downloading an
  adapter never enables it in a profile.

Generation accepts `request_id` for idempotent submission. A client that loses
the submit response can find the job with `GET /jobs?request_id=...` or cancel
through `POST /jobs/by-request/:request_id/cancel`. A restart marks unfinished jobs
interrupted instead of silently starting them again. Terminal history is bounded;
saved image assets are not removed with history trimming.

```json
{
  "profile_id": "qwen-image-2.1-turbo",
  "prompt": "A watercolor illustration of a llama reading beside a window",
  "width": 1024,
  "height": 1024,
  "seed": 42
}
```

Omitting optional generation parameters uses the selected saved profile. Reference
edits use uploaded or generated asset IDs in `reference_images`, never model-generated shell
commands or arbitrary server file paths. Progress distinguishes waiting, text
unloading, image loading, generation, saving and text restoration.

Reference uploads may include `request_id` and `session_id` query parameters.
The original bytes are retained unchanged. An exact retry returns the same asset;
reusing the ID with another body, media type or session returns a conflict. The
`image_upload_idempotency` capability advertises this additive behavior. Missing
or modified saved originals are reported rather than silently replaced.

Image data directories default beside the configured model directory. Set
`WILDLLAMA_IMAGES_DIR` or choose explicit directories in the configuration to keep
models, working files and outputs on a dedicated drive. The portable Windows
bundle places its isolated engine in `lib/wildimage`.

## Wildgoose

**Integrations → Image** generates or edits images and selects a pipeline and profile, resolution, seed, sampling,
GPU policy, placement, paths and advanced settings. Assistant instructions control
when to use the image tool; the profile's prompt prefix supplies an optional visual
style. They are separate from the conversation model's system prompt. Choose an
image file as a reference and describe the requested changes to create an edited
copy, or reuse a previous result's asset ID.

LoRA downloads live in the **WildLlama → Models** screen. Image profiles select
ready adapters from that library and save individual strengths. Existing local
bundle adapters appear there too. Files with identical generic names are
distinguished by repository; manual paths remain an advanced option.

The local `gerar_imagem` tool submits a structured request after the requesting
text inference stream has ended. It pauses background indexing at its existing
safe checkpoints; WildLlama enforces actual inference admission. It returns a
reusable asset ID, original path, seed and a bounded user-only thumbnail. A
text-only conversation model receives the descriptor rather than image pixels.
Generated originals are registered as deliverables and survive temporary cleanup.

Transient submit and progress failures use bounded retries with the same request
ID and payload, so losing an acknowledgement does not start a second generation.
A saved image, its terminal operation status and text-restoration warnings are
reported separately. The chat's image tool has a one-hour minimum deadline for
the complete unload/generate/restore cycle; ordinary MCP calls keep their configured
deadlines, and explicit cancellation remains available throughout.

Small tests cover configuration, admission, cancellation, restore failures,
idempotency, downloads and asset handling without loading a large image model.
Actual image quality, peak memory and throughput must be measured with the complete
selected pipeline on an available GPU; model-free tests do not establish them.

Individual assets can be removed with `DELETE /api/images/assets/:id/:filename`,
optionally scoped by `session_id`. The server rejects active outputs/references,
keeps batch siblings, and collects unshared managed input copies. Only registered
output paths are accepted; source photos, models and shared runtime caches are
never deletion targets. An empty per-image directory and its task recovery file
are removed after the final output disappears. Durable deletion records fence
upload replay and sanitize recovered task/catalog state after restart; completed
cleanup records do not repeat filesystem scans on subsequent deletions.

`GET /api/images/gallery?tz=America/Sao_Paulo` lists generation dates and counts
from the asset catalog, independently of recent jobs. Add `day=YYYY-MM-DD`
(or `day=undated`) for the latest 20 results in a group, and pass its nonempty
`next` as `before` to continue. Results contain asset metadata; open originals
and generation parameters through the existing asset endpoints.

## Resuming a text conversation after GPU switching

When an exclusive image job suspends a single-slot text model, WildLlama can
save its idle native prompt state under `OLLAMA_MODELS/.image-handoff`. The
server keeps at most one checkpoint, expires it after 30 minutes and removes it
after use. Set `WILDLLAMA_IMAGE_HANDOFF_MIB` in the service environment to set
the disk budget (default 1024 MiB, zero disables). Short prefixes, inexpensive
prefills, explicitly managed slot directories and unsupported runners skip the
checkpoint. A compatible runner verifies the file and reuses matching prompt
tokens. The next chat request can always recompute its history. Restarting the
whole service invalidates pending checkpoints.
