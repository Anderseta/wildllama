# MiniMax H3 long video

Normal generation keeps its existing settings and native sampler. When the media
runtime reports `minimax_video_windows`, the MiniMax video config endpoint
advertises `long_video_supported`. To opt in, add the following to that profile.
Keep `frames` set to the normal clip length.

```json
{
  "long_video": {
    "enabled": true,
    "seconds": 60,
    "window_frames": 141,
    "overlap_frames": 22,
    "method": "motion",
    "keep_reference": true,
    "resume": true
  }
}
```

At 24 FPS, 60 seconds produce 1,440 frames. H3 works on a grid of 5 + 17n
frames. The runner pads the timeline to 1,450, distributes the 12 windows
across it, then trims video and audio to the requested duration. Windows
can span 39 to 362 frames. Minimum overlap starts at 5 frames and must be
smaller than the window. Both settings use the H3 grid. Choose an integer
duration longer than a window, up to 300 seconds, subject to memory limits.

- `context` evaluates all windows from the same host state at each Euler step.
  It normalizes the overlapping updates at each time coordinate, including
  where three or more windows meet. Audio has its own time grid.
- `motion` finishes each window in turn. From its first step the next window
  sees the committed video at H3's visual conditioning time and clean stereo
  audio at the audio reference time. Each channel uses the actual overlap
  on its 40 Hz latent grid. New audio follows its usual noise schedule.
  Both modalities keep their original positions without extra attention
  tokens or decoding. Only newly generated ranges are written back.
- For image input, the first window normally receives a keyframe.
  `keep_reference` uses the image as a shared reference in every window,
  relaxing the opening frame. Voice samples also use shared references.
  Wildgoose defaults new long-video settings to motion with shared reference.
  With one still in motion mode, each window keeps its multimodal prompt
  embedding for identity. Only the opening window also receives the still as
  direct visual latents. Subsequent windows use the committed tail instead,
  retaining any voice reference, original audio indices and timestamps.
  This reduces competition with the starting pose but cannot guarantee that
  the model never introduces a cut.
  The storyboard intervals in this mode cover new action only. For example,
  at 20 seconds with a 141-frame window and a minimum 22-frame overlap,
  the three actual overlaps are 22, 39 and 22 frames.
  A private voice sample keeps the same speaker across windows without
  asking the model to repeat the initial pose. Put dialogue in the relevant
  window only. The shared image marker `<image1>` works in the main prompt
  and in individual windows.
- `POST /api/videos/jobs` accepts optional `restore_text_models`. If omitted,
  the image service's setting applies. Wildgoose sends false by default so
  text loads on demand. An explicit opt-in applies only to this video and
  survives pause and resume. Cancelling during the reload keeps saved output.
- With `window_prompts_supported`, a job can include `window_prompts`, an
  ordered array of one nonempty string per window. Newlines inside a string
  stay in that window. The total UTF-8 text limit is 256 KiB. Use the
  `window_count` from the memory endpoint. Repeated instructions share one
  encoded prompt. The main prompt applies to every window.
  With different instructions, H3 also reuses the fixed vision markers,
  image grids and visual features within the current request. Each prompt
  still goes through the language model and sees the original reference.
  The temporary vision features are released before diffusion. When the
  shared prompt cache is enabled and the runtime advertises
  `minimax_window_cache`, it can reuse the final conditioning of matching
  chapters across jobs. The key includes the final prompt, negative prompt,
  model components, runtime and actual reference tensors. A still in a
  shared presentation has a separate key from a first frame. Changing one
  chapter does not invalidate the others. Voice jobs and non-image
  presentations bypass this cache. Motion history, seeds and sampled
  latents are never stored in it. Setting the cache budget to zero disables
  persistence.
- Wildgoose enables scripting by default for long videos. Turn it off to
  omit the array and use the main prompt alone. The draft keeps its text
  locally, including fields hidden when shortening the clip.
- Legacy jobs using `story` still distribute up to 32 lines across the clip.
  Do not combine the two formats.

The model runs once per window per step in a single process. The host holds
the packed audio/video timeline. Window length controls diffusion attention
memory. Longer clips still need more host RAM for output, and audio decode
memory grows with duration. The overlap does not give the model global
attention. Identity, motion and sound may drift.

The sequential solver leaves the committed overlap out of the Euler
updates. It refreshes visual history only when its noise level changes.
All queries, keys and values still participate in attention. Compatible
CUDA W4A8 blocks can write both video spans straight from the feed-forward
stripes with their respective modulation rows. Other layouts use the
existing graph. Packed H3 input and output reuse the noise and result
buffers. The application reports distinct prompt preparation counts
and estimates decode time after the initial decoder upload.

On the CUDA W4A8 batched path, the final video spans can write their
normalized and modulated rows directly after the prefix for both attention
and feed-forward inputs. History and new motion use their own scale and
shift. The optimization requires a shared normalization weight and epsilon.
Mismatched or disjoint spans keep the original graph.

For aligned W4A8 projections on SM120, the runner decodes packed weights
with byte permutations from a register codebook. Token rows can still end
in a partial tile. Other devices and unaligned shapes retain the previous
path. The CUDA video decoder reads the 64-channel query, key and value
heads as views and rotates the 48-channel prefix during normalization.
Large aligned feed-forward projections can also use wide tiles for
remainders that occupy at least four token tiles.

For large dense H3 decoder projections, CUDA combines the projection bias
with SwiGLU or the scaled residual update. With standard Flash Attention
the 64-channel decoder writes queries in FP32 and keys and values directly
in the FP16 layout already consumed by the attention kernel. It retains
FP32 accumulation, the 48-channel rotation, the original spatial tiles
and the temporal blend. Small or unsupported shapes keep the prior path.

Long H3 WebM exports can encode up to four independent VP8 packets at a
time. The muxer writes them in frame order with the original audio timing.
Auxiliary encoders share a reservation capped at 128 MiB of host memory.
Under pressure the writer tries fewer workers and can encode serially.
The encoder settings and frame quality are the same in each case.
During a single WebM export the CLI may also encode already finished frames
while the VAE works on later blocks. It releases the RGB allocation only
after reserving and committing its smaller VP8 packet. It retains the first
frame to identify the list. If the packet budget runs out, remaining frames
follow the normal writer. This is private to the CLI's single WebM consumer.
Other consumers retain full access to the decoded images.

## Continuing an imported clip

Import verifies the timestamps, pixel format, dimensions and independent
VP8 frames before copying a compatible 24 FPS WebM video stream. The
Opus track covers exactly 2,000 samples per channel per frame at 48 kHz.
Other clips use the standard crop, scale, cadence and encoding pass.
The importer compares the predicted length with the actual number of
frames. If they disagree or duration is missing, it remuxes the same
picture packets with audio aligned from the original track. This prevents
short Opus tails and trailing silence on very short recordings.

The first motion window takes a tail of 5, 22, 39 or 56 frames and the
corresponding stereo audio. Sampling sees the entire overlap. The host
uses the original prepared video for the old portion of the result.
The native encoder reads one group of 17 frames at a time, repeating the
final frame only for padding. With `minimax_history_trim`, an imported
prefix of 5 + 17n frames lets the decoder skip n complete temporal groups.
Only the next five pictures can depend on the discarded tail blend. They
still fall inside the prefix and are removed at assembly. This optimization
keeps the entire audio track with its original packet boundaries for the
30 ms transition. Older runtimes decode the prefix and the host removes it
in full. Duration and script intervals always refer to new content.

The CUDA encoder normalizes each frame and channel group independently.
It can run all frames of the temporal tile together, avoiding repeated
slices and concatenations. For contiguous FP32 blocks it also combines the
affine transform, SiLU and causal padding. The statistics take at most
4,352 bytes of workspace. Set `WILDIMAGE_H3_FRAME_FUSION=0` to use the
batched GGML path or `WILDIMAGE_H3_FRAME_GROUPS=0` to use the original
per-frame path. The decoder and the temporal overlap are unchanged.

On SM120, two large 3D residual stages can write the rounded F16 inputs
of the direct convolution straight into aligned rows. The kernel reads
adjacent positions together and overlaps the next weight loads with
the current products. It keeps the direct path's 16-product order,
FP32 accumulators and separate float bias addition. It only handles
full row tiles with 17 frames, matching channel counts and no runtime
weight patching. Set `WILDIMAGE_H3_FRAME_CONV=0` to compare against the
regular GGML direct convolution. All other layouts keep that path.

With prompt caching enabled, the service can keep the last imported
clip's exact visual latents in an anonymous RAM mapping for up to 15
minutes after use. The maximum is 8 MiB, further limited by the configured
cache size and available host budget. Changing the RGB tail, model
components, relevant settings or runner invalidates reuse. Removing the
reference releases the mapping once the current job is done. The audio
encoder always reads the current waveform. Voice reference and CPU
fallback jobs bypass this cache. No visual latents are written to the
prompt cache directory.

## CUDA and media diagnostics

On SM120 builds with suitable PTX, the H3 video Flash Attention kernel
uses tensor maps for its key and value tiles. Wide W4A8 projections can
transfer activation tiles and pre-arranged weight panels together.
Unavailable drivers, unsupported shapes and other devices use the original
loads. The MMA order and accumulator precision are unchanged. To compare
the two paths on a test job, set `WILDIMAGE_H3_FLASH_TMA=0` or
`WILDIMAGE_H3_W4_TMA=0` in its runner environment.

A smaller intermediate does not guarantee an equal reduction in peak
VRAM. The planner can retain additional model weights when space becomes
available. Measure the GPU high-water mark separately from the weights
released at the transition to VAE decoding.

Windows H3 loading can stage mapped weights in up to eight 2 MiB
pinned strips. The spatial decoder pipelines the previous CPU blend
with the next GPU tile, using one reusable readback. For diagnostics
`WILDIMAGE_H3_PINNED_UPLOAD=0`, `WILDIMAGE_H3_TILE_PIPELINE=0`
and `WILDIMAGE_H3_COMPACT_WEBM=0` disable the respective optimizations.
Use the same seed and conditioning cache state for timing comparisons.
Compare decoded video and audio separately. Container metadata can vary.

Optional recovery alternates two shared-memory slots after each complete step
or motion window. One state must fit in 128 MiB. Interrupted jobs can persist
one committed state on orderly server shutdown. A resumable voice job saves
its validated sample next to this state and verifies it before resuming.
Completion or discard removes both. Retry the same job to keep its seed,
prompt and profile.
Motion recovery writes only the newly completed ranges for each slot,
except for the first save after restoring a previous job. The RAM figure
in the editor covers decoded RGB frames, temporal buffers and recovery
slots. Leave additional space for the model, audio and decoder workspace.
The runner checks the committed shape and sampling schedule before encoding
references or the storyboard. Motion recovery encodes only prompts still
in use, including any earlier prompt that occurs again. With
`minimax_history_resume`, a committed first motion window includes
the imported history, so the service can skip extracting raw video and
audio on resume. A partial context checkpoint requires every prompt.
When diffusion is complete, both modes skip reference encoding and text
conditioning and restore the finished latent for decoding. The runner
checks that the committed unit still matches the prepared prompt set
before resuming.
The gallery keeps the timeline and optional storyboard with the output.

## Optional live projection

A running long H3 job with `can_project` supports a viewer through
`GET /api/videos/jobs?queue=true&projection=<job-id>`. The first request asks
for a sample. Include `&projection_start=1` only on opening or resuming a
viewer to discard a stale publication. Each new runner attempt also resets
the mailbox before startup. Subsequent polls can return `projection_id` and `projection`
with RGB8 frames in base64, the native window and step, and the displayed
frame interval at 24 fps. Missing samples are normal. The queue remains
usable on older runtimes and when a shared mapping cannot be allocated.

The worker copies selected host predictions into a single 2 MiB anonymous
mapping only on demand. The HTTP reader uses the runner's MiniMax 24-channel
RGB coefficients. A slow or absent reader can leave at most one outstanding
sample. The preview uses no VAE, audio, additional GPU readback, disk cache
or recovery slot. It works with recovery enabled or disabled. Motion skips
the pinned prefix. Context shows individual predictions before blending.
The reader trims sampled padding at the requested end of the final window.
