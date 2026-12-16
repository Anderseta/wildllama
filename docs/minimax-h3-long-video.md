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
- `motion` finishes each window in turn. The next window sees the committed
  video tail from its first step, at H3's visual conditioning time. Its
  transformer uses the matching time modulation on those positions. This
  reuses the existing temporal grid without additional attention tokens or
  RGB conversions. Audio retains its own noise schedule. Only newly generated
  ranges are written back. Earlier windows cannot adapt to later ones.
- For image input, the first window normally receives a keyframe.
  `keep_reference` uses the image as a shared reference in every window,
  relaxing the opening frame. Voice samples also use shared references.
  Wildgoose defaults new long-video settings to motion with shared reference.
  The storyboard intervals in this mode cover new action only. For example,
  at 20 seconds with a 141-frame window and a minimum 22-frame overlap,
  the three actual overlaps are 22, 39 and 22 frames.
  A private voice sample keeps the same speaker across windows without
  asking the model to repeat the initial pose. Put dialogue in the relevant
  window only. The shared image marker `<image1>` works in the main prompt
  and in individual windows.
- With `window_prompts_supported`, a job can include `window_prompts`, an
  ordered array of one nonempty string per window. Newlines inside a string
  stay in that window. The total UTF-8 text limit is 256 KiB. Use the
  `window_count` from the memory endpoint. Repeated instructions share one
  encoded prompt. The main prompt applies to every window.
  With different instructions, H3 also reuses the fixed vision markers,
  image grids and visual features within the current request. Each prompt
  still goes through the language model and sees the original reference.
  These features are released before diffusion. No disk cache is created.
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
The runner checks the checkpoint before encoding the storyboard. Motion
recovery encodes only prompts still in use, including any earlier prompt
that occurs again. A partial context checkpoint requires every prompt.
When diffusion is complete, both modes skip text conditioning and restore
the finished latent for decoding. The runner checks that the committed
unit still matches the prepared prompt set before resuming.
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
