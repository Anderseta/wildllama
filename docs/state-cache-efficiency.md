# Warm/cold prefix-cache handoff

Patch `069` improves the existing optional asynchronous serialized-prefix tier.
It does not add a new cache directory, change the file format or introduce a
paged-attention allocator.

## Completed prewrites release their tickets

The writer retains at most two requests and 32 MiB of charged in-flight storage.
Previously a successful request kept its ticket until its prefix was selected
or evicted. Two completed prewrites could therefore prevent every later prefix
from reaching the writer while their RAM copies stayed hot.

Collection now moves the original vectors back to their owning cache entry,
retains the completed immutable disk image and releases the request ticket.
The prefix remains hot: selecting it does not read its disk image. Existing
prompt-cache accounting includes the restored vectors and backing descriptors.
Under pressure, a valid owned backing file lets eviction release vector capacity
without writing the same snapshot again. A missing/truncated backing is replaced
from the valid RAM vectors; page checksums still reject corrupted cold restores.

Cold scoring applies only when the RAM snapshot is absent. A warm entry with a
backing is scored at the measured RAM restore cost, and a failed native restore
may retry or evict that immutable snapshot without another disk write.

The async tier remains explicitly enabled by `WILDLLAMA_PREFIX_DISK_ASYNC=1` and
requires the existing absolute `WILDLLAMA_PREFIX_DISK_CACHE_DIR` and positive disk
quota. Its two-request/32 MiB outstanding-work limits, disk byte/entry quota,
RAM-cache allowance and ownership/teardown rules are unchanged. No GPU buffer is
added. These allowances do not constitute a process-RSS limit.

## Transactional component destinations

Both cold reads and asynchronous handoff reject duplicate/null destination
vectors before publishing any component. An aliased destination previously could
receive two different components in sequence and report success after losing the
first component. Rejection preserves the caller's vectors and the pending job.

## Small CPU validation

The following existing targets cover the new behavior without a model or GPU:

* `test-state-pager`: byte-exact page reads, corruption/truncation, aliases,
  null outputs, disk quota and owned lifetime.
* `test-state-writeback`: original-vector ownership, retained hot backing,
  duplicate handoff rejection, two requests and 32 MiB admission, failures and
  worker teardown.
* `test-server-prefix-cache --state-dir ABSOLUTE_G_DRIVE_TEST_DIRECTORY`:
  four prefixes pass through the two-ticket writer; eight target/draft/spec and
  recurrent-checkpoint warm/cold round trips retain the same file and disk charge;
  hot scoring, missing backing, corrupt cold reads and both quotas are checked.

The tests establish fewer retained writer tickets and no duplicate writes in
those cycles. They do not establish trained-model tokens/s or SGLang parity.

## Incremental local chat checkpoints

Native runners with both streaming restore and checkpoint sizing support
enable incremental writes automatically. Set
`WILDLLAMA_CHAT_CHECKPOINT_INCREMENTAL=0` to opt out, or `1` to opt in on
older compatible runners. The first
save writes a regular keyframe. Later saves stream the target, recurrent
checkpoints, draft and speculative state to a bounded encoder. Each record
contains either original bytes or an exactly compared span of the keyframe.
A changing header or tensor length can move a reusable span within the file.
The encoder uses about 640 KiB of host buffers and index storage.

Each published delta references one immutable SHA-256-named keyframe for that
session and runtime. The encoded file is limited by free pool space, and the
decoded state has its own cap. Current readers stream from the verified pair.
Older readers expand into a temporary slot within the disk budget. A large
delta triggers rotation to a full keyframe on the next eligible save.
Disabling incremental writes still allows existing deltas to be restored.
Incremental saving trades CPU comparisons and keyframe reads for fewer bytes
written. The disk pool still defaults to 2 GiB. The streaming reader can use
up to two thirds of the pool for one logical snapshot, subject to any explicit
handoff limit. Target state and draft state take precedence over optional
edit checkpoints. The server checks native eligibility and reserves only the
estimated bytes before reclaiming any other session. Split GGUF snapshots
use the ordered shard digests instead of temporary load aliases.

## Restoring an edited turn

With a single live slot the server can keep rewind points even when the
shared prefix cache is off. For long text, the last boundary now covers the
assistant delimiter. A recently reused branch survives ordinary compaction
when space allows. Very short text prefixes can be replayed to avoid copying
a large recurrent state. A new point replaces an old one only after capture.
Optional on-disk rewind points share a soft target of one third of the pool.
Keyframes and drafts still have priority within the hard limits.

A compatible runner can acknowledge a frozen slot before writing it. This
releases the live slot for inference. One writer owns up to 256 MiB of
mutable bytes and up to 512 MiB total including shared rewind buffers. Low
headroom, larger snapshots and older runners use the synchronous path.
Set `WILDLLAMA_CHECKPOINT_ASYNC=0` on the server to force that path. A
successful save requires a closed file and verified contents. A failed
detached delta requests a full snapshot on the next eligible turn. Under
quota pressure the size probe can protect just the verified independent
keyframe before replacing a large delta. A failed probe preserves the pair.
When switching back to an eligible session, a busy writer gets up to two
seconds to publish before prompt replay. New chats and same-slot follow-ups
skip the wait.

Use `scripts/gpu-first/tests/test-qwen4-checkpoint.py` with the small
`--qwen4-mtp` fixtures to compare a restored and uninterrupted suffix,
including the sparse indexer and MTP state. The script works on CPU
by default. Add `--gpu` with the CUDA backend for a device check.

## Resident MoE loading

On Windows, compatible resident mode reads up to four GGUF ranges at once.
Whole blocks go to the locked model allocation. A tensor starting partway
through a disk sector is realigned in place in completion order. Short
tails share the existing staging area. Set `WILDLLAMA_MOE_RESIDENT_QUEUE=0`
to compare the serial reader. Cancellation drains outstanding reads before
the model releases its pages.

For single-device CUDA automatic placement on Windows, the resident fitter
rechecks free memory after the weights load. It can shrink the optional
expert bank to preserve the selected context, layers and draft. If the
external draft no longer fits after context creation, the runner can rebuild
the empty context once with a smaller bank. Explicit placement and fixed
context sizes keep their original semantics. This cannot guarantee admission
if another application continues allocating GPU memory. The cuBLAS handle
also tries smaller workspaces under pressure before retaining its default
pool. Driver and library allocations outside managed buffers can still use
VRAM.

## Resident MoE experiments

Compare the same warm prompts and sampling settings in isolated runners.
The following switches are opt-in. They leave the configured cache size intact.

- `WILDLLAMA_MOE_ROUTE_TIMING=1` samples CPU wait, missing experts and
  upload bytes per layer. Wait time includes outstanding work on that stream.
- `WILDLLAMA_MOE_ROUTE_LAYER=N` selects one layer for the existing Blackwell
  single-bank path. Unsupported layouts use the shared bank.
- `WILDLLAMA_MOE_PACK_UPLOADS=1` groups destination slots for resident expert
  transfers without changing the routing decisions.
- `WILDLLAMA_MOE_FLOW_DEPTH=1` compares proposal depths using elapsed time
  per committed token and transfer volume. It backs off after losing probes.
  Changing the proposal count can change a sampled sequence even at fixed seed.
- `WILDLLAMA_MOE_PINNED_ROUTE=1` uses a small pinned host destination
  for eligible Blackwell route IDs. Larger selections use the normal path.
- `WILDLLAMA_MOE_ROUTE_LAYERS=3,1` sets the order of device candidates in
  the server environment or `runner_env`. The existing mapping budget applies.
  A single-bank configuration maps at most one layer.
- `WILDLLAMA_MOE_ROUTE_AUTO=1` samples up to 64 eligible decode calls per
  layer and compares FIFO misses against the shared bank. The selection
  requires single-bank Blackwell routing with 256 experts, eight selected,
  and no explicit layer list or competing cache experiment.
- `WILDLLAMA_MOE_STATS=1` reports aggregate expert traffic. On supported
  CUDA backends, `device_moe` is the GPU-managed subset of `resident_moe`.
  Do not sum those two lines. The request-end query synchronizes the backend.
  The adaptive proposal heuristic still uses only host-observed transfers.

## Qwen4 visual detail

Set `WILDLLAMA_QWEN4_VISION_DETAIL=1` for small images that need grounding.
A `qwen4exp` model with a projector then requests a minimum of 1024 image
tokens from the native processor. This can increase prefill time and input
budget usage. Ordinary chat uses the projector defaults. The estimator
follows the model's resize rules when exact native tokenization is unavailable.

## On-demand vision under pressure

Model sizing reads tensor metadata without faulting in the full text model.
Projector sizing includes aligned weight and graph storage even with startup
warmup disabled. It does not charge live CUDA buffers for the estimate.

For a single image, the on-demand Qwen3-VL encoder sizes the graph from the
first input before placing weights. The CUDA pool reuses the conversion space.
A larger image can grow the graph normally. On supported single-device CUDA
systems, temporary projector weights may use the remaining host spill budget.
The GPU still computes the projection. Explicit placement, GPU-exclusive
mode, permanent weights and audio retain their original placement policies.

A mixed projection can stage one FP16 or BF16 matrix at a time in up to
48 MiB of the existing GPU budget. The area belongs to one stream and is
freed with the encoder. If space is tight, placement can fall back to the
original addresses. Leave the preferred cuBLAS workspace available where
possible. Reducing it can change numerical results on small images.

Build the native tests with CUDA and run `test-cuda-blas-workspace --recover`
with a visible CUDA backend to check pool exhaustion and recovery on the same
graph. Run `test-mtmd-pressure <cuda-backend> <text.gguf> <mmproj.gguf> [side]`
with the Qwen4 35B BF16 projector to compare the full embedding under
different quotas. For its 860.98 MiB projector and a 2 MiB VMM page, set
`WILDLLAMA_TEST_QWEN4_PROJECTOR_BUDGETS=1` with a side of 1024 on the
RTX 5060 Ti to exercise both sides of the strict GPU-only allocation limit.
