# Batched uploads for the normal MoE expert cache

The normal GPU expert cache now submits the selected gate/up/down weight ranges
through the existing RAM-cache batch-copy API. Previously each contiguous expert
run made a separate synchronous managed copy, even after a combined prefetch.

The normal-cache path keeps the same source offsets, destination slots, original
quantized weight bytes, cache replacement policy, router decisions, and configured
RAM/VRAM limits. It adds no device bank, pinned upload ring, or speculative reads.
All selected managed pages remain pinned until the admitted upload batch has
finished or handed off to the compute stream through its existing event protocol.

For ordinary nonpooled host weights, the existing pinned staging implementation
can finish a batch with one backend fence instead of a fence for each expert run.
Only devices advertising asynchronous transfers and host staging buffers use
this optimization. Eligibility is cached once when the device cache is created;
backends without those capabilities use the original prefetch/per-run path
directly, without constructing a batch descriptor list.
The pooled upload queue retains its existing overlap behavior where supported;
this change does not introduce that queue into conventional nonpooled models.
When a pooled copy spans adjacent resident slots, staging copies that span in
one operation. Scattered slots remain separate, and the amount of pinned
staging memory and the RAM pool quota are unchanged.

For fully resident host weights with CUDA events, large transfer batches can
use two 4 MiB staging slots. Smaller batches still use 2 MiB per slot. Allocation
failure falls back to the standard buffer. The added 4 MiB is pinned host
staging, outside the expert-weight cache and the VRAM budget. Set
`WILDLLAMA_MOE_WIDE_UPLOAD_SLOTS=0` to use the standard size for comparison.

If the selected page union exceeds the existing RAM budget or contains an
unmanaged source, batch admission performs no uploads. The normal cache then
uses its established prefetch and per-run managed/direct-copy fallback. Failed
reads or transfers propagate through the existing slot-map rollback guard, so
new cache mappings are not published against incomplete weight uploads.

## Managed prefill

The managed prompt path for fully resident weights on one CUDA device copies
only the selected ranks from eligible strided router views. It preserves their
order and leaves other layouts on the existing tensor-read path. The selected
weights use the owning compute stream's ordering and the existing staging
events. The graph's final fence covers outstanding transfers on both
successful and aborted evaluations.

When two adjacent splits use the same CUDA stream and the down projection
already has a host snapshot of its router IDs, the host can prepare its
weights while the preceding split computes. The CUDA stream still orders
the destination writes after the earlier kernels. The scheduler keeps the
consumer's final fence and declines custom operations or a split that
produces the router IDs. Set `WILDLLAMA_MOE_PREFILL_OVERLAP_DOWN=0` for the
synchronous staging control.

Set `WILDLLAMA_MOE_COMPACT_PREFILL_IDS=0` to compare the router reads or
`WILDLLAMA_MOE_MANAGED_STREAM_UPLOAD=0` to compare transfer ordering.

## Router lookup

When the slot lookup is the first operation in a prepared scheduler split, the
scheduler can validate its router dependency once and pass the lookup directly
to each expert upload. The lookup belongs to the split and is rebuilt with it.
Other layouts keep the original discovery and dependency check. This also
applies to eligible tile lookups in GPU-exclusive mode.

On the single-CUDA normal-cache path, the synchronous wait inside a validated
route callback already covers earlier work on the CUDA stream. The scheduler
can use that wait for slot-map and staging safety. Requests with an evaluation
callback, parallel copy slots, or other backend layouts retain their usual
ordering. Set `WILDLLAMA_MOE_INDEXED_ROUTE_FENCE=0` to compare the waits with
route indexing still enabled.

Set `WILDLLAMA_MOE_INDEX_SPLIT_LOOKUP=0` before starting the runner for an A/B
control. With `WILDLLAMA_MOE_WAIT_TRACE=1`, the MoE wait summary records
`indexed_lookups` and the remaining `lookup_scan` calls. It also reports
`h2d_wait_us` to help distinguish blocked staging time from the number of slot
checks. These counters do not replace prompt and generation throughput tests.

## Small regression tests

`test-moe-normal-upload DIRECTORY [--gpu]` compares the production normal-upload
helper to the original per-run transfer order using synthetic raw weights. It
checks exact expert bytes and untouched bank slots, cold read counts, warm reuse,
managed RAM limits, backend fences, over-quota and mixed-source admission denial,
validation failure in a later plane, and truncated-read failure. Its timing is an
operator measurement, not a model token-throughput claim. A capability-disabled
case requires exactly the legacy bytes, fences, read calls and managed residency.
The CPU helper is exercised for correctness only; production uses the original
path for CPU-like or otherwise unsupported transfer capabilities.

`test-moe-normal-upload DIRECTORY --gpu --model tiny.gguf` additionally decodes a
small untrained MoE fixture through the public context API. It requires actual
normal GPU-cache misses and compares every logit with the resident-weight normal
cache. Models larger than 32 MiB are rejected by this test. The model sessions run
sequentially under a 128 MiB managed GPU test quota; the test harness must use the
same process-wide quota. Production model settings are untouched.
