# Compatible physical KV paging

`WILDLLAMA_KV_CACHE_PAGING=1` opts into physical tail-page reclamation for the
existing CUDA VMM KV storage. It requires a positive
`WILDLLAMA_KV_CACHE_INITIAL_TOKENS`. An explicit zero keeps full initial commitment. On eligible single-CUDA text runners,
the automatic initial commitment is 1024 tokens.
The initial physical floor, logical context and tensor virtual addresses remain
unchanged. The tiering policy does not allocate an additional GPU workspace.

On a single CUDA device with managed memory accounting and model warmup enabled,
KV growth also leaves room for the transient allocation peak observed during
warmup and the configured fit margin. Each new mapping checks current driver
free memory, so other desktop applications still count against available space.
Pages already committed remain usable. A denied mapping can be retried after
memory becomes available.

## GPU-first KV with host overflow

On CUDA drivers with host NUMA VMM support and compatible allocation granularity,
one stable tensor address can span local GPU pages and pinned system RAM. The GPU
reads both directly with the existing attention kernels and KV precision. GPU
pages are preferred at each growth boundary. Admission accounts for the primary
cuBLAS workspace that a later prefill may need, and stops reserving that allowance
when the workspace is allocated. Existing live pages are retained.
Host-backed generation can be limited by PCIe bandwidth at long sequence lengths.

A model profile can set the runner environment variable `WILDLLAMA_KV_HOST_MIB`.
An empty value admits overflow according to current host headroom; a positive
value also caps physical host KV pages across all buffers in the runner, including
its draft. Zero disables overflow. Host admission leaves 512 MiB free and checks
Windows commit headroom or Linux MemAvailable and standard cgroup v2 limits.
MoE weight budgets remain separate. Pinned KV pages do not require a disk cache.

An explicit initial KV of zero requests full commitment at load. Large full-layout
CUDA KV buffers can also split physical backing. Small conventional buffers,
unsupported devices and layouts outside the native KV allocator retain their
existing allocator. The live target-context report exposes GPU and host KV bytes
separately. Context length, available memory, other working buffers and per-profile
budgets still bound generation.

## Compute workspace under pressure

On a single CUDA device with host NUMA VMM, the graph workspace and the
kernel scratch pool can use the same host budget as KV. A workspace that fits
uses a normal device allocation. Under pressure, one CUDA address spans the
remaining available device pages and pinned host pages. The GPU runs the same
operators on both. Reads from system memory consume PCIe bandwidth.
The pool also leaves room for the first cuBLAS workspace.

If a growing causal single-sequence decoder cannot reserve its prefill graph
within both budgets, it retries with fewer tokens per physical batch before
applying any tokens. The retry preserves the logical context and the recurrent
rollback tail. Vendor library handles and device-only workspaces still need
device memory.

## What can be reclaimed

At a synchronized idle boundary, `llama_memory_trim_unused(ctx)` protects the
initial floor and the padded dense read span through the highest live physical
cell, including retained-prefix aliases. It also protects quantized allocation
padding for every tensor. Whole physical mappings beyond those ranges can be
released while the current conversation/prefix stays valid. The API returns the
physical bytes released; disabled, unsupported and unchanged cases return zero.

The optional mapping policy splits larger new mappings into segments of at
most 2 MiB, or one hardware minimum page when that is larger. Reservations with
more than 65,536 minimum pages retain the original mapping strategy instead of
creating more optional descriptors. Map metadata is CPU-side; each device
allocation and recommit remains charged to the existing managed CUDA quota.
Compatible host mappings use a separate RAM budget shared by the runner.
Driver/library allocations and other processes have their separate scopes.

Later decoding and state restore recommit the necessary pages before writing,
with the same zero-fill and allocation-denial contracts. Pending shifts are not
trimmed. Optional failure leaves still-mapped pages charged and forces future
growth checks to revalidate the lowered watermark.

Eligible plain unified single-stream caches can combine this storage with
multiple sequences and immutable shared-prefix aliases. The existing alias,
token and host metadata allowances remain in place. Compatible hybrid memory
delegates reclamation to its attention cache only; recurrent state is untouched.
Unknown/derived memories, SWA, transposed V, shared-owner caches and unsupported
backends retain their previous storage behavior.

## Important distinction

This is physical tail paging, not a general paged-attention allocator. Dense
attention kernels can load logically empty interior cells before applying their
mask. Those pages remain mapped, even when no token owns them. Decommitting them
would require a different read/write mapping contract across attention, shifts,
defragmentation and state operations. No interior-page zero-alias shortcut is
enabled here.

The separate experimental [page-table attention](paged-attention.md) feature
introduces that different read/write contract for admitted ordinary caches.
Enabling the established tail-paging option does not automatically enable it.

## Small validation targets

* `test-kv-trim-ranges`: opt-in parsing, bounded mapping segments/metadata,
  initial floor, dense hole protection and overflow-safe padding policy.
* `test-cuda-kv-growth --paging`: 16 MiB managed quota, exact retained bytes,
  released mappings, protected padding, stable address and zero-filled recommit.
* `test-cuda-kv-growth --warmup-budget`: transient headroom, desktop margin,
  allocation denial and successful retry under a 16 MiB managed quota.
* `test-hybrid-prefix --cuda-paging`: synthetic Qwen3.5 hybrid with a 128 MiB
  managed quota, a live retained prefix after a longer prompt, byte-exact
  attention/recurrent state and identical continuation logits after reclamation.

These are compatibility/resource tests, not trained-model throughput results.
The [validation record](benchmarks/bounded-kv-device-20261102.json) records exact
4 MiB and 8 MiB reclamation cases, byte-identical state/continuation, ownership
guards and the separate managed test quotas.
