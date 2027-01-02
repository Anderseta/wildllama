# Qwen4 performance roadmap inspired by Basalt

This plan targets the Qwen4 35B A3B GGUF on a single 16 GiB RTX 5060 Ti with a bounded host expert cache and SSD backing. It keeps the same checkpoint, expert routing, context and sampling. Changes should also cover other models when the underlying operation and backend are compatible.

Basalt is a useful reference for scheduling and kernel design. Its published RTX 5090 runs use a model pack with different weight and activation formats, including NVFP4 experts, and report results separately for conversation, structured output and prose. Those numbers describe that setup. Use the same Q4_K_M file on both sides of a WildLlama comparison. [Basalt model formats and benchmarks](https://github.com/jesdga95/basalt/blob/d8b1b704/docs/models/qwen4-35b-a3b.md#L16-L34) · [Results by workload](https://github.com/jesdga95/basalt/blob/d8b1b704/docs/models/qwen4-35b-a3b.md#L131-L153)

## Host optimizations for GGUF and Qwen4

These paths are automatic on compatible inputs. Sampling parameters, expert
selection, weight precision, context length and memory budgets stay under the
existing profile. The implementation adapts ideas from [Basalt at
8e8b8f31](https://github.com/jesdga95/basalt/tree/8e8b8f3146538d1c244111a3d6b32f2339480de9)
to the native GGUF runner.

| Area | WildLlama behavior | Basalt reference |
| --- | --- | --- |
| Expert routing | Plan evictions together and group top-8 routes while preserving the priority and tie order. Borrow a projection's slot map once per transfer after priming. | [Placement](https://github.com/jesdga95/basalt/blob/8e8b8f3146538d1c244111a3d6b32f2339480de9/src/core/expert_tier_fetch.cpp), [routing](https://github.com/jesdga95/basalt/blob/8e8b8f3146538d1c244111a3d6b32f2339480de9/src/models/qwen4exp/prefill/routing.cpp) |
| Host weights | With locked weights, validate the maximum unsigned ID per supported route and recheck bounds for every alias. With partial residency, expand narrow Engram windows in the existing queue. File mappings coalesce identical page requests. | [Engram reads](https://github.com/jesdga95/basalt/blob/8e8b8f3146538d1c244111a3d6b32f2339480de9/src/ngram/ple_reader.cpp) |
| Qwen4 history | Advance the n-gram predecessor cursor once per batch and compute exact row IDs. Rebuild fixed-rank indexer groups from the earliest modified position. Edits that move the sequence start rebuild the full index. | [PLE](https://github.com/jesdga95/basalt/blob/8e8b8f3146538d1c244111a3d6b32f2339480de9/src/models/qwen4exp/prefill/ple.cpp), [state](https://github.com/jesdga95/basalt/blob/8e8b8f3146538d1c244111a3d6b32f2339480de9/src/models/qwen4exp/serve/engine.hpp) |
| Prompt masks | Fill each causal row from an advancing visibility boundary when the single-sequence layout is proven ordered. Holes, incompatible image positions, sliding windows and ALiBi keep the existing mask logic. | [Prompt blocks](https://github.com/jesdga95/basalt/blob/8e8b8f3146538d1c244111a3d6b32f2339480de9/src/models/qwen4exp/prefill/qsa.cpp) |
| Host sampling | Preview the exact effects of sparse penalties and logit bias, keep a witness just beyond top-k and apply the sampler once to the original winners. Unsupported filters, ties, grammar, requested probabilities and backend sampling keep their existing handling. | [Compact sampling](https://github.com/jesdga95/basalt/blob/8e8b8f3146538d1c244111a3d6b32f2339480de9/src/kernels/cuda/sampler_compact.cuh) |
| Chats and tools | Reuse encoded text only within one over-budget request. Each proposed cut still runs template rendering and token counting. Tool argument decoders share complete JSON validation. | [Prompt prefix](https://github.com/jesdga95/basalt/blob/8e8b8f3146538d1c244111a3d6b32f2339480de9/serve/prompt_prefix_cache.py), [output parser](https://github.com/jesdga95/basalt/blob/8e8b8f3146538d1c244111a3d6b32f2339480de9/serve/output_parser.py) |

### Checking the host paths

Use the same CPU toolchain and GGML backend on both builds. The reference
revision is `505465c3` with native patches through 234. The script creates
small fixtures in an existing scratch directory, compares exact token IDs,
scores when requested, cache lengths and stop reasons, then removes its files.
It uses NumPy and the pinned native tree's `gguf-py`.

```sh
python -B scripts/gpu-first/tests/test-qwen4-host.py \
  --native-source <patched-source> --output <scratch> \
  --baseline <previous-cpu-llama-server> --candidate <new-cpu-llama-server>
```

The test covers a dense control, Qwen4 with PLE, MTP and a larger vocabulary.
Windows adds locked weights, partial sectors and full pages. For checkpoint
restores use [the state-cache checks](state-cache-efficiency.md).

The standalone C++ checks in `scripts/gpu-first/tests` use C++17 with assertions
enabled. Build `test-moe-batched-routing`, `test-qwen4-pool-prefix`,
`test-qwen4-ple-rows`, `test-ordered-prompt-mask` and `test-embedding-row-prefetch`
with the patched source and GGML headers. Link `test-sparse-top-k` with matching
llama, llama-common and GGML libraries. For the cache tests run
`test-moe-copy-plan <scratch>` and `test-moe-ram --cache <scratch>` in the
patched native tree.

The component benchmarks measure CPU work and logical file reads. To measure
GPU throughput separately, hold the GGUF, profile, prompt, cache state and
draft settings constant and compare warm generation and prompt ingestion
independently. The host paths require no new GPU buffers.

## Available for isolated testing

- `WILDLLAMA_MOE_PACKED_ROUTE=1` removes the redundant CUDA lookup of slots for up to 32 routed entries in the normal expert cache. The existing bank uploads still finish before dependent compute. The CUDA fixture matched all 6,192 Qwen4 logits and all 6,216 Qwen3 MoE logits exactly, with the same expert-memory accounting.
- The `warm-profile` command in `scripts/gpu-first/replay-expert-cache.py` turns a local trace into a bounded list of full expert bundles. Set `WILDLLAMA_MOE_FILE_EXPERTS=warm` and `WILDLLAMA_MOE_WARM_PROFILE` to the absolute path of that profile on a local drive. The Windows runtime warms mapped pages only after the existing cache admission succeeds. Invalid profiles and memory pressure leave the remaining experts on demand. Use a trace from the same model and quantization. On the synthetic Qwen4, the runtime warmed three complete expert bundles covering 0.13 MiB of pages. Valid, invalid and demand-only profiles returned the same tokens and top-eight log probabilities.
- `WILDLLAMA_DFLASH2_DEVICE_FEATURES=1` injects Qwen4 target features directly on the same CUDA device on eligible text microbatches. It reuses the existing graph buffers and preserves the FP32 values and positions. Split placements, multimodal inputs and unsupported target batches use the established host input path. The RTX fixture matched emitted tokens and acceptance across both paths, including mixed acceptance and a split prompt.
- `WILDLLAMA_MOE_PREFILL_CACHE=bounded` admits 33–64-token prefill batches to the existing expert bank when its probation segment can hold a full layer. Admitted projections consume the existing GPU weights directly. Prompt traffic may replace probationary entries and leaves the protected decode entries in place. Other batch shapes and unsupported banks retain their original behavior.
- `WILDLLAMA_MOE_ASYNC_PREPARE=1` removes redundant host fences between managed graph views on a single CUDA stream. It relies on the normal route callback's existing fence before the callback changes bank slots. Host preparation, custom evaluation and device transitions keep their prior synchronization. In a small Qwen4 test on the RTX, native generation fences fell from 3,364 to 2,764 with identical tokens, top-eight probabilities and cache accounting.

These experiments are opt-in until representative Qwen4 runs establish a reproducible speedup.

On the full Qwen4 Q4_K_M with MTP and a 5.5 GiB GPU expert bank, enabling bounded prefill and asynchronous preparation together exercised 1,152 direct layer batches. The run avoided 123 GiB of device-to-device expert copies and issued more expert uploads. All measured outputs matched. The warmed prompt with 768 tokens decoded at 45.94 tok/s with both changes enabled and 48.65 tok/s with the standard path. The 32-token prompt decoded at 43.68 and 44.45 tok/s, respectively. These figures exclude startup and prompt processing. Both options remain experimental.

## Decode experiments

- `WILDLLAMA_CUDA_Q6K_HEAD_REUSE=1` shares the unpacking of Q6_K weights across short output projections on SM120. It uses the current weights, output buffers, and per-position accumulation order. The dispatch covers vocabulary-sized projections with input width 2,048 and two to five positions, including an MTP anchor and up to four proposals. Set `WILDLLAMA_CUDA_Q6K_HEAD_REUSE_TRACE=1` to confirm dispatch for each position count.
- `WILDLLAMA_MOE_OVERLAP_DOWN=1` can start gate/up projections for a short mixed-cache window and transfer missing down-projection weights on a separate CUDA stream. An event orders the first consumer of the down bank. It reuses the original pinned staging storage and applies only when all graph and placement requirements are met. `deferred down-bank batches` accounts for scheduler dispatch and `independent CUDA upload batches` confirms the side stream was used.
- `WILDLLAMA_ENGRAM_EARLY_READ=1` submits exact direct reads before the preceding layer runs on eligible Qwen4 text windows. It uses a spare slot in the existing host I/O ring, up to 128 KiB per window. Page admission and validation remain at the demand site. `engram_prefetch` reports reads submitted, reused and ready when needed.

For MTP depth comparisons, hold GPU layer placement fixed. If reserving space for a deeper window moves a layer to the CPU, that run measures a different placement. Compare within the largest common expert bank that keeps all layers on the GPU and record the original-profile fit separately.

## Route reuse and wait measurements

The managed weight path now reuses the latest exact ID snapshot between projections that use the same tensor within one graph evaluation. Snapshots are bounded and discarded before another graph can use them. Turn reuse off with `WILDLLAMA_MOE_REUSE_MANAGED_ROUTES=0` for an A/B comparison. In the synthetic Qwen4 run this cut reads of managed route IDs from 414 to 138, with identical tokens, top-eight log probabilities and private-cache I/O volumes.

Set `WILDLLAMA_MOE_WAIT_TRACE=1` on an isolated runner to collect `moe_wait` lines when it shuts down. It times existing host waits without adding GPU barriers. It separates single-row, short multi-row and larger graphs, counts fully resident, mixed and fully missing cache lookups, and differentiates private-cache reads from bytes delivered by Windows file views. The routing intervals can include earlier queued GPU work, and the host intervals can overlap. Run throughput comparisons with tracing disabled.

In the small GPU-cache run, 97 of 112 single-row lookups were fully resident. There were 14 mixed lookups and one fully missing lookup. The next prototype should avoid host waits on the fully resident route, then overlap independent gate/up compute with down-projection uploads for mixed lookups. The measurements use synthetic experts and their distribution is specific to this test.

## Implementation order

| Order | Work | What to verify |
| --- | --- | --- |
| 1 | Instrument the expert path by wait cause. Count GPU hits, host hits and SSD misses separately. Attribute CPU waits to route IDs, uploads, Engram and verifier output. Aggregate diagnostic route counts on the GPU and report them once per prefill chunk. | Prefill snapshots can stall WDDM even on a side stream. Preserve any route reads required to resolve a real miss. Measure TTFT and p95 gaps before changing scheduling. |
| 2 | Separate GPU-resident expert work from expert fills. Use a device-side map to resolve fully resident routes and keep a bounded fallback for misses. For mixed CUDA routes, test existing gate/up and GLU work while the down-projection weights arrive in a separate bank. Preserve quantized projection shapes and reduction order. | Compare usable overlap with prior execution on all-hit, mixed and cold routes. Validate slot pinning while a graph uses the bank, duplicate routes, cancellation and exact output. Keep a fallback where shape or placement disallows the split. |
| 3 | Improve expert admission after collecting traces. Rank by avoided physical read and transfer time, maintain probation for prefill traffic and age the decode hot set. Use bounded promotion and eviction hysteresis across layers. | Trace replay must reproduce live slot accounting. Learn from one corpus, validate on another, and test cold startup and model switches. Respect per-profile memory budgets including staging and OS page rounding. |
| 4 | Optimize multi-token verification and accepted-state commit. Profile Qwen4 GDN, router, Q4_K/Q6_K projections, selector and output phases independently. Fuse profitable small-row shapes, then consider a second event-ordered stream for accepted recurrent state and compact rollback where exact restoration is proven. | Check first-token and later rejection, full acceptance and mixed sequence states. Preserve route tie-breaking and target logits. Measure decode with speculation disabled and enabled. Enable programmatic dependent launches only on supported CUDA kernels with a measured benefit. |
| 5 | Schedule proposal sources. Try existing suffix lookup before the neural draft on repeated code or structured continuations, with a bounded confidence and cost gate. Reuse the target verifier and the sampler's existing acceptance semantics. | Compare accepted tokens per target round and avoided drafter launches. Include changing prompts and prose to detect a low-acceptance regression. Keep stochastic proposal handling separate from the greedy fixture. |
| 6 | Pipeline exact Engram input preparation and sparse attention. Overlap bounded CPU prefetch for the next chunk with GPU execution of the current one. For nearby queries, consider sharing reads of selected K/V blocks while honoring each original mask and accumulation order. | Measure TTFT and physical SSD bytes separately for Engram and experts at occupied 16K and 64K. Fall back to the full per-query path when the bounded union does not fit. Include odd chunk sizes and context boundaries. |
| 7 | Improve CUDA Graph retention and multi-session admission. Reuse profitable small graph shapes within the current memory budget. Share read-only KV page bookkeeping where possible, prioritize decode between prefill chunks and admit multiple sessions only after accounting for their workspace. | Compare graphs on and off and measure tail latency during overlapping prefill and decode. Verify checkpoint isolation and per-session replay. Prioritize single-session improvements for local use. |

Basalt references for this sequence include [WDDM route readbacks](https://github.com/jesdga95/basalt/blob/d8b1b704/src/models/qwen4exp/prefill/stream.cpp#L37-L64), [expert residency ranking](https://github.com/jesdga95/basalt/blob/d8b1b704/src/models/qwen4exp/serve/tier_rank.hpp#L62-L114), [verification and commit measurements](https://github.com/jesdga95/basalt/blob/d8b1b704/docs/changelog/0.7.1.md#L10), [proposal arbitration](https://github.com/jesdga95/basalt/blob/d8b1b704/src/program/serve/session_engine.cpp#L1503-L1553), [Engram prefill](https://github.com/jesdga95/basalt/blob/d8b1b704/src/models/qwen4exp/prefill/ple.cpp#L21-L79), [sparse attention block sharing](https://github.com/jesdga95/basalt/blob/d8b1b704/src/models/qwen4exp/kernels/qsa_prompt_union.cu#L3-L10) and [continuous scheduling](https://github.com/jesdga95/basalt/blob/d8b1b704/docs/architecture/continuous.md#L50-L81).

## Promotion criteria

- Start with small deterministic fixtures. Require exact route IDs, packed feature bytes and greedy output for transport changes. For kernel changes compare logits and ties before enabling the path. Exercise CPU and unsupported CUDA placements, small and split microbatches, cancellation and repeated sessions.
- Run isolated A/B and B/A tests on the same model digest, context limits, prompt, sampler, seed and hardware. Use cold and warm runs and occupied histories around 2K, 16K and 64K. Include conversation, prose, repetitive code and structured output.
- Record emitted tokens/s, TTFT, p50/p95 inter-token latency and acceptance by speculative window. Record RAM commit and working set, peak VRAM, SSD bytes, PCIe transfer and time spent on drafting, verifying and committing.
- Enable a path by default once a representative run shows a repeatable improvement and preserves the memory limits. Evaluate NVFP4 conversion, more aggressive KV quantization, reduced attention coverage and alternate draft checkpoints separately because they can change model behavior.

## Resident Qwen4 MTP decode

For a managed Qwen4 MoE target with all host weights resident, an external single-layer MTP draft can borrow two immutable tensors. The loader checks shape, representation, location and every byte independently. It uses the target's RAM cache for token rows and the same device allocation for an identical output head. A mismatch keeps the draft allocation. The target must outlive its draft.

A separate draft defaults to at most 128 tokens per physical microbatch when the common parameters select Qwen4 MoE MTP. Both the fit probe and execution use that size. The explicit draft microbatch takes precedence. The target's batch, context, experts, sampling and KV format stay unchanged. The fitter may reuse the resulting workspace savings for experts within its original budget. It makes no advance assumption about whether the weights will match.

A fully covered resident bank can use the selected expert IDs as device indices. Partial banks still resolve misses through the normal scheduler. No predictor can remove an expert from the route.

| Runner environment option | Behavior |
| --- | --- |
| `WILDLLAMA_MTP_SHARE_WEIGHTS=0` | Keep separate buffers. |
| `WILDLLAMA_MTP_COMPACT_WORKSPACE=0` | Inherit the original draft microbatch. |
| `WILDLLAMA_MOE_DIRECT_BANK=0` | Disable the full-bank shortcut. Setting 1 also reserves one fixed layer per eligible partial bank for experiments. |
| `WILDLLAMA_MOE_DECODE_HEAT=1` | Rank a bounded set of eviction candidates by decayed use, giving the committed row higher weight. |
| `WILDLLAMA_MOE_COST_DEPTH=1` | Enable short adaptive MTP when rollback is supported. Use measured transfer bytes per committed token to break close timing decisions. Different proposal depths can change a seeded sample. |
| `WILDLLAMA_MOE_SHARED_OVERLAP=1` | Submit the independent shared FFN before a deferred upload fence, only on supported splits. |
| `WILDLLAMA_MOE_ROUTE_PREFETCH=1` | Try one learned next-layer transfer on the independent queue. Back off on denials or low accuracy. |
| `WILDLLAMA_MOE_DEVICE_VERIFY=1` | Permit the existing GPU verifier on eligible resident, indexed hybrid contexts. Requires compatible samplers, GPU verification and a verifier budget. |
| `WILDLLAMA_MOE_GRAPH_VARIANTS=1` | Permit small retained graph variants within the existing graph budget. A build attempt alone does not establish reuse. |
| `WILDLLAMA_MOE_STATS=1` | Emit cumulative traffic, scheduling, graph and verification counters for diagnostics. |

The experimental options above default to off. To reproduce the small regression checks, generate synthetic GGUF files with `python scripts/make-moe-ram-fixtures.py --native-source <llama.cpp> --output <temp> --qwen4-mtp`. Use the base and draft files with `-ngl 99 -c 1024 -np 1 -b 512 -ub 512 --n-cpu-moe 4 --moe-ram-limit-mib 64 --moe-cache-mib 6 --fit off --spec-type draft-mtp --spec-draft-model <draft> --spec-draft-n-max 2 --spec-draft-backend-sampling` and `WILDLLAMA_MOE_FILE_EXPERTS=resident`. The different draft has a change in the last output element and should share only token embeddings. A 13 MiB bank covers all fixture experts. Check generated token IDs, not just detokenized text.

## Resident expert experiments

The normal single-GPU Windows fitter now accounts for late CUDA workspaces when a resident MoE model uses an external MTP draft and a vision projector. With a tight requested margin it budgets up to 384 MiB including that margin, in addition to the projector estimate. It can trim the replaceable expert bank. It keeps the configured context, KV precision and GPU layers. Other applications can still consume VRAM after fitting.

The transfer and replacement experiments are opt-in. Leave them unset for standard SLRU. The combined frequency, distance and layer policies reduced transfer volume in two real Qwen4 comparisons, but throughput varied with competing GPU work. Use a separate process per variant. GPU paths require a compatible CUDA module, a resident Qwen4 target and a supported placement. A complete bank already uses direct lookup.

For a local per-model preset, create an empty file at
`<OLLAMA_MODELS>/optimizations/sha256-<64 hex digits>.blackwell-moe`.
Use the base model blob filename, including its `sha256-` prefix, followed by
`.blackwell-moe`. For a split GGUF, use the first shard's original blob filename.
Remove or rename the file to disable the preset. Both changes
take effect on the next runner load. Aliases of the same weights share the marker.

On one CUDA SM 12.0 GPU, the launcher selects Blackwell transport with frequency,
reuse distance and layer rebalancing for marked `qwen4exp` weights in `resident`
mode. Looped, GPU-exclusive, diagnostics and host KV recovery skip the preset.
An explicit transport overrides the entire preset. Individual policy overrides
are preserved. The launcher logs selection and the native runner reports
`device_route=3` when it actually uses the specialized route.

| Setting | Scope and limits |
| --- | --- |
| `WILDLLAMA_MOE_TRANSPORT=direct` | Register up to 512 MiB of whole, immutable expert projections for direct asynchronous transfers. Partial registration rolls back. |
| `WILDLLAMA_MOE_TRANSPORT=batch` | Try one CUDA 13 batch of independent gate, up and down copies. Fall back to direct transfers on unsupported drivers. |
| `WILDLLAMA_MOE_TRANSPORT=route` | Dedicate part of a partial bank to GPU lookup and mapped weight gathers. One layer per eligible group, up to 32 route entries, at most 128 slots. Large prompts and tracing keep host routing. |
| `WILDLLAMA_MOE_TRANSPORT=persistent` | Reuse a limited grid of thread blocks across gather tiles within each dispatch. No idle polling between layers. |
| `WILDLLAMA_MOE_TRANSPORT=blackwell` | On SM 12.x use 128 threads and four vectors per thread for the gather. Other devices use the bounded grid. Quantized weights are copied verbatim. |
| `WILDLLAMA_MOE_PAGED_MIB` | Bound the amount of already resident host memory that CUDA may map. The legacy cap is 512 MiB. Setting 0 disables registrations. Values above 512 and up to 16384 enable multiple layers per bank for the Blackwell transport. |
| `WILDLLAMA_MOE_DEVICE_LRU=1` | Enable parallel slot lookup and recency-based eviction on the Blackwell transport. Duplicate MTP routes share a fill. All rows protect their hits before any eviction. |
| `WILDLLAMA_MOE_COMPACT_BANK=1` | Let device decode reuse short-prompt rows after all layers of a Qwen4 expert bank are mapped. Requires device LRU, 256 experts with eight selected, and space for the route headers. See the compatibility conditions below. |
| `WILDLLAMA_MOE_CAPTURE=1` | Emit a device routing operation inside eligible CUDA graphs. Works with the circular and LRU planners. Host tracing, larger batches and unmapped layers retain the existing scheduler path. |
| `WILDLLAMA_MOE_PRECOPY=1` | With captured LRU routing, speculatively load up to this many missing experts from the next layer (0–3). Only the actual router chooses weights for computation. Requires the 256-expert, top-eight layout and compatible device gates. |
| `WILDLLAMA_QSA_OVERLAP=1` | In Qwen4 sparse attention, schedule independent quantized projections beside the indexer on eligible single-GPU captures. The all-pools shortcut still takes precedence. |
| `WILDLLAMA_MOE_REUSE_DISTANCE=1` | Track interarrival time for decode routes. Compare up to 64 probation candidates. Large banks can protect up to 65% of slots while preserving prefill capacity. |
| `WILDLLAMA_MOE_REBALANCE=1` | Count recently evicted experts requested again by each layer. Give layers with high short-term demand more opportunities to retain slots in the same weight layout. Can combine with reuse distance and `WILDLLAMA_MOE_DECODE_HEAT=1`. |
| `WILDLLAMA_MOE_SHARED_CREDIT=1` | After actual sharing of an identical GPU output head, use part of the verified saving for a shared victim buffer. |
| `WILDLLAMA_MOE_KV_LOAN=1` | Use up to half of uncommitted target KV space for a temporary victim buffer. Synchronize and discard it before KV growth or uncertain allocation in either context. One loan per load. |
| `WILDLLAMA_MOE_FLOW_DEPTH=1` | Probe neighboring MTP depths with a cost per committed token, accepted length, transfer volume and hysteresis. Requires one slot with rollback support and a ceiling of 2–4. Proposal counts can change seeded output. |

The two victim-buffer options share one limit of 256 MiB. They require room inside the original explicit bank request after fitting, a free-memory check and no separate GPU allocation cap. One CUDA launch exchanges displaced and restored rows across the three projections. A live buffer can absorb evictions across compatible layers and groups. It is independent of graph addresses. CPU route counters omit GPU-only gathers, so compare traffic only between like paths.

For a small numerical check, build `tests/test-resident-flow.cpp` in the patched native tree against the same llama and ggml libraries. Use the fixture above and the environment listed in the test. It checks a denied loan, an admitted loan and growth through the initial KV boundary. Run `tests/test-server-mtp-depth.cpp` separately to verify depth ceilings, request isolation and rejection of slower choices.

### Resident prompt transfers on Windows

When WildLlama selects the single-bank Blackwell preset for a fully resident
Qwen4 MoE, it can also use already locked expert weights as CUDA DMA sources.
The device router keeps its original slots. Other eligible layers still use
the shared bank and its existing eviction policy. The runner batches
independent misses when the CUDA backend supports it. It preserves transfer
order for dependent writes. Long prompts can copy missed ranges directly
from a registered projection on the consuming stream, including the MMQ
lookahead bytes.

The automatic path requires a single device and at most 16 GiB of host expert
projections. It checks available physical memory and Windows commit before
registering them. This does not allocate a second copy of the weights or
raise the model or VRAM budget. The driver may charge additional memory
for registrations. Unregistered layers keep their staging path.

For comparisons, set these in the server environment before loading the model.

- `WILDLLAMA_MOE_RESIDENT_DMA=0` disables the extra shared-bank registrations.
- `WILDLLAMA_MOE_DIRECT_PREFILL=0` retains the prompt staging path.
- An explicit `WILDLLAMA_MOE_PAGED_MIB` keeps control of the mapping budget
  and disables automatic expansion. Existing GPU routing experiments keep
  their own placement rules.

With `WILDLLAMA_MOE_STATS=1`, look for `shared DMA sources` during loading
and `direct prompt DMA` on an eligible prompt. The normal CUDA bank size
and generation settings should match the staged control.

### Reusing resident experts while reading a prompt

On the automatic Windows Blackwell path above, a long prompt can use the
shared bank before the first generated token. The runner counts the actual
expert IDs from a fresh route. The counts decide which rows to keep in
VRAM. Every expert selected by the model still runs with its original bytes,
weight and position in the reduction.

For 256 experts with eight selected per token, chunks of 128 to 512 tokens
can fill unused slots up to a per-layer share. The shared bank must have at
least 512 slots. At 256 tokens or more, the same layer may also replace
inactive rows with frequently selected ones. Protected rows must have been
absent from two consecutive large chunks. The device router retains its
private slots. Each group of fills is published only after the backend
accepts it on the consumer stream.

The CUDA 13 plugin combines cached GPU rows, registered RAM misses and the
matrix kernel's lookahead bytes in one batch per eligible projection. All
destinations are disjoint. A missing extension or a declined batch uses the
original copy path. Both optimizations use the current memory budgets.

To isolate each change, set a variable before starting the runner.

- `WILDLLAMA_MOE_PROMPT_ADMISSION=0` disables populating the shared bank from prompts.
- `WILDLLAMA_MOE_PROMPT_BATCH=0` disables mixed GPU and host transfers.
- `WILDLLAMA_MOE_STATS=1` prints `prompt admission active` and `batched prompt DMA`
  on first use. Leave statistics off for ordinary inference.

Compare a cold bank and a second, different long prompt in the same process.
Measure prompt ingestion and generation separately from model loading. Test
the same prompts, seeds, draft depth and effective bank size across builds.
Run the `moe-prompt-admission` and `moe-prompt-cuda` CTest cases in the GPU
fixture build. Pass `--require-prompt-batch` to the Windows routing test
below to require the CUDA 13 path and compare each token and its top eight
log probabilities with both previous copy modes.

### Stable selection of Qwen4 sparse attention blocks

Several history blocks can receive the same score at the selection cutoff.
In the generic CUDA path, blocks can win the last place in thread execution
order. Even a greedy reply can then vary between identical requests.

On CUDA devices from Volta onwards with CUB support, the four-head indexer
can select 512 of 513 to 24,576 pools in one thread block per query. It uses
the original 32-bit scores and selects earlier pool indices first on ties.
The mask still applies the same visibility and tail rules. The kernel keeps
the radix counters in shared memory and adds no persistent cache. Other
shapes use the existing selector. The width limit bounds register pressure
on single-token queries.

Run the `qsa-select-cuda` CTest case to check masks, exact cutoff scores,
unique IDs, tied blocks, repeated execution and fallback shapes.
`test-cuda-qsa-select <plugin> --benchmark` times the selector alone.
Use `--reference` with an older plugin to allow arbitrary cutoff ties.
For end-to-end comparisons, repeat a long prompt from a fresh prefix,
then ask different questions about the shared history. Compare retrieved
facts as well as token and probability digests.

### Qwen4 device routing checks

The device planner borrows the current VRAM bank. Each mapped layer has private slots and one metadata row. The shared region keeps enough space for the largest ordinary decode lookup. The CUDA mapping cap counts immutable projections already resident under the model's RAM limit. A failed registration leaves the layer on the shared path. Increasing the cap can still cost host page tables and driver memory.

The graph operation handles at most 32 routed positions per layer, including the starting token and all proposed tokens. At eight experts per token this covers two or three proposals. Other widths retain ordinary scheduling. Pre-copy predicts from the first activation only and never supplies logits to the sampler. The next actual lookup has to confirm every entry before evaluating the experts.

With compact banks, the GPU keeps up to 128 slots per layer. One row at the end of the bank holds the routing headers. Short prompts temporarily borrow the beginning of the same bank. Before overwriting expert weights, the host invalidates the affected headers on the compute stream. The host reads current device tags together with the route for short prompts. Larger prompts take one strided snapshot per bank and evaluation for all layers and projections. Neither path trusts a map left by a previous evaluation. The prompt and decode computations, sampling and weight formats are unchanged.

The compact layout applies independently to fully mapped groups that fit the header and slot limits. Partial registration, route tracing, next-router pre-copy, host route prediction and the dedicated prompt cache retain their usual layout. CUDA mapping can increase host memory pressure even though the GPU bank size stays fixed. Compare prompt and generation times separately, especially for repeated short requests.

Run the integration check with an otherwise idle CUDA device and the pinned native tree.

```sh
python -B scripts/gpu-first/tests/test-paged-qwen4.py \
  --native-source <patched-source> --output <scratch> \
  --server <llama-server> --backend <ggml-cuda-library>
```

The test checks identical token IDs with full and partial mapping, the cache budget, graph capture, pre-copy, QSA overlap and compact bank transitions on both graph and callback paths. For performance measurements keep the model digest, draft depth, effective bank size and prompts fixed. Report generated tokens per second separately from load time and prompt processing. Use a context exceeding the model's indexer threshold when evaluating QSA.
