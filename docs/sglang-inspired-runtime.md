# SGLang-inspired runtime work

This update adapts ideas from SGLang's
[overlap scheduler](https://github.com/sgl-project/sglang/blob/3b6c28b0b9aff784115bafeecc67f37e1fe43454/python/sglang/srt/managers/scheduler.py),
[prefix cache](https://github.com/sgl-project/sglang/blob/3b6c28b0b9aff784115bafeecc67f37e1fe43454/python/sglang/srt/mem_cache/unified_radix_cache.py),
and [post-verification graphs](https://github.com/sgl-project/sglang/blob/3b6c28b0b9aff784115bafeecc67f37e1fe43454/python/sglang/srt/speculative/eagle_post_verify_graphs.py)
to the existing GGML/llama.cpp runtime. The implementation preserves existing
model formats, context capacity, sampling settings and saved profiles.

## Reusing work from tokenization through delivery

The following paths run automatically with the corresponding native patches.
They leave model files, KV precision, context limits and sampling settings alone.

* The [segment encoder](https://github.com/sgl-project/sglang/blob/c6425616b3af6098272e165c2b05bbd5842e272d/python/sglang/srt/entrypoints/openai/parallel_prompt_encode.py#L28-L36)
  motivates reuse at special-token boundaries. Patch `232` keeps matches
  inside one tokenization call. It compares every byte before reusing IDs,
  handles the initial metaspace separately and keeps the original precedence
  of overlapping markers. BPE merges borrow immutable vocabulary storage.
  Most splitters now recycle a single word buffer.
* [Forwarding token IDs](https://github.com/sgl-project/sglang/blob/c6425616b3af6098272e165c2b05bbd5842e272d/python/sglang/srt/managers/tokenizer_manager.py#L1780-L1811)
  avoids a second tokenizer pass when sizing a locally formatted text history.
  The first full candidate can transfer its reply once to the same runner
  for the same text. Media, shorter probes and oversized inputs keep the
  count-only path. The independent input budget check still uses exact IDs.
* Patch `233` applies [growing prefix comparisons](https://github.com/sgl-project/sglang/blob/c6425616b3af6098272e165c2b05bbd5842e272d/python/sglang/srt/mem_cache/radix_cache.py#L252-L292)
  to cached text, including text sent to a vision-capable runner. Actual media
  still requires matching chunks. Checkpoint inspection can read a matching
  prepared chat without consuming its single submission. The preparation key,
  exact body, expiry and output cap must agree. The client always sends the
  complete bounded request if the runner loses its preparation.
* [Compact score rows](https://github.com/sgl-project/sglang/blob/c6425616b3af6098272e165c2b05bbd5842e272d/python/sglang/srt/layers/logits_processor.py#L2380-L2418)
  inspired ordering indices for large vocabularies. With at least 65,536
  logits and 1–128 requested alternatives, the native response path builds
  records only for the requested prefix. The sum still includes the full
  row in the original partial-sort order. Streaming transfers the candidate
  list once, preserves raw bytes of split characters and bounds Go scratch
  to one row. Callback values remain valid after later events.
* Patch `234` adapts [expert wave planning](https://github.com/sgl-project/sglang/blob/c6425616b3af6098272e165c2b05bbd5842e272d/python/sglang/srt/layers/moe/paged_experts/residency.py#L49-L67)
  to the existing token-major prefill executor. It tracks up to 512 expert
  tags in 1 KiB of local storage and allocates a table for larger pools.
  It resets tags on wrap and preserves every window boundary, expert ID
  and row order. The planner does not predict routes or load extra weights.
* The [waiting queue](https://github.com/sgl-project/sglang/blob/c6425616b3af6098272e165c2b05bbd5842e272d/python/sglang/srt/managers/schedule_policies/planner.py#L350-L404)
  and [embedding serializer](https://github.com/sgl-project/sglang/blob/c6425616b3af6098272e165c2b05bbd5842e272d/python/sglang/srt/entrypoints/openai/serving_embedding.py#L268-L302)
  informed two Go changes. Dispatch slides the active queue and keeps the
  existing age and priority rules. Float embeddings can reuse up to four
  identical rows within a response block. Signed zeros remain distinct.

To compare host work, run the following microbenchmarks on the same CPU.

```sh
go test -run '^$' -bench 'Benchmark(NativeHistoryText|NativeStreamLogprobs|SizedCompletion|NativePromptBody|SchedulerPendingDispatch|EmbeddingReuse)$' -benchmem ./llm ./server ./middleware
```

For tokenizer parity, compile `scripts/gpu-first/tests/test-tokenizer-reuse.cpp`
against the llama.cpp headers and import library. Run the same executable with
each library as `test-tokenizer-reuse MODEL.gguf out.ids 5` and compare the
binary outputs. It opens only vocabulary metadata. Native regression tests
cover the prefix index, server components, MoE partitions and expert plans.
These measurements isolate parts of a request. They cannot establish GPU
generation speed or memory savings for model weights.

## Host work on the request path

These Go adaptations use the existing native protocol. They run automatically
on eligible requests and require no Python service, CUDA rebuild or profile change.

* [Incremental marker recognition](https://github.com/sgl-project/sglang/blob/37a2fb644647eb5817c8600410ff5759cd82ab92/python/sglang/srt/function_call/qwen4_detector.py#L892)
  lets Qwen-family parsers emit comparisons and markup without sending every
  angle bracket through the tool grammar. Each parser still owns its delimiters
  and whitespace rules. [Poolside](https://github.com/sgl-project/sglang/blob/37a2fb644647eb5817c8600410ff5759cd82ab92/python/sglang/srt/function_call/poolside_v1_detector.py)
  inspired scanning only the incoming fragment and possible marker overlap
  while Laguna holds an ambiguous alias or JSON object.
* [Dynamic tokenization](https://github.com/sgl-project/sglang/blob/37a2fb644647eb5817c8600410ff5759cd82ab92/python/sglang/srt/managers/async_dynamic_batch_tokenizer.py#L65)
  separates tokenizer width from embedding slots. For a single-slot runner
  with a physical token limit, up to eight pending texts from the same request
  share a tokenizer call (256 KiB combined). Eight active rows can overlap
  preparation. Each embedding still uses one slot. Media and large individual
  texts keep their own tokenization. Unsupported or size-limited batches
  fall back to individual calls. No inputs are shared between requests.
* [Vision geometry reuse](https://github.com/sgl-project/sglang/blob/37a2fb644647eb5817c8600410ff5759cd82ab92/python/sglang/srt/multimodal/vision_geometry_cache.py#L90)
  avoids reading headers for fixed visual budgets. Dynamic estimates can
  reuse the last short header only when every byte requested by the decoder
  matches and no read exceeded the available data. Each image still counts.
* [Admission on reuse](https://github.com/sgl-project/sglang/blob/37a2fb644647eb5817c8600410ff5759cd82ab92/python/sglang/srt/multimodal/cache/preprocess_cache.py#L425)
  lets a recurring WebP displace stale conversions after a context cut.
  The per-request cache retains at most eight entries and 4 MiB of keys and
  PNG buffers. A fingerprint informs admission only. Hits require identical bytes.
* [Request routing keys](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/managers/schedule_policies/rankers/cache_agnostic.py#L87)
  let the scheduler reuse the admitted model identity when scanning the
  queue and retrying placement. Shard order is significant. Priorities,
  affinity checks and the maximum number of overtakes stay unchanged.
* [Growing comparison windows](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/mem_cache/radix_cache.py#L252)
  apply to saved chat branches. A 4 KiB probe handles early edits. Reads
  then grow up to 64 KiB on matching prefixes. Each active probe borrows
  a 64 KiB reader. Delta files can use a second reader for base spans.
  Token comparison remains exact. The normal integrity checks still run
  before a selected checkpoint can be restored.
* [Flat token and candidate arrays](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/managers/io_struct.py#L1956)
  pack native tokenizer rows and top log probabilities separately. Each
  slice has its own capacity limit. Token batches share at most 65,536 IDs
  before falling back to individual allocations.
* [Simple completion chunks](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/entrypoints/openai/serving_completions.py#L382)
  and [typed stream events](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/entrypoints/openai/sse_utils.py#L62)
  reuse per-stream storage for synchronous writes. Retained Responses events
  keep independent data. Log probabilities and final completion chunks
  continue through the full encoder.

To measure these paths, run `go test -run '^$' -bench
'SchedulerRequestRouting|CheckpointPrefixWindow|NativeTokenizeBatchReply|NativeLogprobRows|CompleteDeltaStream|ResponsesDeltaStream'
-benchmem ./server ./llm ./middleware ./openai`. These tests measure host
work with fixtures, including file reads for checkpoints. They do not measure
model inference or physical disk throughput.

To measure host costs independently of inference, run `go test -run '^$'
-bench 'StreamedMarkup|LagunaPendingCode|EmbeddingSingleSlotWindows|ChatMediaGeometry|NativeMediaWindow'
-benchmem ./model/parsers ./server ./llm`. The loopback fixture measures the
tokenizer transport. The in-process control omits that cost.

## Tool history, reasoning and multimodal requests

* [SGLang normalizes string arguments once](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/entrypoints/openai/serving_chat.py#L369).
  WildLlama can hand decoded calls from a compatibility adapter to the native
  chat handler in the same request. It copies mutable maps and lists, retains
  argument order and applies native number handling. Complex values beyond
  four levels, noncanonical types and invalid UTF-8 take the JSON path.
  Standalone adapters still produce complete JSON for downstream readers.
* [Prefix checks for union values](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/function_call/utils.py#L725)
  let parsers sharing the Qwen tool argument reader skip impossible numeric
  and container conversions. The original type precedence and precision rules
  still apply, including whitespace around JSON null.
* [Reasoning grammar variants](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/constrained/reasoner_grammar_backend.py#L799)
  inspired a separate LRU for the rules that detect the end of reasoning.
  Up to 16 entries share a 64 KiB key and rule budget. Ordered closing markers
  and the generated rule prefix are the key. Each request supplies its own
  output grammar. This cache stores neither the user prompt nor the schema.
* [Deduplicating media encodes](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/managers/mm_schedule.py#L863)
  saves repeated work within a single embedding request. The individual
  runner path compares text and the exact bytes of one or two attachments
  in order. A hash only chooses a candidate. Each output row gets independent
  vector storage and its own token count. Unique rows pay for indexing.

Run `go test -run '^$' -bench
'ConvertedToolHistory|StreamedToolUnion|NativeThinkingGrammar|EmbeddingMediaReuse'
-benchmem ./middleware ./model/parsers ./llm ./server` to measure these
operations. The embedding fixture counts calls and encodes synthetic media
without executing a model.

## Reuse across catalog scans and text requests

* [Segmented eviction](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/mem_cache/evict_policy.py#L121-L138)
  gives reused immutable GGUF headers priority over entries read once during
  catalog scans. The protected entries share at most 16 slots and 2 MiB of
  the existing 32-slot, 4 MiB budget. Priority expires after 64 cold
  admissions. Every hit still checks all shards. This cache holds no weights.
* [Segmented template rendering](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/parser/glm53_chat_template.py#L309-L448)
  inspired direct writes of GLM, Laguna, Poolside and Nemotron history.
  Each renderer still decides which previous reasoning and tools to include.
* [Separating request metadata from the payload](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/managers/scheduler_components/request_frame.py#L75-L130)
  lets native tokenization and completion borrow the middle of a prompt of
  at least 8 KiB. The edges are escaped separately. A middle that needs JSON
  escapes or contains invalid UTF-8 uses the original encoder for the request.
* [Specialized streaming deltas](https://github.com/sgl-project/sglang/blob/59d352c8f45f7dbe1ce26663219679e6038f7486/python/sglang/srt/entrypoints/openai/sse_utils.py#L62-L130)
  inspired a bounded buffer for plain native NDJSON chat and generation
  updates. Escaped text, metrics, tools and final messages continue through
  the standard encoder. Each update is still flushed immediately.

Measure these CPU operations with `go test -run '^$' -bench
'BlobCacheCatalogScan|BlobCacheWorkingSet|SegmentedToolHistory|NativePromptBody|StreamTextDeltas'
-benchmem ./fs/gguf ./model/renderers ./llm ./server`. They exclude model
inference and network transport.

## Reasoning history and tool calls

* [Template-specific reasoning history](https://github.com/sgl-project/sglang/blob/bddc76c2af401a7b18745da3f744b44cb686e2a7/python/sglang/srt/entrypoints/openai/serving_chat.py#L5366)
  informs the order of context-fit probes for Qwen 3.8, D3 and reviewed
  native templates that keep earlier reasoning. Counting still determines
  the earliest fitting turn. A prompt that already fits needs no extra probe.
* [Replaying native call names](https://github.com/sgl-project/sglang/blob/bddc76c2af401a7b18745da3f744b44cb686e2a7/python/sglang/srt/entrypoints/openai/serving_responses.py#L2274-L2286)
  avoids decoding discovered schemas when resolving a namespace would leave
  the call unchanged. Responses history decoding also reuses the native text
  decoder on validated strings and reserves space for adjacent parallel calls.
  Ambiguous aliases still resolve in declaration order.
* [Qwen tool types](https://github.com/sgl-project/sglang/blob/bddc76c2af401a7b18745da3f744b44cb686e2a7/python/sglang/srt/function_call/qwen4_detector.py#L167-L195)
  and [Glimmer tool registration](https://github.com/sgl-project/sglang/blob/bddc76c2af401a7b18745da3f744b44cb686e2a7/python/sglang/srt/function_call/muse_glimmer_detector.py#L87-L88)
  inspired compact schema handling. Qwen, GLM, Laguna and Glimmer check
  `anyOf` branches directly. Glimmer stores the parameter map for each
  registered name. A tool without parameters remains registered.
* [Skipping empty spans](https://github.com/sgl-project/sglang/blob/bddc76c2af401a7b18745da3f744b44cb686e2a7/python/sglang/srt/managers/detokenizer_manager.py#L229-L254)
  and [incremental decoding](https://github.com/sgl-project/sglang/blob/bddc76c2af401a7b18745da3f744b44cb686e2a7/python/sglang/srt/managers/incremental_detokenize.py#L207-L257)
  informed the native stream reader. Empty separators still reset SSE state.
  Compact argument fragments go directly to the call buffer before the next
  read. Only complete, validated tool calls reach the client.

Run `go test -run '^$' -bench
'PromptReasoningHistory|ResponsesCodingRequest|ResponsesReplay|StreamedToolSchema|NativeStreamChunks'
-benchmem ./server ./openai ./model/parsers ./llm`. The prompt benchmark
uses a synthetic token counter. The filtered completion benchmark applies
only when the runner filters partial events.

## Reuse within a single request

* Following SGLang's [instruction handling](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/parser/muse_spark_chat_template.py#L484-L515),
  Qwen 3.5, 3.8 and VL render leading system and developer messages separately
  from the history. Interleaved instructions retain the existing normalization.
* The [Messages protocol](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/entrypoints/anthropic/protocol.py#L200)
  and [streaming deltas](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/entrypoints/anthropic/serving.py#L2128-L2213)
  inform the direct decoding of content blocks and synchronous event writes.
  The writer borrows scratch space per stream, flushes each event as before
  and releases references after the write. The public converter still returns
  independently owned events.
* Inspired by [per-image reuse](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/managers/mm_schedule.py#L863-L940)
  and [media packing](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/utils/media_wire.py#L78-L154), the native request
  encoder reuses base64 spans for byte-identical attachments of at least
  4 KiB among four recent entries. Mixed audio can go directly into the
  final request. All media still appear in their original order on the wire.
* Adapting [prefix matching](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/mem_cache/radix_cache.py#L463)
  to embedding batches, the sequential tokenizer window remembers up to four
  truncated prefixes. All retained token IDs must match to reuse the decoded
  text. The window is cleared before inference. Individual workers and
  retries after a physical context limit bypass this lookup.

Measure preparation and serialization separately from model throughput.

```sh
go test -run '^$' -bench 'Benchmark(QwenInstructionPrefix|MessagesWire|DecodeCodingMessages|MessagesHistoryConversion|MessagesToolResults|MessagesUserText|NativeMediaWire|EmbeddingPrefixWindow)$' -benchmem ./model/renderers ./anthropic ./middleware ./llm ./server
```

## Fewer prompt probes and smaller stream updates

* SGLang [tracks multimodal spans](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/managers/mm_prefix_key.py#L19-L83)
  and [separates initial instructions](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/parser/minimax_m3_chat_template.py#L381-L419).
  WildLlama searches reviewed Qwen histories one interval at a time. It
  bisects only among legal cuts with the same retained images, keeping
  tool groups together. Custom native media counters and unknown templates
  retain the general search for histories with earlier images.
* Following [request framing](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/managers/io_struct.py#L3369-L3420),
  native text-only embedding requests can borrow a large, unchanged input
  through a replayable body. Tokenization and embedding batches of at least
  8 KiB copy plain documents directly into the outgoing buffer. Inputs
  needing JSON escapes use the existing encoder.
* Following [incremental reasoning parsing](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/parser/reasoning_parser.py#L786-L817),
  the local Qwen 3.5 parser returns slices on either side of the reasoning
  boundary. It holds back incomplete delimiters and trailing whitespace.
  The Coder tool parser stores each pair of XML offsets inline.
* Inspired by [typed chat deltas](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/entrypoints/openai/sse_utils.py#L62-L130)
  and [simple completion frames](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/entrypoints/openai/serving_completions.py#L382-L409),
  the OpenAI-compatible writers reuse the last successful frame for simple
  continuations of the same model, including switches between reasoning
  and visible text. Each event still gets one
  synchronous write. Short strings needing escapes use the JSON encoder
  for just that string. Complex frames and large payloads use the full
  typed encoder. Retained scratch space remains capped at 4 KiB.

These measurements cover CPU preparation and simulated transports. A probe
counts one prompt sizing call. End-to-end latency depends on the tokenizer
and the runner.

```sh
go test -run '^$' -bench 'Benchmark(PromptWindowReuse|NativeDocumentWire|QwenReasoningBoundary|QwenToolParameters|QwenToolLineEndings|ChangingDeltas|ChatDeltaStream|CompleteDeltaStream)$' -benchmem ./server ./llm ./model/parsers ./middleware
```

## Tool-heavy chats and pending requests

* Following [SGLang's assembly of assistant turns](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/parser/minimax_m3_chat_template.py#L317-L346),
  long native chats with short turns can write tool calls into the request
  buffer directly. Arguments are still ordered JSON strings. Media and long
  documents retain the existing encoder.
* The [typed argument renderer](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/parser/muse_spark_chat_template.py#L212-L242)
  inspired a shared XML writer for Qwen3 Coder and Qwen 3.5/3.8. Each
  template controls its own separators. The size estimate counts call
  tags without serializing the parameters twice.
* SGLang [tracks which adapters are already eligible](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/managers/scheduler.py#L6552-L6575).
  WildLlama tracks background queue depth to avoid searching for a missing
  priority class. A matching model key at the head ends the affinity scan.
  Runner compatibility, priority aging and cancellation checks still apply.
* Adapting the [deduplication of pending encodes](https://github.com/sgl-project/sglang/blob/2405045ad70e69e1eec292ba8635d35e2a484ff8/python/sglang/srt/managers/mm_schedule.py#L863-L946)
  to text, single-slot embedding runners can share a result within one
  eight-row tokenizer window when both texts require truncation and all
  retained IDs match. Each caller receives a separate vector and its own
  token count. Raw texts that fit and media retain their existing rules.

These CPU benchmarks use synthetic requests. They do not measure GPU throughput.

```sh
go test -run '^$' -bench 'Benchmark(NativeToolReplay|NativeToolResults|NativeToolHistoryWire|NativeChatHistoryEncoding|QwenToolCalls|SchedulerPendingDispatch|SchedulerRequestRouting|EmbeddingSinglePrefix)$' -benchmem ./server ./llm ./model/renderers
```

## Media budgets, token batches and streaming

* SGLang [checks visual work before prefill](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/managers/scheduler_components/prefill_admission.py#L1150-L1163).
  When a reviewed Qwen history needs truncation, WildLlama can skip
  candidate cuts whose retained images alone exceed the same budget used
  by the full counter. The initial count, pinned instructions, tool groups,
  strict input check and final legal fallback are preserved. A runner that
  counts media itself still controls the decision.
* Inspired by [in-batch prefix sharing](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/managers/schedule_policies/planner.py#L457-L485)
  and [block comparisons](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/mem_cache/radix_cache.py#L252-L283),
  the native tokenizer client compares adjacent compact rows in 128-byte
  blocks. Only complete IDs ending before a matched comma are copied.
  The suffix still requires validation. Returned slices have independent
  storage and retain no references to the response body.
* The [Mistral detector](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/function_call/mistral_detector.py#L111-L157)
  consumes consecutive calls from one input. The Ministral parser advances
  through a single buffer and keeps only the incomplete suffix. Plain text
  without possible tags can bypass event construction.
* Following SGLang's [typed SSE writer](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/entrypoints/openai/sse_utils.py#L62-L130)
  and [sequenced text events](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/entrypoints/openai/serving_responses.py#L4019-L4033),
  the Responses API writes short text and reasoning deltas into a reusable
  frame. The general encoder handles large and complex events. Short code
  fragments in chat and completion streams reuse the same escaping rules.
  Each event retains its original sequence number, framing and flush.

These benchmarks use synthetic history, a mock tokenizer transport and
in-memory output. They measure host processing only.

```sh
go test -run '^$' -bench 'Benchmark(PromptMediaAdmission|NativeBatchTokenPrefixes|MinistralDeltas|ChatDeltaStream|CompleteDeltaStream|ChangingDeltas|ResponsesDeltaStream)$' -benchmem ./server ./llm ./model/parsers ./middleware
```

## Native text streams and parallel tool histories

* [Typed stream events](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/entrypoints/openai/sse_utils.py#L62-L130)
  and [fast event decoding](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/entrypoints/openai/serving_chat.py#L1229-L1247)
  inspired two native NDJSON paths. The server reuses the validated model
  header and escapes short code fragments directly. The Go client decodes
  compact chat and generate deltas, including thinking. Both keep the
  standard JSON path for extensions, tools, errors and final counters.
* The [Qwen tool detector](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/function_call/qwen3_coder_detector.py#L481-L560)
  keeps partial calls across deltas. WildLlama consumes complete XML calls
  from the incoming string and retains the unfinished suffix. Parameter
  depth still protects closing tags embedded in code.
* [Tool call ID lookup](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/parser/muse_spark_chat_template.py#L338-L363)
  informs truncation of parallel tool histories. In-order results need
  only a positional check. Reordered results can use a small index for
  one assistant turn. Delayed or ambiguous results use the full history.
* [Prefix matching](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/managers/schedule_policies/planner.py#L475-L485)
  also applies to interleaved tokenizer rows. Compare at most eight earlier
  rows of the same response and copy only validated IDs up to a comma.
  No document data survives in a cross-request cache.

These benchmarks measure host processing in isolation. They exclude inference.

```sh
go test -run '^$' -bench 'Benchmark(ClientNativeDeltas|ClientTextOperation|StreamTextDeltas|NativeInterleavedTokenPrefixes|PromptParallelToolBoundaries|QwenToolBatch)$' -benchmem ./server ./llm ./model/parsers ./api
```

## Multimodal history, log probabilities and embedding requests

* SGLang [finds the relevant range of media spans](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/managers/mm_schedule.py#L1435-L1463)
  before processing groups. For reviewed multimodal chat templates,
  WildLlama checks the first legal cut, then probes the shortest history
  of each remaining fixed-media interval. An over-budget minimum rules
  out that interval. Search never crosses an image renumbering boundary.
* Following [SGLang's raw probability handling](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/entrypoints/openai/serving_chat.py#L5004-L5068),
  compact single-token replies preserve the actual token bytes independently
  of their display text. Up to 20 alternatives fit the specialized reader.
  Unsupported shapes and invalid fields still go through the JSON decoder.
* The [Qwen detector](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/function_call/qwen4_detector.py#L398-L436)
  distinguishes nested examples from actual arguments. The local Qwen Coder
  parser tracks parameter depth and copies literal examples directly. The
  XML decoder handles ambiguous input with the original rules.
* Inspired by [deduplicating pending encodes](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/managers/mm_schedule.py#L863-L946)
  and [admitting on reuse](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/multimodal/cache/preprocess_cache.py#L425-L447),
  single-slot embedding requests can reuse truncated rows across tokenizer
  windows after an exact repetition. Up to eight source indices share a
  16,384-ID budget. Parallel runners can look up additional prefixes inside
  one 64-row window with up to 256 KiB of extra decoded text. Reuse always
  checks the full retained IDs. Raw inputs that fit, media, ordering,
  per-path usage accounting and independent output vectors are preserved.
  No cache survives a request.
* The [OpenAI binary embedding layout](https://github.com/sgl-project/sglang/blob/93baa0d901e9669120cba31e0d69c6ed0954d151/python/sglang/srt/entrypoints/openai/serving_embedding.py#L268-L279)
  already matches native float32 storage on little-endian hosts. Base64
  encoding can read those bytes synchronously without a staging copy.
  Other hosts retain explicit little-endian packing.

Measure these CPU paths separately from inference with synthetic inputs.

```sh
go test -run '^$' -bench 'Benchmark(PromptMediaWindowEdges|NativeStreamLogprobs|QwenEmbeddedToolText|EmbeddingSinglePrefix|EmbeddingPrefixWindow|FloatsToBase64)$' -benchmem ./server ./llm ./model/parsers ./openai
```

## Exact prefix lookup

Patch `025` indexes immutable cached token spans using sorted entries and
adjacent longest-common-prefix lengths. A long shared prefix is compared once
instead of being scanned again for every cached snapshot. The index borrows
the existing token arrays and does not copy prompts or serialized model state.

The existing cost-based restore decision, list ordering and fallback scoring
remain unchanged. Small caches use the original scan. Multimodal prompts,
incomplete indexes and failed optional allocations retain the exact original
comparison. Entries are removed before their token owner is moved or freed.
Index entry storage is capped at 1 MiB, separately from snapshot payload limits.

Snapshots still own complete KV, recurrent, draft and speculative state. This
change adds a compact shared-prefix index; it does not introduce shared GPU KV
pages or change a checkpoint's restore boundary.

## Post-verification host work

Patch `026` avoids rebuilding intermediate host candidate arrays when the
backend has already selected tokens for a matching verification batch. Eligible
accept handlers cannot inspect the deferred candidates or throw. Unknown or
stateful handlers keep the original path. The final public candidate view is
materialized before returning, with the same selected index and values.

This path applies when target backend sampling is enabled. The default CPU
target path and single-row draft sampling retain their original behavior.
It does not remove graph-output transfers or add a device-side commit graph.

Rejection verification also uses a bounded token-probability index for large
draft distributions. It preserves the first occurrence of duplicate token IDs,
target iteration order, floating-point arithmetic and RNG consumption. Small
top-k supports use linear lookup. The reusable workspace is capped at 1 MiB per
sampler and is excluded from sampler snapshots.

## Bounded CPU preparation

Patch `027` prepares eligible queued text-request samplers on one lazy worker
while current inference can continue. The number of outstanding preparations
is bounded by the configured parallel capacity. Queued work owns its sampling
configuration; slot selection, KV changes, backend attachment and state restore
remain on the inference thread.

Cancellation releases the request's preparation ticket. A running canceled job
continues to occupy its budget until it finishes. Model unload stops and joins
the worker before releasing the vocabulary and prepared samplers. Cold requests
retain synchronous admission; unsupported request types and large grammars use
the original path.

This window requires a following request to reach the native queue. The Ollama
wrapper can serialize requests earlier for architectures with restricted
parallelism; this update retains those restrictions and the existing sequence
isolation rules.

Prompt accounting is aggregated during asynchronous decode, before the existing
output fence. Post-fence accounting uses per-slot counts instead of rescanning
the token batch twice. Timings and result publication retain their synchronization
boundaries.

## Validation and performance interpretation

Validation uses local synthetic models and small CPU/CUDA fixtures. The HTTP
comparison is available as
[`integration/native_sglang_smoke.py`](../integration/native_sglang_smoke.py).
It refuses models larger than 64 MiB and explicitly selects CUDA when requested,
so a missing CUDA backend cannot silently turn a GPU test into a CPU result.

Component measurements establish reduced comparisons, candidate materializations
and metadata scans. They do not establish a new large-model tokens/s result or
performance parity with SGLang. The underlying engine still uses its existing
GPU memory layouts and sampling interfaces.

The [validation record](benchmarks/sglang-adaptation-20261030.json) includes
23 CPU CTest cases, two standalone MSVC helper fixtures, five CUDA cases,
44 server component cases, and 100 before/after HTTP cases across CPU/CUDA and
ordinary/speculative generation. Separate legacy HTTP sampling comparisons
retain identical text, tokens and probabilities in eight cases.

For 128 cached token spans sharing 8,192 tokens, the exact lookup fixture reduces
token comparisons from 1,048,705 to 8,206. In the actual cache-selection component
benchmark with 32 entries, the medians for 1,000 queries were 153.42 ms for the
original scoring scan and 5.24 ms for indexed selection. The benchmark compares
the selection routines, without model execution, serialization or GPU transfers.
