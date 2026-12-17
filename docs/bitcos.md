# Qwen4 BITCOS V1

In Wildgoose, search for **BITCOS** in the local model browser and select
**Baixar BITCOS V1**. The API equivalent is an ordinary pull of
`huggingface.co/TheSanchezian/Qwen4-35B-Bitcos-Ternary-Hybrid-Uncensored:bitcos-v1`.
The import targets [one immutable V1 release](https://huggingface.co/TheSanchezian/Qwen4-35B-Bitcos-Ternary-Hybrid-Uncensored/tree/752e80fd866f61464d6f280ba22d115b57760c70).
Other releases and arbitrary Safetensors imports are outside this importer.

Keep the OpenUncensored Qwen4 Q4_K_M installation until conversion completes.
WildLlama reads its 11 tokenizer records and checks their SHA-256 before any
transfer. No weights are copied from that model. Wildgoose seeds the new
profile from its default inference settings if available. The resulting
model has its own vocabulary, chat template and embedded MTP layer. It can
run independently and needs no external draft.

Allow 52 GiB on the model drive for the 85 input files and the streamed
26.4 GiB output. Transfers use the ordinary resumable blob store. The server
checks each input against the pinned size and hash and executes no remote
code. After publication the importer removes newly downloaded temporary
inputs only if unreferenced. With NOPRUNE, pre-existing cached inputs
remain untouched. A repeat pull verifies the installed GGUF.

The output uses WildLlama-specific GGUF types 44 and 45. Use the matching
text backend. Ternary experts retain their bitmap signs, per-group FP16
scales and input rotations. Affine experts retain 4-bit codes, scales and
minima. Row-wise INT8 scales are repeated across Q8_0 blocks. Engram rows
use Q4_1 with duplicated scale/minimum pairs. These layout changes introduce
no additional rounding of stored quantized values. Floating-point reduction
order and generation results may differ between engines.

For a small numerical check, use the patched llama.cpp source and run
`scripts/make-moe-ram-fixtures.py --native-source SRC --output FIXTURES --bitcos`
with Python, then `scripts/gpu-first/tests/test-bitcos.py --server SERVER --fixtures FIXTURES`.
Add `--backend CUDA_LIBRARY` to include checks with a constrained GPU expert
cache and host-resident experts. The F32 reference folds the rotations into
the weights independently. A synthetic check does not measure real model
quality or throughput.
