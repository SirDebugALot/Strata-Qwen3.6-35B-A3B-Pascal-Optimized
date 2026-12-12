# Gemma 4 E4B in the native Strata engine

This development addition runs text inference through the same `strata-engine` C++/CUDA executable and common runtime used for Qwen3.6-35B-A3B and Gemma4-26B-A4B. GGUF architecture and tensor metadata select the model's math. It does not launch an external model engine or PolyStrata server.

E4B is a dense model. Its large per-layer embedding table remains in the host GGUF mapping; only requested token rows move to the GPU. Its42 layers, PLE projection/gating and18 shared-KV layers are implemented in the native Gemma tensor hooks. Shared-KV layers reuse the correct earlier cache owners and avoid allocating duplicate K/V storage. The official Unsloth E4B assistant has four query heads rather than the main model's eight, and reads the actual shared-KV source layers.

## Pascal optimization work

- Native packed quantized dense products use the common DP4A MMQ/MMVQ infrastructure. Existing GGUF quantization is retained.
- Short verification windows reuse floating projection weights across tokens without changing the scalar accumulation order.
- Floating GEMV uses256 physical threads to emulate the original512/1,024 logical threads. Each logical thread keeps its FMA sequence; warp partials are combined in the original order. This reduces padding and synchronization work in short decode windows while retaining exact logits.
- Fused strided PLE multiplication removes an otherwise separate small device copy per layer.
- FP32 PLE gate/projection matrices are stored in BF16 only after checking every value is exactly representable. Arithmetic remains FP32; no native BF16 hardware is required. This saves102.5MiB net VRAM in the measured model.
- The prompt/decode memory transition returns about317MiB of prompt scratch and sliding-attention storage during decode. Large subsequent requests recreate the MMQ workspace and prompt-sized ring; small requests use compact scratch.
- Fixed MTP window2 performed better than window4 on the measured1K document. The target verifies complete vocabulary distributions and keeps accepted prefixes with partial rollback.
- The MTP preset uses up to128 MiB for lossless Q4_K scale/minimum coefficients during decode. It retains the original GGUF weights and uses the common State workspace owner. Prompt restoration releases these coefficients; KV growth drains and unbinds them before mapping new pages, then re-admits within the remaining reserve. E4B is dense: this is coefficient caching, not expert residency.

These settings are currently selected in the local E4B presets. Experiments with larger prompt batches, smaller MMQ tiles, transposed reductions and whole-model/assistant CUDA graphs did not yield a reliable gain and are left off. A checked global BF16 projection/scratch-alias option is experimental. None of these comparisons establishes40 decode or1000 prefill tokens/s; those goals remain open.

## Local execution

Build the common native target with `BUILD-STRATA-UNIFIED-PASCAL.bat` in the development workspace. Run `RUN-GEMMA4-E4B-PASCAL-SERVER.bat` for the original Strata web interface at `http://127.0.0.1:8005/` and OpenAI API at `/v1/chat/completions`. `RUN-GEMMA4-E4B-PASCAL-NATIVE.bat` is now a compatibility entry point for that same server. Both run in the foreground; Ctrl+C closes the server and its native model process. Development uses8005; the server's release default is8080.

For explicit terminal chat, use `RUN-GEMMA4-E4B-PASCAL-CONSOLE.bat`; `/quit` unloads and exits. The Python layer performs HTTP, tokenization, chat-template formatting and display; inference is entirely in the same native C++/CUDA executable. The server uses this repository's `serve/server.py` and `serve/web/index.html`, not an external model server. Tokenizer and chat template are read from the same GGUF passed to the native engine. All launchers pause on success and failure and preserve the original exit code; explicit unattended callers may set `STRATA_NO_PAUSE=1`, with one pause at the outermost entry point.

Gemma thought channels follow [Google's control-token format](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4); normal answers remain content when thinking is disabled. This integration serves text and supports streamed/non-streamed responses and prompt/decode Monitor rates. Gemma tool-call parsing is not implemented; such requests fail explicitly rather than being interpreted as ChatML. Qwen's existing output parser remains in use for Qwen.

The local presets reference the already-present Unsloth Q4_K_S model in `D:/models`, the official Q8_0 assistant in the user's TEMP model folder, context25,000,512 prompt rows and one request at a time. A separate Google QAT Q4_0 format screen also ran successfully; it is a different set of weights and its numbers are not source-optimization gains.

## Validation and measurements

Detailed raw run manifests, model/binary hashes, A/B/rest/B/A results, failures and full-vocabulary numerical screens are kept in the development workspace's `unified-engine-eval/GEMMA-E4B-CHECKPOINT.md` and JSON reports. Floating virtual threads alone measured23.24→24.74 decode(+6.45%) with345.27→344.90 prefill(-0.10%) on1,024 input/512 output tokens. The qualified coefficient cache added24.73→25.08 decode(+1.43%) with342.58→340.67 prefill(-0.56%) in a separate comparison; do not multiply percentages from separate controls.

On a second1K document with1,000 output tokens, the combined preset measured22.55→24.30 decode(+7.77%) against the preserved previous selected build. Prefill means were320.78→339.21; the first A sample was303.20 and its variance is retained, so this is not a confident prefill improvement claim. Each side averages two runs in A /10s /B /45s /B /10s /A order. All four1,000-token sequences were identical. Conditions: GTX1050 Ti Mobile4GB, greedy temperature0, official assistant, fixed MTP2,512 prompt rows,25K context limit with elastic resident KV.

32-row1K and8-row8K+128 logits/rollback screens match preserved native controls bitwise. Two8K load/generate/unload cycles exercised KV6K→8K→10K and coefficient re-admission, returning3,503,711,847 CUDA free bytes both times. Earlier external llama.cpp GPU comparison had32/32 top1 agreement but was not bitwise. These limited screens are not a broad model-quality certification. Targets40 decode/1000 prefill remain unmet.

The final complete bounded2s CUDA trace records kernel/copy work over93.95% of the process timeline, with Q4_K matrix kernels accounting for69.55% summed duration. This is timeline coverage, not measured SM occupancy. Repeated Q4_K matrix work remains the main decode target. Old Qwen/A4B32-row full-logit controls also remain bitwise identical with the new E4B options off. A separate finite native HTTP check verified the original Strata page, model listing, non-streamed/streamed completions, thinking on/off and Monitor rates; it closed its ephemeral-port server and native process afterward. The short API smoke is a functionality check, not a throughput benchmark. Server launchers start only when the user runs them.

Sources: [Google Gemma4 model card](https://ai.google.dev/gemma/docs/core/model_card_4), [Unsloth E4B GGUF and official assistant](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/main/MTP). Original Strata's bounded ngram row reader is useful reference for early lookup/caching, but E4B's PLE uses direct token-ID lookup rather than Qwen's hashed ngram table.
