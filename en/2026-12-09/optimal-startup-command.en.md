# Research: Optimal Launch Parameters for Qwen4-35B-A3B UD-IQ3_XXS in llama.cpp

**Date:** December 9, 2026  
**Status:** Practical analysis based on user measurements and current documentation; recommendations require controlled A/B testing.  
**Target task:** Achieve high generation speed and long-context processing performance on the available local hardware without sacrificing operational stability.

> **Main conclusion:** The current configuration already delivers a strong result: approximately 40 tokens/s for generation with a short context and 30–35 tokens/s with a long context. There is no reason to change all flags drastically. First, keep CPU placement for PLE, Flash Attention, Q4 KV cache, and the single-slot server configuration; then separately test the impact of the actual prompt length, the GGUF file's storage location, and MTP speculative decoding.

---

## 1. Input Data and Scope of the Research

This research is based on three groups of data:

1. Practical results provided for the current `llama-server` launch.
2. The previous study of Russian-language Qwen4 stability: [qwen-sampler-russian-stability.md](https://github.com/ericnorthwest/local-ai-lab-notes/blob/main/ru/2026-12-07/qwen-sampler-russian-stability.md). It documents a successful sampler profile, but does not record the llama.cpp version, hardware configuration, or comparative speed tests.
3. Current llama.cpp documentation and Qwen4 materials, checked on December 9, 2026.

This is not a laboratory benchmark with multiple repetitions and an identical set of prompts. Therefore, the values already measured are treated as user observations, not as universal model performance on every computer.


### 2. Main Machine Configuration

| Component | Known configuration |
|---|---|
| CPU | Intel Xeon E5-2690 v3, 12 physical cores / 24 threads |
| GPU | AMD Radeon RX 7600 XT |
| Video memory | 16 GB VRAM |
| System memory | 48 GB RAM; an 8 GB swap file is also known to be present, but it should not be considered a substitute for physical RAM |
| Graphics API | Vulkan; the device was selected as `Vulkan0` in llama.cpp configurations |
| OS | Ubuntu Server 26.04.1 |
| Data drive | Seagate SkyHawk, 6 TB, HDD, ext4 |
| System SSD | Samsung 990 PRO [MZ-V9P1T0BW] |

**Important note about storage:** The model itself is loaded from the SSD. Using a hard drive may slow down the initial launch, and if lazy loading is used, it may also significantly reduce performance.

## 3. Model Characteristics That Affect Launch Configuration

Qwen4-35B-A3B is a hybrid MoE model. According to Qwen/Hugging Face materials, it has approximately:

- 35 billion main parameters;
- about 3.8 billion active parameters per token;
- about 20.5 billion additional Per-Layer N-gram Embedding (PLE) parameters;
- about 56 billion parameters in total, including PLE;
- a native context length of up to 1,048,576 tokens.

The text backbone repeats a four-layer pattern: three Gated DeltaNet layers and one Qwen Sparse Attention layer. The PLE table is located in the second layer and contains about 20.5 billion parameters; only the required rows of this table are read when processing a token. This explains why the placement of `per_layer_token_embd` deserves special attention.

The available Unsloth UD-IQ3_XXS catalog lists a total size of approximately 28.7 GB. This is a reference value for the base Unsloth build;
### Implications for Memory

The fact that only 3.8 billion parameters are active does not mean that memory for only 3.8 billion parameters is sufficient to run the model. The model must have access to all required weights, including MoE experts and PLE. Therefore, not only VRAM capacity matters, but also system RAM, the mmap/lazy-loading mechanism, and storage speed.

The `--override-tensor per_layer_token_embd=CPU` parameter makes sense for this architecture: it avoids trying to keep the enormous PLE table entirely in video memory. The llama.cpp documentation describes `--override-tensor` as a way to specify a buffer for selected tensors. The `--lazy-mode auto` mode is intended to read large tensors, such as per-layer embeddings, as needed; in the current documentation, it is enabled by default for tensors larger than 4 GB.

## 4. Current Launch Configuration

The user's original command:

```bash
./llama-server \
  -m {model path} \
  --device Vulkan0 \
  --n-gpu-layers 999 \
  --flash-attn on \
  --ctx-size 512000 \
  --batch-size 512 \
  --ubatch-size 128 \
  -np 1 \
  -ctk q4_0 \
  -ctv q4_0 \
  -ot per_layer_token_embd=CPU \
  --jinja \
  --host 0.0.0.0 \
  --port 10810 \
  --tools all \
  --api-key "$LLAMA_API_KEY" \
  --reasoning off
```

The API key and local model path are intentionally not exposed in this document. In published scripts and logs, it is better to use an environment variable containing a long random value. With `--host 0.0.0.0`, the server listens on all network interfaces: access to port 10810 should be restricted to the local network and firewall, and the port should not be exposed directly to the internet.

### 4.1. Flag-by-Flag Analysis

| Parameter | Current value | Assessment |
|---|---:|---|
| `--device` | `Vulkan0` | Keep it if `--list-devices` confirms that it is the required GPU. The Vulkan0 index alone does not indicate whether the device is AMD or NVIDIA. |
| `--n-gpu-layers` | `999` | Keep it if the current launch is stable and there are no VRAM allocation errors. This requests that the maximum possible number of layers be placed in VRAM. If OOM occurs, test `auto` separately. |
| `--flash-attn` | `on` | Keep it if the current Vulkan build actually uses Flash Attention without warnings or fallback. If it is incompatible, test `auto`. |
| `--ctx-size` | `512000` | Suitable for requests with a total context of up to approximately 512K tokens. This is the window limit, not the required size of every prompt. Keep it if long context is genuinely needed. |
| `--batch-size` | `512` | A reasonable starting point for long context and limited memory. Do not change it without a separate test. |
| `--ubatch-size` | `128` | A conservative physical micro-batch. Keep it as the baseline; test 256 only if memory headroom is available. |
| `-np` / `--parallel` | `1` | Correct for one active user/slot and maximum context in a single request. Increasing parallelism will require additional memory. |
| `-ctk` / `-ctv` | `q4_0` | Useful for reducing KV-cache memory usage with long context. Keep it if quality is acceptable and the backend supports this type. |
| `-ot` | `per_layer_token_embd=CPU` | One of the most important flags specifically for Qwen4. It is recommended to keep it. |
| `--jinja` | enabled | Keep it: it is needed for the correct chat template and tool handling. |
| `--tools` | `all` | Keep it if Open WebUI uses function calling/tools. It is not a primary generation-speed optimization. |
| `--reasoning` | `off` | Keep it for a mode without reasoning. This changes response behavior/length, but does not guarantee an increase in computational tokens per second. |

The llama.cpp documentation defines `--ctx-size`, logical `--batch-size`, physical `--ubatch-size`, Flash Attention, the number of GPU layers, and the number of server slots as separate parameters. The values in the table are not interchangeable.

## 5. Results of the Current Launch

Values provided by the user:

| Scenario | Prompt processing (PP) | Generation (TG) |
|---|---:|---:|
| Short input context | 400–500 tok/s | about 40 tok/s |
| Large actual context | 190–200 tok/s | 30–35 tok/s |

Comparing the midpoints of the ranges:

- PP: approximately 450 → 195 tok/s, a decrease of about 57%;
- TG: approximately 40 → 32.5 tok/s, a decrease of about 19%.

These are different stages of model operation:

- **PP (prompt processing / prompt evaluation)** — processing the input text and filling the context;
- **TG (token generation / decode)** — generating new tokens after the input has been processed.

A decrease in PP with a long prompt is expected: the model must process a much larger amount of input data. Qwen4 also has a hybrid architecture with long context, sparse attention, and a large PLE table. The observed values alone do not prove that the GPU is malfunctioning or that a flag is incorrectly configured.

**Important clarification:** `--ctx-size 512000` sets the maximum context capacity. If a request actually uses, for example, 8K tokens, the fact that the limit is set to 512K does not mean that the model processed 512K tokens. To measure the impact of long context, the actual number of prompt tokens and the number of tokens already present in the slot/cache must be recorded.

## 6. Recommended Launch Profile

For the current working profile, it is recommended not to change verified values without measurements. Below is the same set of parameters, with `--lazy-mode auto` made explicit and the API key passed safely through an environment variable.

```bash
export LLAMA_API_KEY='INSERT_A_LONG_RANDOM_KEY'
export MODEL_FILE='INSERT THE FULL PATH TO THE MODEL FILE. IF THE MODEL HAS MULTIPLE SHARDS, SPECIFY THE PATH TO THE FILE CONTAINING 00001 ONLY.'

./llama-server \
  -m $MODEL_FILE \
  --device Vulkan0 \
  --n-gpu-layers 999 \
  --flash-attn on \
  --ctx-size 512000 \
  --batch-size 512 \
  --ubatch-size 128 \
  --parallel 1 \
  --cache-type-k q4_0 \
  --cache-type-v q4_0 \
  --override-tensor per_layer_token_embd=CPU \
  --lazy-mode auto \
  --jinja \
  --host 0.0.0.0 \
  --port 10810 \
  --tools all \
  --api-key "$LLAMA_API_KEY" \
  --reasoning off
```

### Why the Profile Is Almost Unchanged

1. The current 30–40 tokens/s generation speed already shows that the configuration works.
2. `per_layer_token_embd=CPU` matches the large PLE component of Qwen4 and reduces pressure on VRAM.
3. Q4 KV cache saves memory with long sequences.
4. A single slot does not force the available context to be divided among several simultaneous requests.
5. `batch 512 / ubatch 128` is already a measured starting point. Changing both sizes at once would make the results incomparable.

### Profile for Regular Conversations

If actual requests almost never exceed 128–200K tokens, it is worth comparing the same profile with:

```bash
--ctx-size 262144
```

Reducing the context limit frees up memory headroom and makes operation easier. However, it does **not** guarantee faster requests if the actual prompt is the same size and the current configuration is not running out of memory. Keeping 512000 is reasonable when such long context windows are genuinely used.

## 7. What to Test Next — by Priority

Change only one parameter at a time; otherwise, it is impossible to identify the cause of the result.

### Test A. MTP Speculative Decoding — the Most Interesting Candidate for Increasing TG

Qwen4 materials indicate support for MTP speculative decoding in llama.cpp. The Hugging Face example uses:

```bash
--spec-type draft-mtp \
--spec-draft-n-max 3
```

The published example for Apple Silicon M5 and Q4 quantization showed a generation speed increase of about 22%. This is not a prediction for RX 7600 XT/Vulkan: the actual result depends on the backend, quantization, and draft-token acceptance rate.

### Test B. Batch Sizes

Keeping all other parameters unchanged, compare:

| Profile | `--batch-size` | `--ubatch-size` |
|---|---:|---:|
| Current baseline | 512 | 128 |
| Test 1 | 1024 | 128 |
| Test 2 | 1024 | 256 |

Focus primarily on PP and peak memory usage. If memory allocation errors occur or stability decreases, return to 512/128. There is no basis for claiming in advance that a larger batch will necessarily provide a speed increase with this Vulkan build.

### Test C. Number of CPU Threads on the Server

For the Xeon E5-2690 v3 (12 cores / 24 threads), you can test, for example:

```bash
--threads 12 --threads-batch 12
```

and separately:

```bash
--threads 12 --threads-batch 24
```

Compare these with the current automatic thread selection. `--threads` affects generation, while `--threads-batch` affects batch/prompt processing. With active GPU offload, increasing the number of CPU threads is not guaranteed to speed up TG; it is especially important not to change them together with batch and offload settings.

### Test D. GPU Layer Placement

If 999 layers are placed stably and the server does not encounter OOM, keep 999. If there are memory allocation problems, compare it with `--n-gpu-layers auto`. The official llama.cpp documentation allows `auto`, `all`, and an exact number; `--list-devices` helps verify the actual backend device names.

Do not change GPU layer placement, KV-cache type, and batch size simultaneously: such a test will reveal nothing about the contribution of each parameter.

## 8. Repeatable Benchmark Plan

For an objective evaluation, five actual input-context sizes are sufficient: 4K, 32K, 128K, 256K, and 512K tokens. If 512K is unavailable due to memory constraints, record the largest size that remains stable.

For each size:

1. Run one warm-up request, which is not included in the results.
2. Perform three identical runs with the same text and the same number of input and output tokens.
3. Record PP tok/s and TG tok/s separately.
4. Record peak VRAM, RAM, swap, GPU/CPU load, temperature, and clock speeds.
5. Note whether the run used a cold or warmed filesystem cache.
6. Compare the median of the three runs, not the best result.

The llama.cpp logs should preserve the actual `prompt_n`, `cache_n`, `predicted_n`, and speed values. The server API also returns token-usage counters and performance timings in the corresponding response fields. PP results from different requests must not be compared if they have different input lengths or different numbers of tokens coming from the cache.

## 9. Connection to the Russian-Language Sampler Study

The previous study documented the following successful profile for Russian text:

| Parameter | Value |
|---|---:|
| Temperature | `0.4` |
| Top K | `40` |
| Top P | `0.90` |
| Min P | `0.05` |
| Repeat Penalty | `1.05` |
| Repeat Last N | `64` |
| Typical P | `1.0` |
| Frequency / Presence Penalty | `0.0 / 0.0` |
| XTC / DRY | `0.0 / 0.0` |

This profile concerns sampling, not weight placement or the computational speed of `llama-server`. It can be kept as a separate generation profile in Open WebUI. It must not be credited with increasing PP or TG without a separate test.

## 10. Final Recommendations

**Keep as the baseline:** `Vulkan0`, `--n-gpu-layers 999` when VRAM allocation is stable, `--flash-attn on`, `--batch-size 512`, `--ubatch-size 128`, `--parallel 1`, Q4 KV cache, and `per_layer_token_embd=CPU`.

**Test first:** MTP, if a sidecar is available; the impact of HDD versus SSD on long context; then batch sizes and CPU threads.

**Do not change without a reason:** 512000 context. This is a large but acceptable limit for a model with a claimed 1M context. For everyday conversations, 262144 can be compared, but reducing the limit does not necessarily increase the speed of a prompt with the same actual length.

**Result assessment:** 30–35 tokens/s with a large context and about 40 tokens/s with a short context is already a good practical result for running a large UD-IQ3_XXS model locally with GPU/CPU splitting. The most promising next optimization is not randomly increasing all batch parameters, but testing MTP and eliminating any potential disk I/O bottleneck.

---

## Sources

1. Previous user research: [Sampler tuning for more stable Russian text generation in Qwen 4 35B-A3B](https://github.com/ericnorthwest/local-ai-lab-notes/blob/main/ru/2026-12-07/qwen-sampler-russian-stability.md).
2. Hugging Face, [Welcome Qwen 4: Cutting-edge intelligence on-device](https://huggingface.co/blog/qwen4) — Qwen4 architecture, 20.5B PLE, native 1M context, and an MTP example for llama.cpp (published December 4, 2026).
3. Qwen, [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) — model architecture and parameters.
4. Unsloth, [Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) — quantization variants; UD-IQ3_XXS is approximately 28.7 GB.
5. ggml-org, [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) — description of `--ctx-size`, `--batch-size`, `--ubatch-size`, `--flash-attn`, cache types, `--override-tensor`, `--lazy-mode`, GPU layers, server slots, CPU threads, and speculative decoding.
