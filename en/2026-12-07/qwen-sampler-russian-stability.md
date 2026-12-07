# Sampler settings for more stable Russian text generation with Qwen 4 35B-A3B

**Date:** December 7, 2026  
**Material type:** practical observation  
**Status:** preliminary result; no formal comparative test has been completed

## What was tested

A local Qwen 4 35B-A3B model was run with `llama.cpp` and accessed through Open WebUI. The model used a very compact 3-bit quantization from the UD-IQ-XXS family.

With the original configuration, Russian-language generation would occasionally contain misspelled words or incorrect endings. Chinese characters also appeared in the middle of otherwise normal Russian sentences. The output was inconsistent: one passage could look fine, while the next might suddenly contain foreign characters or unnatural character combinations.

The goal was to find sampler settings that made generation more restrained and reduced these interruptions in Russian text.

## Test configuration

| Component | Value |
|---|---|
| Model | Qwen 4 35B-A3B (name as reported by the user; exact model revision was not recorded) |
| Quantization | 3-bit, UD-IQ-XXS |
| Format and runtime | GGUF, `llama.cpp` |
| Interface | Open WebUI |
| Connection | OpenAI-compatible API |
| Test language | Russian |

The exact `llama.cpp` and Open WebUI versions, GGUF filename, context settings, and hardware configuration were not recorded at the time of the test.

## Sampler settings

The following profile was used:

| Parameter | Value |
|---|---:|
| Temperature | `0.4` |
| Top K | `40` |
| Top P | `0.90` |
| Min P | `0.05` |
| Typical P | `1.0` |
| Repeat Penalty | `1.05` |
| Repeat Last N | `64` |
| Frequency Penalty | `0.0` |
| Presence Penalty | `0.0` |
| XTC Probability | `0.0` |
| DRY Multiplier | `0.0` |

The values were configured in Open WebUI's generation controls. Whether every individual parameter is actually applied depends on the API fields supported by the installed version and the `llama.cpp` build.

## Observed result

After changing the sampler settings, the user reported a clear improvement: Russian text became noticeably more reliable, and the original issues appeared much less often.

This is a useful hands-on observation, but it is not yet a controlled benchmark. The original values of every sampler parameter were not recorded, and there was no fixed test set, controlled random seed, or defined number of repeated runs. We therefore cannot confidently attribute the improvement to one specific parameter or assume that the same profile will work equally well with every Qwen build.

## Why the profile may have helped

A sampler controls how the next token is selected from the model's probability distribution.

- **Temperature 0.4** makes token selection less random and usually reduces variation between possible continuations.
- **Top K 40** limits the candidate pool to the most likely tokens.
- **Top P 0.90** removes the low-probability tail while retaining the most likely group of candidates.
- **Min P 0.05** filters out candidates whose probability is very low relative to the most likely token.
- **Repeat Penalty 1.05** applies a mild penalty to tokens that have already appeared within the configured context window.
- **Typical P 1.0**, zero Frequency Penalty and Presence Penalty, and disabled XTC and DRY do not add further restrictions through those mechanisms.

Taken together, these settings produce a more conservative sampling profile. However, a single observation cannot tell us which filter made the biggest difference. Sampling also does not repair the model weights or add knowledge and reasoning ability.

## Conclusion

The profile built around Temperature 0.4, Top K 40, Top P 0.90, and Min P 0.05 proved to be a useful starting point for Russian-language conversations with this local Qwen 4 35B-A3B model using 3-bit UD-IQ-XXS quantization. The user reported a noticeable improvement in Russian text after applying it.

For now, this is a configuration that worked well in one setup, not a universal optimum. A repeatable comparison using identical prompts, along with exact model and software version details, is needed before treating the result as confirmed.

## Details to record in a follow-up test

1. The full GGUF filename and quantization source.
2. The `llama.cpp` build or commit and the Open WebUI version.
3. The exact prompts that exposed the improvement.
4. Results from several runs before and after the sampler change.
5. The original sampler settings, so the comparison has a reliable baseline.

---

*This document records the user's actual observation. Technical details that were not provided have deliberately been left unspecified rather than filled in with guesses.*
