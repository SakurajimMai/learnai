---
layout: default
title: "Deploying the Same LLM on Three Colab GPUs: A Measured Comparison"
description: "Qwen4-35B measured on Colab G4, A100 and L4, plus a 10 Dec follow-up re-test on the same G4 with the Infernix engine and a pelican SVG test."
article: true
date: 2026-12-08
last_modified_at: 2026-12-10
tags: [colab, gpu, llama-cpp, gguf, benchmark]
topic: Model deployment benchmark
---

Other languages: [简体中文](../zh-Hans/colab-three-gpu-llm-deployment.md) · [繁體中文](../zh-Hant/colab-three-gpu-llm-deployment.md) · [日本語](../ja/colab-three-gpu-llm-deployment.md)

# Deploying the Same LLM on Three Colab GPUs: A Measured Comparison

**Abstract**: This article records the deployment of a single model, Qwen4-35B-A3B-Uncensored (GGUF), on three Google Colab GPU tiers — G4, A100 and L4 — on 7–8 December 2026. All three machines ran the same llama.cpp server with an identical 256K context setting; the only systematic difference was the quantization tier that VRAM forced on each: Q6_K on the G4, IQ3_S on the A100 and IQ2_XS on the L4. Measured generation speeds were 172, 84 and 61 tok/s respectively, yet cost efficiency per compute unit was highest on the L4. By re-test time the A100 and L4 sessions had vanished, so only the G4 completed the follow-up tests — time to first token, a 20.8K-token retrieval test, three-way concurrency and the pelican SVG test — the last of which exposed how this model's reasoning chain can consume the entire output budget. A follow-up measurement on 10 December re-ran the same G4 with the Infernix engine and an NVFP4 variant: single-stream speed rose to 248.3 tok/s, eight-way aggregate throughput reached 585.2 tok/s and the pelican test succeeded in one attempt, while single-stream cost efficiency remained below the L4 (Section 6).

**Keywords**: Colab; GPU; llama.cpp; GGUF quantization; inference deployment; pelican test

> Deployment dates: 2026-12-07 to 2026-12-08 | Deployed by: Brooks | Toolchain: Google Colab CLI + llama.cpp (`llama-server`) + Cloudflare quick tunnel; follow-up re-test 2026-12-10 with the Colab-qwen4-35b-a3b launcher + Infernix

---

## 1. Introduction: one model, three memory sizes, three fates

Deploying the same large language model on three different GPUs looks like a simple hardware swap, but VRAM size makes the most important decision in advance: **which quantization tier fits**. That tier simultaneously caps generation speed, output fidelity and long-context headroom, so a "three-GPU comparison" is really a comparison of the whole chain from VRAM to quantization to speed, quality and cost.

The model used here is AtomicChat's Qwen4-35B-A3B-Uncensored GGUF series, a refusal-edited release of a 35B-class multimodal MoE model. The publisher offers quantization files from 23 GB to 60 GB and reports, for each tier, a top-1 agreement rate against the BF16 original<sup><a href="#ref-1">[1]</a></sup>. All three deployments used llama.cpp's `llama-server`<sup><a href="#ref-2">[2]</a></sup> exposing an OpenAI-compatible API.

Beyond speed and cost, this article also runs the community's informal "pelican test": asking a text-only model to write SVG code drawing a pelican riding a bicycle. Simon Willison has used this prompt for years as an at-a-glance model comparison, because whether the drawing works is immediately visible<sup><a href="#ref-3">[3]</a></sup>.

## 2. Experimental setup

The three configurations are listed in Table 1. Everything except the quantization tier and KV-cache precision was deliberately held constant: the same server revision (llama.cpp revision `72a780e6`, as specified in the model card), full GPU offload, FlashAttention, a 262,144-token (256K) context, the Jinja chat template, the F16 multimodal projector, and public access through a Cloudflare quick tunnel protected by an API key.

<p class="table-caption">Table 1 Configuration of the three deployments (measured by the author and account records; top-1 agreement is official data)</p>

| Parameter | G4 | A100 | L4 |
|---|---|---|---|
| GPU | RTX PRO 6000 Blackwell 96 GB | A100-SXM4 40 GB | L4 24 GB |
| VRAM (measured) | 97,887 MiB | 40,441 MiB | 23,034 MiB |
| Quantization tier | AD-Q6_K | AD-IQ3_S | AD-IQ2_XS |
| Model file size | 54.14 GB (2 shards) | 31.09 GB | 24.23 GB |
| Official top-1 agreement<sup><a href="#ref-1">[1]</a></sup> | 89.706% | 86.548% | 79.756% |
| Context | 262,144 | 262,144 | 262,144 |
| KV cache | FP16 (no quantization) | q8_0 quantized | q8_0 quantized |
| Service VRAM usage | approx. 39.1 GB | approx. 35 GB | approx. 17.0 GB |
| Rate (compute units/hour) | 12.35 | 9.59 | 2.73 |

The tier choice followed one rule — the highest tier that fits. The G4's 96 GB holds Q6_K with roughly 40 GB to spare, so its KV cache needs no quantization. The A100's 40 GB fits IQ3_S (31.09 GB) with only about 8 GB left, so the KV cache must be quantized to fit 256K. The L4's 24 GB is smaller than most tier files, so IQ2_XS was the only option, relying on lazy loading of its PLE tables to achieve full offload.

Cost efficiency is defined by Equation (1): tokens generated per hour divided by the hourly rate.

<div class="eq"><span class="eq-math">&#92;[ E = &#92;frac{v &#92;times 3600}{p} &#92;]</span><span class="eq-num">(1)</span></div>

Here <span>&#92;(v&#92;)</span> is the measured generation speed (tok/s), <span>&#92;(p&#92;)</span> is the rate (compute units/hour), and <span>&#92;(E&#92;)</span> is in tokens per compute unit. Equation (1) counts generation only, not prompt processing, and is the single accounting convention used throughout this article.

Retest method: the 8 December retests ran inside the G4 virtual machine against the server's local address, eliminating Cloudflare tunnel jitter; temperature was 0 throughout. One fact must be stated up front: by retest time, the A100 and L4 Colab sessions no longer existed (see Section 5), so the follow-up tests in Sections 3.2 to 3.4 were completed by the G4 alone — itself a measured footnote on the ephemerality of Colab sessions.

## 3. Experiments and data

### 3.1 Generation speed and cost efficiency

Figure 1 shows the generation speed of each deployment on its deployment day (measured by the author, from each `llama-server` log and streaming tests).

<figure>
  <img src="../assets/fig-gpu-speed-en.svg" alt="Bar chart of measured generation speed on three GPUs: G4 172 tok/s, A100 84 tok/s, L4 61 tok/s" width="660" height="300" decoding="async">
  <figcaption>Figure 1 Measured generation speed of the three deployments. Source: measured by the author (llama.cpp server logs and streaming tests, 2026-12-07 to 2026-12-08); the G4 streaming retest gave 165.9 tok/s, consistent with the logged 172 tok/s shown here.</figcaption>
</figure>

Figure 2 shows cost efficiency as defined by Equation (1); the full derived values are listed in Table 2.

<figure>
  <img src="../assets/fig-gpu-cost-en.svg" alt="Bar chart of cost efficiency on three GPUs: L4 about 80400 tokens per compute unit, G4 about 50100, A100 about 31500" width="660" height="300" loading="lazy" decoding="async">
  <figcaption>Figure 2 Cost efficiency of the three deployments (tokens generated per hour divided by hourly rate). Source: measured speeds and account rate records, computed with Equation (1); values are rounded.</figcaption>
</figure>

<p class="table-caption">Table 2 Speed, rate and cost efficiency (measured by the author; the last two columns are derived with Equation (1))</p>

| GPU | Generation speed (tok/s) | Rate (units/hour) | Tokens per hour | Cost efficiency (tokens/unit) |
|---|---|---|---|---|
| G4 | 172 | 12.35 | 619,200 | approx. 50,100 |
| A100 | 84 | 9.59 | 302,400 | approx. 31,500 |
| L4 | 61 | 2.73 | 219,600 | approx. 80,400 |

The headline: **the G4 wins on absolute speed, the L4 wins on output per unit cost, and the A100 wins on neither**. The L4's 61 tok/s is already far beyond human reading speed, while its rate is only 22% of the G4's.

### 3.2 G4 retest: first token, long context and concurrency

The four G4 retest results are listed in Table 3.

<p class="table-caption">Table 3 G4 retest results (measured by the author, 2026-12-08, local connection inside the VM, temperature 0)</p>

| Test | Conditions | Result |
|---|---|---|
| Time to first token | Short prompt, streaming | 0.076 s |
| Streaming generation speed | 180 tokens generated | 165.9 tok/s |
| Long-context retrieval | 20,814-token prompt, code `PELICAN-7391` embedded mid-text | Correct code returned in 2.67 s; reasoning only 25 characters |
| Three-way concurrency | 3 simultaneous requests, 300-token cap each, thinking off | All finished within 2.68–2.96 s; 839 tokens total, aggregate throughput 283.6 tok/s |

Two caveats. First, the long-context filler text was highly repetitive, so its prompt-processing speed does not transfer directly to natural text; still, after reading 20.8K tokens in full, the embedded code was located exactly, showing that attention-based retrieval at this scale is reliable under the 256K configuration. Second, under concurrency the per-stream speed dropped from about 166 tok/s to about 100 tok/s per stream, but aggregate throughput rose to 283.6 tok/s, about 1.7 times the single-stream rate — the server's default multi-slot scheduling is genuinely parallel, not serialized queueing in disguise. During the retest window, the server log also recorded three external concurrent requests holding 135–155 tok/s per slot (uncontrolled observation, from the log).

### 3.3 Quality spot checks: arithmetic passed, translation truncated by reasoning

Of three small checks, two passed: `17+25*3-8` was answered 84, correctly; the classic bat-and-ball problem was answered $0.05, correctly. The translation check (English into French, German and Japanese, one line each), however, spent most of its 300-token budget on the reasoning chain (1,073 reasoning characters) and was cut off mid-German, never completing. This pattern recurs in extreme form in the pelican test: **this model's reasoning chain has uncontrolled length, so `max_tokens` must be budgeted for reasoning plus final output together**.

### 3.4 The pelican test: four attempts, two failure modes, one success

The pelican prompt was "Generate an SVG of a pelican riding a bicycle. Output ONLY the SVG code, no explanation, no markdown fences." The four attempts are recorded in Table 4.

<p class="table-caption">Table 4 Four pelican test attempts on the G4 (Q6_K) (measured by the author, temperature 0)</p>

| Attempt | Thinking | max_tokens | Time | Reasoning chars | Content chars | Outcome |
|---|---|---|---|---|---|---|
| 1 | On | 1,500 | 8.80 s | 3,794 | 0 | Budget consumed by reasoning; zero output |
| 2 | On | 6,000 | 34.74 s | 12,724 | 0 | Reasoning still unfinished; zero output |
| 3 | Off | 3,000 | 17.38 s | 0 | 5,910 | SVG truncated mid-beak; not closed |
| 4 | Off | 6,000 | 23.31 s | 0 | 7,575 | Complete, closed SVG; ended naturally at 3,826 tokens |

The product of attempt 4 is shown in Figure 3.

<figure>
  <img src="../assets/pelican-g4-q6k.svg" alt="Rendered pelican-riding-a-bicycle SVG generated by the Q6_K model on the G4: the pelican's pouch holds a fish, one wing reaches the handlebar, and its legs rest on the pedals" width="500" height="500" loading="lazy" decoding="async">
  <figcaption>Figure 3 The finished pelican test output (G4, Q6_K, thinking off; generated in this study, original SVG unmodified). Qualitative assessment (visual inspection): the pelican's long beak and pouch, and the bicycle's spoked wheels, frame, chain and pedals are all present and plausibly placed; one wing reaches the handlebar and both legs rest on the pedals, so the riding posture holds together; the pouch even contains a fish, a reasonable detail beyond the prompt.</figcaption>
</figure>

The real information in the pelican test is not the drawing but the first three failures: **with thinking enabled, this model falls into non-converging reasoning on a task like "draw an SVG", which demands long spatial planning, and 6,000 tokens still do not reach the answer**; with thinking disabled, the drawing succeeds in one pass. This has the same root cause as the truncated translation in Section 3.3.

### 3.5 Repetition on the L4: a low-tier quantization failure mode

In actual use, the L4 deployment (IQ2_XS) produced heavy repetition: the same sentence or paragraph recurred within a single generation, in bad cases filling most of the output (the author's usage observation, 2026-12-08; qualitative, with no controlled counting). Per the author's report, the phenomenon was concentrated on the L4 deployment.

Mechanistically, this matches IQ2_XS's distributional distortion: its official mean KL is 0.337590, about 3.6 times that of Q6_K (0.094990), and its top-1 agreement is only 79.756%<sup><a href="#ref-1">[1]</a></sup>. Autoregressive generation amplifies such distortion — once a phrase happens to repeat, its presence in the context raises its own conditional probability, while low-bit quantization compresses the logit gaps between candidates, so the model locks into a repetition loop more easily. The default sampling path of all three deployments also had no repetition penalty engaged (llama-server's `repeat_penalty` defaults to 1.0, and client-side frequency/presence penalties default to 0), leaving no external force to break the loop. Note that this mechanism is an analytical inference from the official distortion data and from how generation works, not the result of a controlled experiment.

Mitigation has two layers. Parameters (client-side settings): a frequency_penalty of 0.3–0.5, or a `repeat_penalty` of 1.08–1.12 (choose one; avoid stacking them); temperature 0.7–0.85 and top_p 0.9–0.95, avoiding greedy decoding; and thinking off for long tasks. Structural: a 35B model in 24 GB of VRAM can only run at roughly 2-bit quantization, and repetition cannot be eliminated at that tier — for text quality on an L4, run a smaller model at the Q4/Q5 tier instead, or hand long-form generation to the G4.

## 4. Results and discussion

Table 5 summarizes the six dimensions: deployment ceiling, single-stream experience, long-context capability, concurrent throughput, output quality and cost efficiency. Speeds, rates and agreement rates in the table are measured or official data; the scores are a qualitative assessment by the author based on that data, not measured metrics.

<p class="table-caption">Table 5 Six-dimension summary (scores are a qualitative assessment out of 10; all other values are measured or official data)</p>

| Dimension | G4 | A100 | L4 | Basis |
|---|---|---|---|---|
| Deployment ceiling | 10 | 6 | 4 | Fittable quantization tier and VRAM headroom (Table 1) |
| Single-stream experience | 9.5 | 7.5 | 6.5 | 172 / 84 / 61 tok/s; G4 TTFT 0.076 s |
| Long-context capability | 9.5 | 6.5 | 5.5 | KV precision and headroom; G4 passed the 20.8K retrieval test |
| Concurrent throughput | 8 | 5 | 3.5 | G4 measured at 283.6 tok/s aggregate over 3 streams; the other two extrapolated from VRAM and speed (qualitative assessment) |
| Output quality | 9 | 8 | 6.5 | Official top-1 agreement 89.706% / 86.548% / 79.756%<sup><a href="#ref-1">[1]</a></sup> |
| Cost efficiency | 7 | 4.5 | 10 | Approx. 50,100 / 31,500 / 80,400 tokens per unit (Table 2) |

Three discussion points. First, **the quantization gap is the entire quality gap**: all three machines ran the same model; a GPU does not change the output distribution — the VRAM-forced quantization tier does. Second, **the A100's position in this comparison is the most awkward**: the G4 beats it on both speed and quality, while its cost efficiency is the worst of the three; its only viable scenario is as a fallback when the G4 has no capacity — which is, in fact, how it came to be provisioned in this study. Third, **concurrency rewrites the G4's economics**: if the service serves more than one user, multi-slot aggregate throughput makes its effective cost efficiency markedly better than the single-stream accounting of Equation (1), which is what its concurrency score in Table 5 reflects.

## 5. Pitfalls

- **Sessions disappear silently**: at retest time the A100 and L4 sessions no longer existed, their tunnels died with them, and the public URLs returned 403. With all three running, the combined rate was 24.67 units/hour, so machines must be stopped as soon as a task ends; and anything that needs testing must be tested in one pass while the session lives.
- **Port 8080 is taken by Colab itself**: `llama-server` failed to bind to 8080 on all three machines; port 8000 worked.
- **The public tunnel is blocked from data-center IPs**: connecting to the tunnel URL from another cloud host returned a Cloudflare 403 "Your request was blocked", which at first looked like a service failure; connecting locally inside the VM worked normally. All benchmark data should be collected inside the VM.
- **The reasoning chain eats the output budget**: see Sections 3.3 and 3.4. For this model, any task requiring long code or long prose should either disable thinking or raise `max_tokens` several-fold.
- **G4 capacity has to be won**: the first G4 request stalled, a later one returned 503 (no capacity), and the machine was finally obtained through a scheduled retry running once a minute; the A100 and L4 both succeeded on the first attempt. If the G4 is the main machine, allocation time is part of the deployment cost.

## 6. Follow-up: the same G4, a different engine (2026-12-10)

On 10 December the author obtained a G4 again and deployed a Qwen4-35B model of the same class using the default configuration of the community launcher Colab-qwen4-35b-a3b<sup><a href="#ref-4">[4]</a></sup>, then ran a benchmark round inside the VM against the local address at temperature 0, using the same methodology as Section 3. This section records that follow-up measurement and puts it in one table with the three earlier deployments. First, the cost of obtaining the card: three rounds of scheduled retries across 9–10 December, 30 attempts in total, succeeded only on the sixth attempt of the third round; the first 29 attempts all returned capacity-related HTTP 503 with no charge — the Section 5 warning that a G4 must be fought for stretched to a two-day scale this time.

### 6.1 Setup and confounders

The differences from the earlier G4 deployment must be stated before any numbers, or the speed comparison below will be misread as a pure engine comparison:

- **Different model variant**: the earlier deployment was AtomicChat's Qwen4-35B-A3B-Uncensored GGUF (Q6_K); this one is the launcher default `yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix` (NVFP4 weights; the server's `/v1/models` reports a file size of about 22.4 GB), with a Loop depth adapter at T=3.
- **Different engine**: llama.cpp before, Infernix now, with DFlash2 speculative decoding and INT8 KV cache enabled by default. In the long-generation test the server reported 575 of 1,158 draft tokens accepted (about 49.7%, from the server timings measured here); speculative decoding is one source of the speed gain, but its isolated contribution cannot be separated from this round of data.
- **Thinking is forced on**: the launcher's reverse proxy maps thinking-off requests to a low thinking level, so every request in this round carried a reasoning segment; the thinking-off condition of the earlier re-test cannot be reproduced.
- **Different context**: 1,048,576 (1M) configured here versus 262,144 (256K) on the three earlier deployments; measured VRAM use was 92,133 / 97,887 MiB (`nvidia-smi`, measured here).

This section therefore compares deployment recipes on the same card, not engines under controlled conditions.

### 6.2 Measured results

The results of this round are given in Table 6.

<p class="table-caption">Table 6 Follow-up results for G4 + Infernix (measured here, 2026-12-10, in-VM direct connection, temperature 0)</p>

| Item | Condition | Result |
|---|---|---|
| Time to first token | Short prompt, streaming, 3 runs | First chunk 0.057 / 0.021 / 0.021 s (median 0.021 s); first content character median 0.397 s (reasoning segment first) |
| Streaming generation speed | 180 tokens generated, 3 runs | 246.3 / 248.3 / 248.8 tok/s (median 248.3 tok/s; including 86 reasoning tokens) |
| Long generation | 1,024-token cap | Full 1,024 tokens in 4.06 s, 252.2 tok/s overall (255.8 tok/s in server timings) |
| Long-context retrieval | 21,683-token prompt, code `ORCHID-4827` buried mid-text | Answered correctly in 1.54 s; reasoning only 11 characters; server prompt processing 14,632 tok/s |
| Long-context retrieval (128K class) | 128,863-token prompt, code `FALCON-9153` buried mid-text | Answered correctly in 8.50 s (8,192 tokens served from cache) |
| Three-way concurrency | 3 simultaneous requests, 300-token cap each | 2.17 s wall clock, 900 tokens total, 414.9 tok/s aggregate |
| Eight-way concurrency | 8 simultaneous requests, 300-token cap each | 4.10 s wall clock, 2,400 tokens total, 585.2 tok/s aggregate |

Three notes. First, the two TTFT definitions must be kept apart: the 0.021 s first chunk is comparable to, and faster than, the earlier G4's 0.076 s; but because thinking is forced on, the user sees content at 0.397 s, which is the perceived time to first token. Second, the filler text in both retrieval tests is highly repetitive, so prompt-processing speed does not extrapolate to natural text; the 128K-class test also had 8,192 tokens hit the previous round's cached prefix. What they establish is that attention retrieval is reliable at this scale and that the 1M configuration works at least at the 128K scale; the full 1M was not tested. Third, every concurrency request generated the full 300 tokens and was truncated by the cap, so aggregate throughput is completed tokens divided by wall-clock time; the eight-way aggregate of 585.2 tok/s is about 2.4 times the single-stream median speed.

The quality items match the earlier article: `17+25*3-8` answered 84, correct (15 reasoning tokens); the bat-and-ball problem answered $0.05, correct (51 reasoning tokens); the French, German and Japanese translations completed in full within the 300-token cap (83 tokens total, 44 reasoning), with no repeat of the earlier truncation. A vision check also passed: sent a synthetic image of a red square on a blue background, the model correctly identified the red square and the red and blue colors (0.33 s, measured here).

The pelican test used exactly the prompt from Section 3.4 and was run once: `max_tokens` 6,000, natural stop after 3.74 s and 1,752 tokens, of which reasoning was only 17 tokens (78 characters) and content 3,298 characters of complete, closed SVG. The result is shown in Figure 4.

<figure>
  <img src="../assets/pelican-g4-infernix.svg" alt="Pelican riding a bicycle SVG generated by the Infernix deployment on the G4: white pelican with orange beak and pouch, wing reaching to the handlebar, orange legs on the pedals, red bicycle with spoked wheels" width="400" height="300" loading="lazy" decoding="async">
  <figcaption>Figure 4 Pelican test result (G4, Infernix, forced low-level thinking, generated here, original SVG unmodified). Qualitative assessment (visual inspection): the pelican's beak, pouch, wing and legs are sensibly placed, the wing reaches the handlebar and the legs land on the pedals; both spoked wheels and the red frame are complete, and the riding posture holds together.</figcaption>
</figure>

The starkest contrast with Section 3.4 is reasoning length: with thinking on, the earlier deployment burned all 6,000 tokens on reasoning and produced zero output; here, under forced low-level thinking, reasoning was 17 tokens and the drawing succeeded in one attempt. As Section 6.1 notes, the model variant, Loop adapter and thinking level all differ, so this cannot be attributed to any single factor; the only warranted conclusion is that **under this deployment recipe, the reasoning chain no longer consumed the output budget**, and neither of the two earlier failure points — the translation item and the pelican item — recurred.

### 6.3 Side-by-side with the three earlier deployments

Table 7 puts this round next to the three earlier deployments.

<p class="table-caption">Table 7 This round's G4 + Infernix versus the three earlier deployments (measured here; cost efficiency derived via Equation (1))</p>

| Metric | G4 + Infernix (this round) | G4 + Q6_K | A100 + IQ3_S | L4 + IQ2_XS |
|---|---|---|---|---|
| Single-stream generation speed | 248.3 tok/s (streaming median) | 172 tok/s | 84 tok/s | 61 tok/s |
| TTFT | 0.021 s (first chunk) / 0.397 s (first content) | 0.076 s | Not measured | Not measured |
| ~21K retrieval | 1.54 s (21,683 tokens) | 2.67 s (20,814 tokens) | Not measured | Not measured |
| Three-way aggregate | 414.9 tok/s | 283.6 tok/s | Not measured | Not measured |
| Configured context | 1,048,576 | 262,144 | 262,144 | 262,144 |
| Rate (units/hour) | 12.35 | 12.35 | 9.59 | 2.73 |
| Single-stream cost efficiency | ~72,400 tokens/unit | ~50,100 | ~31,500 | ~80,400 |

Three conclusions follow. First, on the same G4 the new recipe raised single-stream speed from 172 to 248.3 tok/s (about 1.44×, derived), three-way aggregate from 283.6 to 414.9 tok/s (about 1.46×, derived), and shortened retrieval time. Second, single-stream cost efficiency rose from about 50,100 to about 72,400 tokens/unit but remains below the L4's about 80,400 — the single-user, single-stream cost ledger is unchanged; folding in the eight-way aggregate gives about 170,600 tokens/unit (derived), but that is a multi-user figure and not directly comparable to the single-stream definition in Equation (1), only evidence that the card's economics must be reckoned differently under concurrency. Third, what this round did not measure must be stated: the full 1M context, prompt-processing speed on natural long text, and the real external experience of the public tunnel — access to the tunnel from this cloud host is still blocked by Cloudflare with HTTP 403 (the same phenomenon as in Section 5), so every number in this round comes from the in-VM direct connection and the tunnel endpoint was not externally verified.

## 7. Conclusion

For the same model on three Colab GPUs, the right choice depends on how the service is used. For a single daily user, pick the L4: 61 tok/s is ample and its cost efficiency is the highest, at the price of the lowest quantization fidelity and the repetition observed in actual use (Section 3.5). For speed, quality, long-context stability and concurrency, pick the G4: it leads on five of the six dimensions and is second on cost efficiency. The A100 is a fallback for when the G4 has no capacity. Two lessons matter more than the choice itself. First, fix the quantization tier from VRAM before deploying: once the tier is fixed, the ceilings for speed and quality are fixed with it. Second, on long-output tasks this model's reasoning chain can consume the entire token budget — the pelican test proved it with two consecutive zero-output attempts — so either disable thinking, or budget generously. There is no third option.

The 10 December follow-up (Section 6) adds one point: on the same G4, the Infernix recipe substantially raised speed and concurrency and the reasoning chain no longer consumed the budget, yet single-stream cost efficiency still trails the L4, and obtaining the card itself took 30 attempts over two days. The card-choice conclusion stands; recipe choice gains a variable — the engine and model-variant combination can rewrite a card's speed ceiling, but it cannot rewrite its rate.

## References / Notes

<p class="ref-item" id="ref-1">1. AtomicChat. <em>Qwen4-35B-A3B-Uncensored-GGUF model card (file sizes and top-1 agreement table for all quantization tiers)</em>. Hugging Face. <a href="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF">https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF</a> (accessed 2026-12-08)</p>

<p class="ref-item" id="ref-2">2. ggml-org. <em>llama.cpp: LLM inference in C/C++</em>. GitHub. <a href="https://github.com/ggml-org/llama.cpp">https://github.com/ggml-org/llama.cpp</a> (accessed 2026-12-08)</p>

<p class="ref-item" id="ref-3">3. Sergio Paniego. <em>Can you train a model on Simon Willison's deeply unscientific pelican benchmark?</em> Hugging Face Blog. <a href="https://huggingface.co/blog/sergiopaniego/pelican-env-openenv">https://huggingface.co/blog/sergiopaniego/pelican-env-openenv</a> (accessed 2026-12-08)</p>

<p class="ref-item" id="ref-4">4. luodaoyi. <em>Colab-qwen4-35b-a3b (Qwen4-35B-A3B Colab G4 launcher)</em>. GitHub. <a href="https://github.com/luodaoyi/Colab-qwen4-35b-a3b">https://github.com/luodaoyi/Colab-qwen4-35b-a3b</a> (accessed 2026-12-10)</p>
