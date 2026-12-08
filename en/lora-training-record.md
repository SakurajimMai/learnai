---
layout: default
title: "LoRA Training Record"
description: "A full record of three LoRA training runs on Colab G4 (2026-12-07): a photorealistic character LoRA on MOSS-Image and two anime character LoRAs on Anima — principles, parameters, validation results, and pitfalls."
article: true
author: Brooks
redirect_from:
  - /en/moss-image-lora-training.html
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: Image Generation
---

# LoRA Training Record

<div class="abstract-box">
  <p><strong>Abstract:</strong> This article documents three LoRA training runs completed on a Google Colab G4 instance on 7 December 2026: one photoreal-leaning character LoRA trained on the MOSS-Image base, and two anime character LoRAs trained concurrently on the Anima base. All three runs used rank 32, datasets of 196–238 images, 1,960–2,380 total steps, and wall-clock durations of roughly 24.4–33.0 minutes, yielding weights of roughly 102–155 MB. Validation shows that which checkpoint epoch performs best depends primarily on the learning rate: at 1e-4, the earliest sampled checkpoint (epoch-1, after Epoch 2) performed best and anatomical quality degraded steadily thereafter, whereas at 2e-5 the final checkpoint (epoch-4, after Epoch 5) performed best. At strength 1.0, character LoRAs also systematically rewrite clothing and environment constraints in the prompt. These findings indicate that for small-dataset character customization, LoRA achieves reversible, distributable adaptation at roughly one percent of the base model's storage footprint.</p>
  <p><strong>Keywords:</strong> LoRA; diffusion models; MOSS-Image; Anima; fine-tuning</p>
</div>

## 1. LoRA Principles, Roles, and Positioning

### 1.1 Fundamental principle: freeze base weights, learn a low-rank delta

LoRA (Low-Rank Adaptation) was proposed by Hu et al. in 2021 <sup><a href="#ref-1">[1]</a></sup>. Full fine-tuning updates every weight of a large model, incurring high training cost and producing a full-sized checkpoint for every derivative variant. LoRA builds on a structural observation: **the weight update <span>&#92;(&#92;Delta W&#92;)</span> required to adapt to a downstream task is itself low-rank** and can be approximated by the product of two small matrices:

- The original base weights <span>&#92;(W&#92;)</span> remain **frozen** and receive no gradient updates
- A parallel low-rank branch <span>&#92;(&#92;Delta W = BA&#92;)</span> is attached alongside <span>&#92;(W&#92;)</span>: <span>&#92;(A&#92;)</span> projects inputs down to rank <span>&#92;(r&#92;)</span>, and <span>&#92;(B&#92;)</span> projects back up, where <span>&#92;(r &#92;ll &#92;min(d, k)&#92;)</span> (all three runs here set <span>&#92;(r = 32&#92;)</span>)
- Training updates only <span>&#92;(A&#92;)</span> and <span>&#92;(B&#92;)</span>; the effective weight is <span>&#92;(W + (&#92;alpha / r)&#92;,&#92;Delta W&#92;)</span>, where <span>&#92;(&#92;alpha&#92;)</span> is a scaling constant
- At inference time there are two deployment modes: **merge** <span>&#92;(&#92;Delta W&#92;)</span> back into <span>&#92;(W&#92;)</span> (zero added latency), or **side-load** it as a standalone patch whose strength can be scaled live and detached at will — image-generation workflows predominantly use the latter

Written formally, the low-rank decomposition is given in Eq. (1), where <span>&#92;(d&#92;)</span> and <span>&#92;(k&#92;)</span> are the dimensions of the original weight matrix and <span>&#92;(r&#92;)</span> is the LoRA rank:

<div class="eq"><span class="eq-math">&#92;[ &#92;Delta W = BA,&#92;quad W &#92;in &#92;mathbb{R}^{d &#92;times k},&#92;; B &#92;in &#92;mathbb{R}^{d &#92;times r},&#92;; A &#92;in &#92;mathbb{R}^{r &#92;times k},&#92;; r &#92;ll &#92;min(d,&#92;, k) &#92;]</span><span class="eq-num">(1)</span></div>

The forward pass of a layer augmented with a LoRA branch is Eq. (2), where <span>&#92;(x&#92;)</span> is the layer input, <span>&#92;(h&#92;)</span> is the output, and the <span>&#92;(&#92;alpha / r&#92;)</span> factor gives rise to the inference-time strength multiplier:

<div class="eq"><span class="eq-math">&#92;[ h = Wx + &#92;frac{&#92;alpha}{r}&#92;, BAx &#92;]</span><span class="eq-num">(2)</span></div>

From the matrix dimensions in Eq. (1), full fine-tuning updates <span>&#92;(dk&#92;)</span> parameters whereas a LoRA branch trains only <span>&#92;(r(d + k)&#92;)</span> parameters, as summarized in Eq. (3):

<div class="eq"><span class="eq-math">&#92;[ N&#95;{&#92;mathrm{full}} = dk, &#92;qquad N&#95;{&#92;mathrm{LoRA}} = r(d + k) &#92;]</span><span class="eq-num">(3)</span></div>

As a concrete illustration, setting <span>&#92;(d = k = 1024&#92;)</span> and <span>&#92;(r = 32&#92;)</span> in Eq. (3) yields a LoRA parameter count of roughly 6.25% of the full matrix. Note that this arithmetic is strictly an **illustrative example** to convey order of magnitude — not the actual tensor dimensions of any model evaluated here; for measured file footprints, see Figure 1.

When merging the delta back into the base weights for inference, the fused matrix <span>&#92;(W'&#92;)</span> follows Eq. (4) with the same shape as the original layer and no extra inference overhead, whereas leaving the adapter side-loaded preserves live scaling and instant detachment as used in this study's workflow:

<div class="eq"><span class="eq-math">&#92;[ W' = W + &#92;frac{&#92;alpha}{r}&#92;, BA &#92;]</span><span class="eq-num">(4)</span></div>

In short, the base model acts as the artist while the LoRA serves as a modular reference sheet — keeping the artist intact while injecting targeted visual priors.

### 1.2 Functional categories and strength control

What a LoRA encodes depends directly on its training distribution. The adapters examined in this study represent the two primary categories in image generation:

- **Character LoRAs**: trained on images of a single character to compress identity and appearance traits into low-rank weights. All three self-trained adapters here belong to this category: `leeai_renqi` (MOSS, photoreal-leaning), `su_qinghan`, and `mu_ningxue`. Including the consistent training **trigger word** (e.g., `su_qinghan`) in the prompt activates the learned character identity
- **Style LoRAs**: trained on images sharing a distinct visual rendering style so the patch learns texture and lighting rather than identity. Our external reference is bantan's taffy-style LoRA: when applied to Anima, subject, clothing, and composition remain stable while the rendering shifts to a glossy painterly finish (Figure 7(d))

**Strength** is the primary inference control scaling the contribution of <span>&#92;(&#92;Delta W&#92;)</span>. Values that are too low fail to express the character or style, while values that are too high override unrelated prompt constraints. Empirically, at strength 1.0 the `mu_ningxue` LoRA rewrote an everyday knit sweater into an off-shoulder low-cut top (Figure 7(f)), and in matched-composition trials even collapsed a dress into straps (Section 7.1). The bantan style LoRA specifies a reference strength of 0.95–1.0; our comparison uses 0.95.

### 1.3 Comparison with full fine-tuning

The practical trade-offs between full fine-tuning and LoRA are summarized in Table 1.

<p class="table-caption">Table 1. Engineering comparison of full fine-tuning vs. LoRA</p>

| Dimension | Full fine-tuning | LoRA |
|---|---|---|
| Trainable parameters | All base weights (billions) | Only the low-rank matrices <span>&#92;(A&#92;)</span> and <span>&#92;(B&#92;)</span> |
| Output size (measured here) | Entire base checkpoint: Anima 4.18 GB, MOSS 27.23 GB | ~102 MB (~98 MiB) for Anima; ~155 MB for MOSS (Table 5) |
| Dataset requirement | Typically substantially larger | 196–238 images sufficed for usable character LoRAs here |
| Base preservation | Risk of catastrophic forgetting of prior capabilities | Base weights frozen; removing the LoRA restores baseline behavior |
| Distribution and composition | One multi-gigabyte checkpoint per variant | Compact files easy to share (e.g., on Civitai) and stackable |

As Table 1 shows, LoRA's advantage is not a higher fitting ceiling, but **low cost, reversibility, and portability** — making it the standard adaptation format in image-generation workflows.

Figure 1 visualizes the storage gap directly: each LoRA artifact sits two to three orders of magnitude below its base model.

<figure>
  <img src="../assets/fig-size-en.svg" alt="Bar chart comparing LoRA file sizes and base-model sizes on a logarithmic scale">
  <figcaption>Figure 1. LoRA file size vs. base-model size (measured in this study). A logarithmic vertical axis is used because the pairs differ by factors of roughly 41–175, which would render the LoRA bars nearly invisible on a linear scale; decimal measurements are labeled atop each bar. The MOSS-Image base is roughly ×175 its LoRA (27.23 GB ÷ 155 MB), and the Anima base is roughly ×41 (4.18 GB ÷ 102 MB).</figcaption>
</figure>

## 2. General Training Workflow

Training a character or style LoRA on a diffusion transformer (DiT) model follows a seven-stage workflow:

1. **Curate the dataset**: collect images of the target character or style (dozens to a few hundred); visual quality and identity consistency matter more than raw volume
2. **Author captions**: pair every image with a text description containing the trigger word; either a uniform template or per-image captions work, with per-image descriptions offering better pose and outfit disentanglement
3. **Select the raw base**: train on the **un-distilled Base checkpoint** rather than SFT or distilled variants (such as Turbo or Aesthetic); keep the text encoder frozen and train only the DiT backbone
4. **Configure core hyperparameters**: tune rank, learning rate, epochs, and dataset repeats
5. **Execute training**: save a checkpoint at the end of every epoch
6. **Run controlled validation**: generate comparisons across baseline (no LoRA), every checkpoint epoch, and multiple inference strengths under an **identical prompt and random seed** — the final epoch is not universally optimal when overfitting occurs
7. **Verify key format and export**: ensure weight key conventions match the target inference engine and ship standard `.safetensors` files

## 3. Base Model Comparison: MOSS-Image vs. Anima

The three LoRAs documented here target two structurally distinct base architectures — **MOSS-Image** and **Anima** — whose specifications are compared in Table 2.

<p class="table-caption">Table 2. Comparison of MOSS-Image and Anima base models</p>

| Dimension | MOSS-Image | Anima |
|---|---|---|
| Origin | OpenMOSS Team <sup><a href="#ref-3">[3]</a></sup> | CircleStone Labs in collaboration with Comfy Org <sup><a href="#ref-2">[2]</a></sup> |
| Architecture | ~5B single-stream DiT + Qwen3.5-9B text encoder + FLUX.2 small VAE | 2B (derived from NVIDIA Cosmos-Predict2-2B <sup><a href="#ref-5">[5]</a></sup>) + Qwen3-0.6B encoder + Qwen Image VAE |
| Positioning | General text-to-image: natural-language prompts, strong long-text rendering, JSON layout control | Anime/illustration specialist: primarily Danbooru-style tags, also supports natural language |
| Base checkpoint size | Base 27.23 GB | Base 4.18 GB (single file, natively supported in ComfyUI) |
| License | Weights and code under Apache-2.0 <sup><a href="#ref-3">[3]</a></sup> | CircleStone non-commercial license: model itself is non-commercial, but **generated images may be used commercially** <sup><a href="#ref-2">[2]</a></sup> |
| Variant split | Base for LoRA training; SFT for generation | Base for LoRA training; Aesthetic / Turbo for generation |

Across training and deployment, four practical differences emerged between the two bases (observed runs and official model cards):

- **Learning-rate sensitivity diverges sharply**: MOSS used 1e-4, whereas Anima's official guide recommends starting rank 32 at 2e-5 <sup><a href="#ref-2">[2]</a></sup>. Their overfitting trajectories mirrored this choice — MOSS at 1e-4 degraded steadily after `epoch-1`, while Anima at 2e-5 improved through the final `epoch-4`
- **Shared training boundary**: both bases require training only the DiT on the **Base** checkpoint with the text encoder frozen; DiffSynth-Studio <sup><a href="#ref-4">[4]</a></sup> provides official scripts for both
- **Asymmetric key-format requirement**: MOSS LoRA weights load directly, whereas DiffSynth outputs Anima LoRAs in PEFT key naming that ComfyUI ignores until converted to kohya format (Section 6.1)
- **Anima LLM-adapter caution**: official documentation warns against training the LLM adapter independently (`llm_adapter_lr=0` in diffusion-pipe) <sup><a href="#ref-2">[2]</a></sup> because excessive sensitivity easily destabilizes generation priors

On the inference side, the two Anima generation variants also exhibit a pronounced latency difference (Figure 2): at 832×1216, 10-step distillation in Turbo yields roughly a 2.6× speedup over 30-step Aesthetic.

<figure>
  <img src="../assets/fig-speed-en.svg" alt="Horizontal bar chart of measured generation times for Anima Turbo v1.2 and Aesthetic v1.1">
  <figcaption>Figure 2. Measured generation times for the two Anima inference models (832×1216, Colab G4, ComfyUI server-side execution time): Turbo v1.2 (10 steps) completed in 1.79 s vs. Aesthetic v1.1 (30 steps) in 4.64 s.</figcaption>
</figure>

## 4. MOSS-Image Photoreal Character LoRA Run

This section records the environment (Table 3), training configuration (Table 4), validation findings, and deliverable metadata (Table 5) for the `leeai_renqi` adapter.

### 4.1 Experimental environment and toolchain

<p class="table-caption">Table 3. Training environment for the MOSS-Image LoRA run</p>

| Item | Specification |
|---|---|
| Cloud GPU session | Google Colab G4 (pay-as-you-go, 12.35 units/hour) |
| GPU hardware | NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM |
| CPU / RAM / Disk | AMD EPYC 9B45, 48 cores / ~177 GB RAM / 253 GB disk |
| Training framework | DiffSynth-Studio (isolated Python venv) |
| Base model | OpenMOSS-Team/MOSS-Image-Base (27.23 GB) |
| Orchestration | Remote execution via local `colab` CLI |

### 4.2 Dataset and captioning

- **Source collection**: [LeeAi] *Renqi Shihua #1* — **214 vertical portrait images** (~79 MB archive)
- **Uniform caption**: every image received the identical string:
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- **Trigger word**: `leeai_renqi`
- **Training resolution**: dynamic bucketing capped at approximately 1 megapixel

### 4.3 Training hyperparameters and outputs

<p class="table-caption">Table 4. Training parameters and measured run metrics for MOSS-Image LoRA</p>

| Parameter | Value |
|---|---|
| LoRA rank | 32 |
| Learning rate | 1e-4 |
| Trainable modules | DiT backbone only; text encoder frozen |
| Dataset repeats | 2 |
| Epochs | 5 |
| Total optimization steps | 214 × 2 × 5 = **2,140 steps** |
| Mean throughput | ~1.08 it/s |
| Wall-clock time | ~**33.0 minutes** (including a 1-minute, 16-image smoke test) |
| Saved checkpoints | 5 files (`epoch-0` through `epoch-4`), ~155.4 MB each |

### 4.4 Validation and checkpoint selection

Using an identical prompt and fixed random seed, checkpoints `epoch-1`, `epoch-2`, and `epoch-3` (at strength 1.0) plus `epoch-4` (at strength 0.7) were evaluated side by side:

- **Anatomical distortion worsened monotonically with later epochs**: `epoch-2` already showed visible proportion drift, and `epoch-3` exhibited the severest structural breakdown
- **Reducing inference strength could not rescue learned distortion**: lowering `epoch-4` to strength 0.7 failed to restore limb coherence, confirming that defective priors were baked into the weights rather than caused by scaling alone
- **Selection outcome**: among all evaluated checkpoints, **`epoch-1` (end of Epoch 2) produced the cleanest, most plausible anatomy** and was selected for release

### 4.5 Limitations and v2 iteration plan

- **Root cause**: the source images are themselves AI-generated and contain exaggerated, anatomically implausible poses; the LoRA absorbed those structural priors alongside the visual style — dataset quality caps output quality
- **Residual artifact**: even `epoch-1` occasionally produces anatomical errors in full-body framing
- **v2 improvement plan (ordered by expected payoff)**:
  1. **Filter the dataset** for anatomical plausibility and discard severely distorted samples
  2. Replace the uniform caption with **per-image captions** (explicitly separating pose, clothing, and background)
  3. Train more gently via fewer steps or a lower learning rate

### 4.6 Deliverable specification

<p class="table-caption">Table 5. Deliverable metadata (leeai_renqi LoRA)</p>

| Item | Details |
|---|---|
| Filename | `leeai_renqi_moss_lora.safetensors` (`epoch-1`) |
| Exact size | 155,380,424 bytes (~155 MB) |
| SHA-256 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| Trigger word | `leeai_renqi` |
| Recommended inference settings | Strength 1.0, 50 steps, CFG 3.0 (MOSS official defaults) |
| Target platform | civitai.red (base category: **MOSS Image**; Trained Words: `leeai_renqi` only) |

## 5. Reproduction Notes and Troubleshooting

1. **Nested lists for local MOSS shards in DiffSynth**: `--model_paths` requires **nested lists** — one list containing the three transformer shards, one list containing the four text-encoder shards, and a single path for the VAE; passing a directory or flat file list causes model-type detection to fail
2. **transformers 5.26 compatibility patch**: in `moss_image_text_encoder.py`, update `compute_default_rope_parameters(self.config, None)` to `compute_default_rope_parameters(self.config)` to avoid an argument-count error
3. **Missing `pip` inside Colab venv**: use the preinstalled `uv` binary via `uv pip install --python <venv>/bin/python -e .`
4. **Idle Colab GPU reclamation**: allocated high-memory GPU sessions left idle are reclaimed while still accruing compute billing; launch training immediately upon session allocation

## 6. Dual Anima Character LoRAs and Six-Way Comparison

### 6.1 Concurrent training configuration and selection

Switching to **Anima-Base v1.0** (trained with DiffSynth's official Anima example, inferred in ComfyUI), **two character LoRAs were trained concurrently** on the same G4 instance (combined peak VRAM: 38 / 96 GB). Table 6 summarizes both runs.

<p class="table-caption">Table 6. Summary of the two concurrent Anima LoRA runs</p>

| LoRA | Dataset | Hyperparameters | Steps / wall time | Selected checkpoint |
|---|---|---|---|---|
| `su_qinghan` | [XXAO] *Qingleng Shizun - Su Qinghan*, 196 images (title-text cover excluded) | rank 32, lr 2e-5, repeat 2 × 5 epochs | 1,960 steps / ~24.4 min (1,463 s) | **epoch-4** |
| `mu_ningxue` | [Bantang Xiaofeizhu] *Contract Beast Mu Ningxue*, all 238 images | Same as above | 2,380 steps / ~27.0 min (~1,620 s) | **epoch-4** |

In contrast to the MOSS run, lowering the learning rate to 2e-5 avoided overfitting collapse: comparing `epoch-0` and `epoch-4` showed the **final checkpoint (`epoch-4`) performed best** in both runs, confirming that whether the last epoch wins is governed primarily by learning rate. Note also that DiffSynth exports **PEFT key names**, which ComfyUI does not recognize until converted to **kohya format**.

Placed side by side (Figure 3), the three runs span similar dataset scales, step budgets, and durations, isolating base architecture and learning rate as the decisive experimental variables.

<figure>
  <img src="../assets/fig-training-en.svg" alt="Grouped bar chart comparing dataset images, total steps, and wall time across three LoRA runs">
  <figcaption>Figure 3. Dataset size, total steps, and wall-clock duration across the three LoRA runs (measured here). All runs used rank 32, repeat 2, and 5 epochs; learning rates were 1e-4 for MOSS/leeai and 2e-5 for the two Anima runs. Wall time includes a 1-minute smoke test for MOSS, while the two Anima jobs ran concurrently on one GPU.</figcaption>
</figure>

Figure 4 synthesizes the qualitative checkpoint-selection trends from Sections 4.4 and 6.1. Note that this plot is a qualitative schematic based on visual inspection under matched prompts and seeds rather than a quantitative metric curve.

<figure>
  <img src="../assets/fig-epoch-en.svg" alt="Qualitative chart of checkpoint quality vs. epoch across learning rates">
  <figcaption>Figure 4. Optimal checkpoint location as a function of learning rate (qualitative assessment, dimensionless). Under identical prompts and seeds, MOSS (lr 1e-4) peaked at epoch-1 and degraded thereafter (epoch-4 at strength 0.7, hollow circle, did not recover); for Anima (lr 2e-5), epoch-0 and epoch-4 were evaluated (dashed line across unsampled intermediate epochs), with epoch-4 performing best.</figcaption>
</figure>

Figures 5 and 6 provide additional context on training throughput and input dataset geometry. Because `su_qinghan` and `mu_ningxue` executed concurrently on a single shared GPU, the `it/s` numbers in Figure 5 reflect order of magnitude only and must not be read as a direct speed ranking across architectures.

<figure>
  <img src="../assets/fig-throughput-en.svg" alt="Bar chart of measured training throughput in iterations per second across three runs">
  <figcaption>Figure 5. Measured mean training throughput (it/s, measured here). MOSS/leeai averaged ~1.08 it/s (2,140 steps in ~33.0 min); Su Qinghan ~1.34 it/s (1,960 steps in 1,463 s); Mu Ningxue ~1.47 it/s (2,380 steps in ~1,620 s). The two Anima jobs shared one GPU concurrently, directly coupling their throughput.</figcaption>
</figure>

For dataset resolution distribution (Figure 6), `su_qinghan` consists mainly of 1328×1944 vertical images whereas `mu_ningxue` is concentrated at 832×1216, yielding a noticeably different aspect-ratio mix.

<figure>
  <img src="../assets/fig-resolution-en.svg" alt="Grouped bar chart showing image resolution distributions of the two Anima datasets">
  <figcaption>Figure 6. Source resolution distribution of the two Anima datasets (counted here). Su Qinghan n=196 (cover excluded), Mu Ningxue n=238; labels indicate source pixel dimensions and bars show image counts.</figcaption>
</figure>

### 6.2 Comparison setup

To evaluate how bases and adapters interact under an everyday prompt, all six configurations were tested on a shared "senpai" scene: **library setting, cream knit sweater, plaid long skirt, holding a stack of books**, with `seed = 0` throughout. MOSS used a natural-language prompt (50 steps / CFG 3.0), while Anima used a Danbooru-tag prompt (30 steps / CFG 4.0 / `er_sde`). Character-LoRA variants substituted the character trigger word while keeping clothing and environment fixed.

### 6.3 Six-way comparison results

The six resulting generations are arranged in Figure 7 (select any panel to inspect the full-resolution image).

<figure class="fig-compare">
  <div class="fig-grid cols-3">
    <div class="fig-panel">
      <a href="../assets/senpai-moss-lora.jpg"><img src="../assets/senpai-moss-lora.jpg" alt="Figure 7(a) Library scene generated by MOSS-Image with leeai_renqi LoRA at strength 1.0"></a>
      <span class="fig-subcap">(a) MOSS + leeai_renqi (1.0)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-moss-base.jpg"><img src="../assets/senpai-moss-base.jpg" alt="Figure 7(b) Library scene generated by bare MOSS-Image without LoRA"></a>
      <span class="fig-subcap">(b) MOSS (no LoRA)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-anima-base.jpg"><img src="../assets/senpai-anima-base.jpg" alt="Figure 7(c) Library scene generated by bare Anima without LoRA"></a>
      <span class="fig-subcap">(c) Anima (no LoRA)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-bantan.jpg"><img src="../assets/senpai-bantan.jpg" alt="Figure 7(d) Library scene generated by Anima with bantan taffy-style LoRA at strength 0.95"></a>
      <span class="fig-subcap">(d) Anima + bantan (0.95)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-su.jpg"><img src="../assets/senpai-su.jpg" alt="Figure 7(e) Library scene generated by Anima with su_qinghan LoRA at strength 1.0"></a>
      <span class="fig-subcap">(e) Anima + su_qinghan (1.0)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/senpai-mu.jpg"><img src="../assets/senpai-mu.jpg" alt="Figure 7(f) Library scene generated by Anima with mu_ningxue LoRA at strength 1.0"></a>
      <span class="fig-subcap">(f) Anima + mu_ningxue (1.0)</span>
    </div>
  </div>
  <figcaption>Figure 7. Six-way qualitative comparison on the shared library scene (<code>seed = 0</code>). MOSS runs used natural-language prompts (50 steps, CFG 3.0); Anima runs used tag prompts (30 steps, CFG 4.0, <code>er_sde</code>).</figcaption>
</figure>

### 6.4 Qualitative analysis

Comparing panels (a)–(f) in Figure 7 yields four main observations:

- **Photorealism originates from `leeai_renqi`** (Figure 7(a) vs. 7(b)): without a LoRA, bare MOSS renders flat, clean anime shading; attaching `leeai_renqi` shifts lighting and skin texture strongly toward heavy photorealism
- **Base model starting points differ** (Figure 7(b) vs. 7(c)): bare Anima exhibits richer painterly shading and higher baseline polish on illustration prompts than bare MOSS
- **Style LoRAs isolate rendering shifts** (Figure 7(d) vs. 7(c)): adding `bantan` (0.95) preserves character layout and clothing semantics while transforming surface gloss, haze, and moody dark library lighting — producing the largest stylistic displacement of the six
- **Character LoRAs differ in prompt invasiveness** (Figure 7(e) vs. 7(f)): at equal strength 1.0, `su_qinghan` swaps identity while preserving the knit sweater and setting; `mu_ningxue` overrides the everyday sweater into an off-shoulder low-cut top. Stronger, more uniform dataset priors override non-character prompt tokens more aggressively at full strength

In summary: bare Anima or `su_qinghan` best preserves clean everyday outfits; `bantan` delivers strong painterly atmosphere; `mu_ningxue` exhibits high character dominance requiring outfit-prompt care; and `leeai_renqi` is the sole adapter shifting output toward photorealism.

## 7. Matched-Composition Controlled Comparison (Su Qinghan vs. Mu Ningxue)

Whereas Section 6 spans two base models and prompt styles, this section isolates the character LoRA variable on a **single base (`Anima-Base`) under matched-composition prompts**. Both compositions are safe adaptations of external reference framing with full clothing specified. Group B enforces an identical seed (`seed = 21`) for both adapters; Group A initially tested both at `seed = 8` (where both collapsed clothing into chest straps) and compares `mu_ningxue` (`seed = 8` after adjustment) with `su_qinghan` (`seed = 18` after clothing-prompt reinforcement and seed change).

### 7.1 Group A: red chaise (frontal, seated)

Figure 8 presents the frontal red-chaise comparison.

<figure class="fig-compare">
  <div class="fig-grid cols-2">
    <div class="fig-panel">
      <a href="../assets/ref-chaise-mu.jpg"><img src="../assets/ref-chaise-mu.jpg" alt="Figure 8(a) Mu Ningxue LoRA generated in the frontal red chaise composition at seed 8"></a>
      <span class="fig-subcap">(a) mu_ningxue (seed 8)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/ref-chaise-su.jpg"><img src="../assets/ref-chaise-su.jpg" alt="Figure 8(b) Su Qinghan LoRA generated in the frontal red chaise composition at seed 18"></a>
      <span class="fig-subcap">(b) su_qinghan (seed 18)</span>
    </div>
  </div>
  <figcaption>Figure 8. Group A (frontal seated red-chaise composition) generated on Anima-Base. After both adapters suffered clothing collapse at <code>seed = 8</code>, <code>su_qinghan</code> was recovered by strengthening clothing terms and switching to <code>seed = 18</code>.</figcaption>
</figure>

As Figure 8 shows, the overall framing remains nearly 1:1 while fine attributes diverge toward each training set: `su_qinghan` yields clearer facial definition without heavy blush obscuring the eyes, shifts the ribbon from blue to teal-green, and changes black rose stockings to white rose thigh-highs, at the cost of a missing skirt hem and greater leg exposure; `mu_ningxue` preserves the blue ribbon and fuller skirt coverage. Notably, at the initial shared `seed = 8`, both adapters collapsed the dress into twin chest straps — requiring explicit clothing-weight reinforcement and a seed change to recover.

### 7.2 Group B: overhead bed composition (same seed 21)

Under a strictly fixed `seed = 21`, systematic shifts in background and outfit completeness are even clearer (Figure 9).

<figure class="fig-compare">
  <div class="fig-grid cols-2">
    <div class="fig-panel">
      <a href="../assets/ref-bed-mu.jpg"><img src="../assets/ref-bed-mu.jpg" alt="Figure 9(a) Mu Ningxue LoRA in the overhead prone bed composition at seed 21"></a>
      <span class="fig-subcap">(a) mu_ningxue (seed 21)</span>
    </div>
    <div class="fig-panel">
      <a href="../assets/ref-bed-su.jpg"><img src="../assets/ref-bed-su.jpg" alt="Figure 9(b) Su Qinghan LoRA in the overhead prone bed composition at seed 21"></a>
      <span class="fig-subcap">(b) su_qinghan (seed 21)</span>
    </div>
  </div>
  <figcaption>Figure 9. Group B (overhead prone composition, fixed <code>seed = 21</code>). Base model, composition prompt, and random seed are identical; only the character LoRA differs.</figcaption>
</figure>

In Figure 9, swapping only the LoRA rewrites the entire environment and pose: `su_qinghan` shifts the interior to Chinese architectural motifs (carved wooden headboard and Chinese lattice palace lanterns instead of Western bedside lamps), kicks the legs upward rather than lying flat, and applies a cohesive purple palette across forehead mark, lips, and nails with sharper facial clarity — again at the expense of a shorter, tighter skirt than `mu_ningxue`.

### 7.3 Controlled-experiment takeaways

Holding base model, composition, and seed fixed demonstrates that swapping a character LoRA alters **far more than facial identity**: architectural motifs, garment coverage, and the surrounding color palette shift in lockstep with dataset priors. At strength 1.0, dataset erosion of explicit outfit and setting constraints is systematic (consistent with Figure 7(f)). Reliable production therefore requires iteration room across adapter strength, clothing-prompt weighting, and seed selection.

## 8. Conclusion

Across the three training runs and multi-condition comparisons, four conclusions emerge:

- **Small datasets and compact patches suffice for character customization**: 196–238 images, rank 32, ~2,000 steps, and under 35 minutes yield usable character LoRAs of roughly 102–155 MB — about 1/175 to 1/41 of base-model storage (Figure 1)
- **Optimal epoch depends on learning rate and requires per-epoch validation**: at lr 1e-4 the earliest sampled checkpoint (`epoch-1`) was best and anatomy degraded thereafter, whereas at 2e-5 the final checkpoint (`epoch-4`) performed best (Figure 4). Saving every epoch and selecting under identical prompts and seeds prevents shipping overfit weights
- **Character LoRAs rewrite beyond identity at strength 1.0**: garments, architectural setting, and color schemes all drift toward dataset priors (Figures 7–9), making strength, prompt-weight, and seed headroom essential for controllable generation
- **Base selection follows task domain and license**: MOSS-Image suits photorealistic or general tasks and commercial Apache-2.0 workflows, whereas Anima excels at anime illustration, inference throughput, and low training cost under its non-commercial model license (Table 2)

The scope of these findings has clear bounds: the three runs did not form an orthogonal hyperparameter sweep, checkpoint selection relied on qualitative visual inspection, and the conclusions apply specifically to small-dataset character and style LoRAs. Filtering anatomically distorted training samples, per-image detailed captioning, and systematic learning-rate ablations remain for follow-up work.

## References

<p class="ref-item" id="ref-1">1. Hu, E. J. et al. <em>LoRA: Low-Rank Adaptation of Large Language Models</em>. arXiv:2106.09685, 2021. <a href="https://arxiv.org/abs/2106.09685">https://arxiv.org/abs/2106.09685</a> (accessed 2026-12-07)</p>
<p class="ref-item" id="ref-2">2. CircleStone Labs. <em>Anima</em> model card. Hugging Face. <a href="https://huggingface.co/circlestone-labs/Anima">https://huggingface.co/circlestone-labs/Anima</a> (accessed 2026-12-07)</p>
<p class="ref-item" id="ref-3">3. OpenMOSS Team. <em>MOSS-Image-Base</em> model card. Hugging Face. <a href="https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base">https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base</a> (accessed 2026-12-07)</p>
<p class="ref-item" id="ref-4">4. ModelScope. <em>DiffSynth-Studio</em>. GitHub. <a href="https://github.com/modelscope/DiffSynth-Studio">https://github.com/modelscope/DiffSynth-Studio</a> (accessed 2026-12-07)</p>
<p class="ref-item" id="ref-5">5. NVIDIA. <em>Cosmos-Predict2-2B-Text2Image</em>. Hugging Face. <a href="https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image">https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image</a> (accessed 2026-12-07)</p>
