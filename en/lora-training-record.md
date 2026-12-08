---
layout: default
title: "LoRA Training Record"
description: "A full record of three LoRA training runs on Colab G4 (2026-12-07): a photorealistic character LoRA on MOSS-Image and two anime character LoRAs on Anima — principles, parameters, validation results and pitfalls."
article: true
redirect_from:
  - /en/moss-image-lora-training.html
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: Image Generation
---

Other languages: [简体中文](../zh-Hans/lora-training-record.md) · [繁體中文](../zh-Hant/lora-training-record.md) · [日本語](../ja/lora-training-record.md)

# LoRA Training Record

**Abstract**:This article documents three LoRA training runs completed on a Google Colab G4 on 7 December 2026: a photoreal-leaning character LoRA on the MOSS-Image base, and two anime character LoRAs trained concurrently on the Anima base. All three runs used rank 32, datasets of 196–238 images, 1,960–2,380 total steps and 24–33 minutes each, and produced files of roughly 102–155 MB. Validation showed that which epoch yields the best checkpoint is governed mainly by the learning rate — at 1e-4 the first epoch was best and anatomy degraded steadily afterwards, whereas at 2e-5 the final epoch was best — and that at strength 1.0 a character LoRA systematically rewrites the clothing and environment specified in the prompt. The results support a simple claim: for small-dataset character customisation, LoRA buys reversible, distributable adaptation at roughly one percent of the base model's size.

**Keywords**:LoRA; diffusion models; MOSS-Image; Anima; fine-tuning

> My first complete LoRA training run, recorded in full: the concepts, the process, and every parameter, validation result and pitfall from the session on a Colab G4.
> Date: 2026-12-07 | Author: Brooks | Toolchain: Google Colab CLI + DiffSynth-Studio

---

## 1. What LoRA is: the principle, what it does, and why it exists

### 1.1 The principle: freeze the base weights, learn a low-rank delta

LoRA (Low-Rank Adaptation) was proposed by Hu et al. in 2021 <sup><a href="#ref-1">[1]</a></sup>. The problem it solves: full fine-tuning updates every weight of a large model — expensive to train, and the result is another full-size model. LoRA starts from an observation: **the weight change ΔW needed to adapt to a new task is itself "low-rank"**, so it can be approximated by the product of two small matrices:

- The original weights W stay **frozen** and are never updated
- A side branch is attached in parallel: ΔW = B·A. A first projects down to `rank` dimensions, B projects back up; the rank is far smaller than the original matrix dimensions (all three LoRAs in this article use rank 32, i.e. <span>&#92;(r &#92;ll &#92;min(d, k)&#92;)</span>)
- Training updates only A and B; the effective weight is W + (alpha / rank)·ΔW, where **alpha** is a scaling factor
- At load time there are two options: **merge** ΔW back into W (no extra inference latency), or keep it as a separate **side-loaded** file whose strength can be adjusted live and removed at any time — the image-generation ecosystem uses the latter

Written as formulas, the low-rank decomposition is Eq. (1) (where d and k are the dimensions of the original weight matrix and r is the LoRA rank):

<div class="eq"><span class="eq-math">&#92;[ &#92;Delta W = BA,&#92;quad W &#92;in &#92;mathbb{R}^{d &#92;times k},&#92;; B &#92;in &#92;mathbb{R}^{d &#92;times r},&#92;; A &#92;in &#92;mathbb{R}^{r &#92;times k},&#92;; r &#92;ll &#92;min(d,&#92;, k) &#92;]</span><span class="eq-num">(1)</span></div>

One layer's forward pass with the LoRA branch is Eq. (2) — x is the layer's input, h its output, and the α/r factor is exactly where the inference-time strength knob comes from:

<div class="eq"><span class="eq-math">&#92;[ h = Wx + &#92;frac{&#92;alpha}{r}&#92;, BAx &#92;]</span><span class="eq-num">(2)</span></div>

Eq. (2) also yields the parameter counts: full fine-tuning updates dk parameters, a LoRA trains only r(d + k), the two sides of Eq. (3):

<div class="eq"><span class="eq-math">&#92;[ N&#95;{&#92;mathrm{full}} = dk, &#92;qquad N&#95;{&#92;mathrm{LoRA}} = r(d + k) &#92;]</span><span class="eq-num">(3)</span></div>

A concrete number: with d = k = 1024 and r = 32, Eq. (3) gives a LoRA parameter count of about 6.25% of the full one. Note that this is an **illustrative example**, meant only to fix the order of magnitude — not the actual dimensions of any model in this article; for the real models, see the delivered file sizes in Figure 1.

Finally, merging the delta back into the original weights at inference time gives W′ as in Eq. (4) — the same shape as an ordinary weight, with no added inference latency; leaving it side-loaded instead keeps the live strength knob and the option to detach it at any time, which is what the image-generation workflow in this article uses:

<div class="eq"><span class="eq-math">&#92;[ W' = W + &#92;frac{&#92;alpha}{r}&#92;, BA &#92;]</span><span class="eq-num">(4)</span></div>

In one sentence: the base model is the artist; the LoRA is a reference sheet you hand them — same artist, new reference material.

### 1.2 What it is for: characters, styles, and one strength knob

What a LoRA learns depends on what you feed it. The examples in this article cover the two main uses:

- **Character LoRAs**: trained on many images of one character, they compress "what this person looks like" into the patch. All three LoRAs here are of this kind: `leeai_renqi` (MOSS, photoreal-leaning), `su_qinghan`, and `mu_ningxue`. At inference time, putting the **trigger word** (the token used consistently in the training captions, e.g. `su_qinghan`) into the prompt "wakes the character up"
- **Style LoRAs**: trained on images sharing one texture or look, the patch learns the look itself. The external example here is bantan's taffy-style LoRA: loaded onto Anima, the person, clothes and scene stay the same, but the glossy, painterly finish changes completely (see image ④ in the six-way comparison in Section 6)

**Strength** is the most important knob at inference time: it scales how much ΔW contributes. Too low and the character or style does not show; too high and the patch overrides the prompt — measured here: at strength 1.0 the Mu Ningxue LoRA rewrote an everyday knit sweater into an off-shoulder low-cut top (Section 6), and in the matched-composition tests it even turned a dress into straps (Section 7). The bantan style LoRA's example strength is 0.95–1.0; the comparison here uses 0.95.

### 1.3 Why LoRA instead of full fine-tuning

<p class="table-caption">Table 1. Full fine-tuning vs. LoRA</p>

| | Full fine-tuning | LoRA |
|---|---|---|
| Trainable parameters | Every weight of the base (billions) | Only the two small A and B matrices |
| Output size (measured here) | A whole base model: Anima 4.18 GB, MOSS 27.2 GB | About 98 MB for the Anima LoRAs, 155 MB for the MOSS one |
| Training data | Usually far more | 196–238 images were enough for a usable character LoRA here |
| Damage to the base | Risk of catastrophic forgetting: learn the new, lose some of the old | Base weights frozen; remove the LoRA and the model is exactly as before |
| Sharing and stacking | One model, one huge file | Small files are easy to share (Civitai hosts a large LoRA ecosystem) and several can be stacked |

As Table 1 shows, LoRA is not "a stronger fine-tune" — it is a **cheap, reversible, distributable** one, which is why it became the de facto standard in the image-generation community.

The size gap is easier to grasp as a chart: as Figure 1 shows, a LoRA and its base model sit two to three orders of magnitude apart.

<figure>
  <img src="../assets/fig-size-en.svg" alt="LoRA file size versus base-model size (log scale)" width="660" height="330" decoding="async">
  <figcaption>Figure 1. LoRA file size versus base-model size (measured in this article). The vertical axis is logarithmic: the two pairs differ by factors of roughly 40–175, so on a linear scale the LoRA bars would be nearly invisible; actual values are labelled on each bar. In ratio terms, the MOSS-Image base is about ×175 its LoRA (27.23 GB ÷ 155 MB) and the Anima base about ×41 (4.18 GB ÷ 102 MB).</figcaption>
</figure>


## 2. How to train one (general process)

1. **Prepare a dataset**: collect images of the target character/style (dozens to a few hundred). Quality and consistency matter more than quantity
2. **Caption them**: write a text description for every image and include the trigger word in all of them. Per-image captions are more accurate than one uniform caption
3. **Pick the right base**: train on the **raw Base version**, not a distilled/fine-tuned one (such as SFT or Turbo). Keep the text encoder frozen; train only the DiT
4. **Set the parameters**: rank, learning rate, epochs, and dataset repeats are the four that matter most
5. **Train**: save one checkpoint per epoch
6. **Validate and pick the winner**: with the **same prompt and same seed**, generate comparisons — no LoRA vs. each epoch vs. different strengths — and pick the best. The last epoch is often *not* the best; overfitting is common
7. **Ship it**: export the winner as a standard `.safetensors` file, ready to share on platforms like Civitai

## 3. Two base models: how MOSS-Image and Anima differ

The three LoRAs in this article were trained on two base models that are entirely different beasts (see Table 2):

<p class="table-caption">Table 2. MOSS-Image vs. Anima</p>

| Dimension | MOSS-Image | Anima |
|---|---|---|
| Origin | The OpenMOSS team <sup><a href="#ref-3">[3]</a></sup> | CircleStone Labs, in collaboration with Comfy Org <sup><a href="#ref-2">[2]</a></sup> |
| Architecture | ~5B single-stream DiT + Qwen3.5-9B text encoder + FLUX.2 small VAE | 2B, derived from NVIDIA Cosmos-Predict2-2B <sup><a href="#ref-5">[5]</a></sup>, + Qwen3-0.6B encoder + Qwen Image VAE |
| Positioning | General text-to-image: natural-language prompts, strong long-text rendering, JSON layout control | Anime/illustration specialist: primarily Danbooru-style tags, natural language also supported |
| Base size | Base checkpoint 27.23 GB | Base checkpoint 4.18 GB (single file, natively supported in ComfyUI) |
| License | Weights and code under Apache-2.0 <sup><a href="#ref-3">[3]</a></sup> | CircleStone non-commercial license: the model itself is non-commercial only, but **generated images may be used commercially** <sup><a href="#ref-2">[2]</a></sup> |
| Version split | Base for LoRA training, SFT for generation | Base for LoRA training, Aesthetic / Turbo for generation |

**How training them felt different (measured here)**:

- **Learning rates are worlds apart**: 1e-4 for MOSS; Anima's official example suggests starting rank 32 at 2e-5 <sup><a href="#ref-2">[2]</a></sup>. The outcomes were opposite, too — MOSS at 1e-4 overfit and collapsed by the last epoch (epoch-1 was best), while Anima at 2e-5 was best at the final epoch (epoch-4)
- **Common ground**: both must be trained on the **Base** checkpoint, with the text encoder frozen and only the DiT trained; DiffSynth-Studio <sup><a href="#ref-4">[4]</a></sup> ships official training examples for both
- **The format trap is one-sided**: MOSS LoRA files work as-is; Anima LoRAs trained with DiffSynth come out with PEFT key names that ComfyUI cannot load — they must be converted to kohya format first (see Section 6)
- **One official warning for Anima**: do not train its LLM adapter separately (`llm_adapter_lr=0` in diffusion-pipe) <sup><a href="#ref-2">[2]</a></sup> — it has an outsized effect on the output and is easy to damage


The measured speed gap between the two generation versions is just as clear (Figure 2): at the same 832×1216, Turbo's 10-step distillation buys roughly 2.6× the speed.

<figure>
  <img src="../assets/fig-speed-en.svg" alt="Measured generation time for the two Anima versions" width="660" height="210" loading="lazy" decoding="async">
  <figcaption>Figure 2. Measured generation time for the two Anima generation versions (832×1216, Colab G4, server-side execution time in ComfyUI): Turbo v1.2 (10 steps), 1.79 s; Aesthetic v1.1 (30 steps), 4.64 s.</figcaption>
</figure>

## 4. This run: a MOSS-Image LoRA

This section records that run's environment (see Table 3), parameters (see Table 4) and deliverable (see Table 5).

### 4.1 Environment

<p class="table-caption">Table 3. Environment of this training run</p>

| Item | Details |
|---|---|
| Cloud GPU | Google Colab G4 session (pay-as-you-go, 12.35 units/hour) |
| GPU | NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM |
| CPU / RAM / Disk | AMD EPYC 9B45, 48 cores / ~177 GB / 253 GB |
| Training framework | DiffSynth-Studio (in its own venv) |
| Base model | OpenMOSS-Team/MOSS-Image-Base (27.23 GB) |
| Driven from | The local `colab` CLI |

### 4.2 Dataset

- Source set: [LeeAi] *Renqi Shihua #1* — **214 vertical images** (~79 MB)
- One uniform caption for every image:
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- Trigger word: **`leeai_renqi`**
- Training resolution: dynamic, capped at roughly 1 megapixel

### 4.3 Training parameters

<p class="table-caption">Table 4. Training parameters of the MOSS-Image LoRA</p>

| Parameter | Value |
|---|---|
| LoRA rank | 32 |
| Learning rate | 1e-4 |
| Training scope | DiT only; text encoder frozen |
| Dataset repeats | 2 |
| Epochs | 5 |
| Total steps | 214 × 2 × 5 = **2,140 steps** |
| Speed | ~1.08 it/s |
| Wall time | ~**33 minutes** (including a 1-minute smoke test on 16 images) |
| Output | 5 checkpoints (epoch-0 to epoch-4), 155.4 MB each |

### 4.4 Validation and selection (the key findings)

Using the same prompt and seed, I compared epoch-1/2/3 (strength 1.0) and epoch-4 (strength 0.7):

- **The later the epoch, the worse the anatomy** — epoch-2 was already visibly distorted; epoch-3 was the most broken
- Lowering epoch-4 to 0.7 strength did not fix it: the distortion was *learned*, not a strength problem
- **Epoch-1 was the cleanest, with the most coherent anatomy** — and was chosen as the final version

### 4.5 Known issues and the v2 plan

- **Root cause**: the source data is itself AI-generated and contains many exaggerated, distorted bodies — the LoRA learned those wrong body priors too. Data quality is the ceiling
- Even epoch-1 still shows implausible anatomy in full-body compositions
- **v2 plan (in order of expected payoff)**:
  1. **Filter the dataset** by anatomical plausibility; drop the most distorted images
  2. **Caption each image individually** (pose / clothing / scene) instead of one uniform caption
  3. Train more gently (fewer steps or a lower learning rate)

### 4.6 Deliverable

<p class="table-caption">Table 5. Deliverable (the leeai_renqi LoRA)</p>

| Item | Details |
|---|---|
| File | `leeai_renqi_moss_lora.safetensors` (= epoch-1) |
| Size | 155,380,424 bytes |
| SHA-256 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| Trigger word | `leeai_renqi` |
| Recommended inference settings | Strength 1.0, 50 steps, CFG 3.0 (MOSS's official recommendation) |
| Publishing target | civitai.red (base-model category: **MOSS Image**; the Trained Words field takes only `leeai_renqi`) |

## 5. Pitfalls (read before reproducing)

1. **Loading local MOSS weights in DiffSynth**: `--model_paths` must use **nested lists** — one list for the three transformer shards, one list for the four text-encoder shards, and the VAE as a single file. Passing directories or loose files fails model-type detection
2. **transformers 5.26 compatibility**: in `moss_image_text_encoder.py`, change `compute_default_rope_parameters(self.config, None)` to `compute_default_rope_parameters(self.config)` — the extra argument raises an error
3. **Colab venvs have no pip**: install with the machine's bundled `uv`: `uv pip install --python <venv>/bin/python -e .`
4. **Idle Colab sessions get reclaimed**: a grabbed GPU session left idle is reclaimed while still billing — start real work within minutes of getting one

## 6. Sequel: Two Anima LoRAs and a Six-Way Senpai Comparison

### 6.1 Two more LoRAs, this time on Anima

Switching the base to **Anima-Base v1.0** (trained with DiffSynth's official Anima example, inference in ComfyUI), **two trainings ran concurrently** on the same G4 (peak VRAM only 38/96 GB; summarized in Table 6):

<p class="table-caption">Table 6. Summary of the two Anima LoRA runs</p>

| LoRA | Dataset | Settings | Steps / time | Best checkpoint |
|---|---|---|---|---|
| `su_qinghan` | [XXAO] "Qingleng Shizun - Su Qinghan", 196 images (cover excluded - it carries title text) | rank 32, lr 2e-5, repeat 2 × 5 epochs | 1,960 steps / ~24 min | **epoch-4** |
| `mu_ningxue` | [Bantang Xiaofeizhu] "Contract Beast Mu Ningxue", all 238 images | same | 2,380 steps / ~27 min | **epoch-4** |

The opposite of the MOSS run: with the learning rate lowered to 2e-5, **the final epoch was the best, with no overfitting collapse** - whether the last epoch wins depends on the learning rate. Another pitfall: DiffSynth outputs **PEFT format**, which ComfyUI cannot load; it must be converted to **kohya format** first.


Lining the three runs up side by side gives a sense of their scale (Figure 3): dataset size, steps and wall time are all in the same range — the base model and the learning rate are the real variables.

<figure>
  <img src="../assets/fig-training-en.svg" alt="Dataset size, total steps and wall time for the three LoRA runs" width="680" height="300" loading="lazy" decoding="async">
  <figcaption>Figure 3. Dataset size, total steps and wall time for the three LoRA runs (measured in this article). All three used rank 32, repeat 2 and 5 epochs; the learning rate was 1e-4 for MOSS/leeai and 2e-5 for the two Anima runs. Times are actual wall-clock values (the MOSS figure includes a 1-minute smoke test; the two Anima runs executed concurrently).</figcaption>
</figure>

Figure 4 draws the selection findings of Sections 4.4 and 6.1 together — note that it is not a measured curve, but a sketch of the visual-inspection conclusions.

<figure>
  <img src="../assets/fig-epoch-en.svg" alt="Where the best checkpoint falls, by learning rate (qualitative)" width="660" height="320" loading="lazy" decoding="async">
  <figcaption>Figure 4. Where the best checkpoint falls, as a function of learning rate (qualitative assessment). The vertical axis is the relative structural quality judged by eye under identical prompts and seeds — dimensionless, with no measurement scale, indicating trend only. MOSS (lr 1e-4) peaked at epoch-1 and degraded steadily afterwards (epoch-4, evaluated at strength 0.7, is the hollow point and did not recover); for Anima (lr 2e-5) only epoch-0 and epoch-4 were evaluated (dashed connector), and the final point was best.</figcaption>
</figure>

Two more data angles. The first is training throughput (Figure 5): the three combinations differ in it/s, but Su Qinghan and Mu Ningxue were measured while running concurrently and sharing compute, so these numbers give an order of magnitude only and must not be read as a ranking of the models.

<figure>
  <img src="../assets/fig-throughput-en.svg" alt="Measured training throughput of the three LoRA runs" width="660" height="330" loading="lazy" decoding="async">
  <figcaption>Figure 5. Measured training throughput of the three runs (it/s, this article's measurements). MOSS/leeai: about 1.08 it/s (2,140 steps in about 33 minutes); Su Qinghan: about 1.34 it/s (1,960 steps in 1,463 s); Mu Ningxue: about 1.47 it/s (2,380 steps in about 1,620 s). The two Anima runs executed concurrently on one shared GPU, so their throughputs influenced each other and are not directly comparable.</figcaption>
</figure>

The second is the resolution distribution of the two Anima datasets (Figure 6): Su Qinghan's set is dominated by 1328×1944 vertical images, Mu Ningxue's by 832×1216, a clearly different mix of source aspect ratios.

<figure>
  <img src="../assets/fig-resolution-en.svg" alt="Resolution distribution of the two Anima datasets" width="660" height="384" loading="lazy" decoding="async">
  <figcaption>Figure 6. Resolution distribution of the two Anima training datasets (counted for this article). Su Qinghan n=196 (after excluding the cover), Mu Ningxue n=238; resolutions are the source files' pixel dimensions and counts are images per size.</figcaption>
</figure>

### 6.2 Comparison setup

One "senpai" scene, every LoRA at hand: **library, cream knit sweater, plaid long skirt, holding a stack of books**, seed 0 throughout; MOSS with a natural-language prompt (50 steps / CFG 3), Anima with a tag-style prompt (30 steps / CFG 4 / er_sde). In the character-LoRA versions the person becomes that character while outfit and scene stay fixed.

### 6.3 The comparison

**1. MOSS + leeai_renqi (the original, this article's subject)**

<img src="../assets/senpai-moss-lora.jpg" alt="Senpai with MOSS + leeai LoRA" width="832" height="1216" loading="lazy" decoding="async">

**2. MOSS, no LoRA**

<img src="../assets/senpai-moss-base.jpg" alt="Senpai with bare MOSS" width="832" height="1216" loading="lazy" decoding="async">

**3. Anima, no LoRA**

<img src="../assets/senpai-anima-base.jpg" alt="Senpai with bare Anima" width="832" height="1216" loading="lazy" decoding="async">

**4. Anima + bantan taffy-style LoRA (0.95)**

<img src="../assets/senpai-bantan.jpg" alt="Senpai with Anima + bantan" width="832" height="1216" loading="lazy" decoding="async">

**5. Anima + su_qinghan (1.0)**

<img src="../assets/senpai-su.jpg" alt="Senpai with Anima + Su Qinghan" width="832" height="1216" loading="lazy" decoding="async">

**6. Anima + mu_ningxue (1.0)**

<img src="../assets/senpai-mu.jpg" alt="Senpai with Anima + Mu Ningxue" width="832" height="1216" loading="lazy" decoding="async">

### 6.4 Conclusions

- **What the leeai LoRA does is obvious** (1 vs 2): without it MOSS is flat, clean anime style; with it, the image is pulled toward heavy photorealism - the realism comes from the LoRA, not the base
- **Different starting points** (2 vs 3): bare Anima is already more mature and more richly painted; for this subject it starts ahead
- **bantan is a pure style LoRA** (4): same person, entirely different texture - gloss, haze, a moody dark library; the largest style shift of the six
- **Character LoRAs differ in invasiveness** (5 vs 6): Su Qinghan's version swaps the person but keeps outfit and scene; Mu Ningxue's is the most dominant - its dataset style even rewrites the plain sweater into an off-shoulder, low-cut look. At the same strength 1.0, the stronger the dataset's style, the more it overrides the prompt

In one line: **for clean everyday scenes pick bare Anima or the Su version; for texture pick bantan; for the strongest character flavor pick Mu Ningxue; leeai is the only one that walks toward photorealism.**

## 7. Sequel II: matched-composition pairs (Su Qinghan vs. Mu Ningxue)

The six-way comparison varied clothes and scene; this set is more of a lab experiment: **same base model (Anima-Base), same composition, same seed — only the LoRA changes**. Both compositions are safe adaptations of external reference images (only the camera work and setting were kept; clothing is complete).

### 7.1 Group A: the red chaise (frontal, seated, red curtains)

**Mu Ningxue version (seed 8)**

<img src="../assets/ref-chaise-mu.jpg" alt="Mu Ningxue, red chaise version" width="832" height="1216" loading="lazy" decoding="async">

**Su Qinghan version (final, seed 18)**

<img src="../assets/ref-chaise-su.jpg" alt="Su Qinghan, red chaise version" width="832" height="1216" loading="lazy" decoding="async">

The composition is nearly 1:1, yet every detail belongs to its character: Su's face is clearer, her eyes are not eaten by blush, her air is cool and composed; her ribbon turned from blue to teal-green and the black rose-pattern stockings became white rose ones — at the cost of a missing skirt hem and more exposed leg. Mu takes the alluring route, keeps the blue ribbon, and her outfit stays more complete. One shared mishap: at seed 8 both versions failed the same way — the dress was pulled by the dataset style into two straps with an exposed chest — and both were fixed by strengthening the clothing prompt and changing the seed.

### 7.2 Group B: overhead bed shot (prone, same seed 21)

**Mu Ningxue version**

<img src="../assets/ref-bed-mu.jpg" alt="Mu Ningxue, overhead version" width="832" height="1216" loading="lazy" decoding="async">

**Su Qinghan version**

<img src="../assets/ref-bed-su.jpg" alt="Su Qinghan, overhead version" width="832" height="1216" loading="lazy" decoding="async">

Su's version re-styles the whole environment as Chinese: a carved wooden headboard and Chinese lattice palace lamps (Mu's are Western bedside lamps), legs kicked up behind her (Mu lies straight). Her purple system (forehead mark / lips / nails) is highly recognizable and her face is clearer. The cost is again the outfit: Su's dress came out shorter and tighter, while Mu's stayed more complete.

### 7.3 Takeaways

With the same base, composition and seed, swapping the character LoRA changes **more than the face**: the environment style, how complete the clothing stays, and the entire color system all move with it. At strength 1.0, the dataset style's erosion of the prompt is real — even an explicit instruction like what to wear gets rewritten, the same phenomenon as Mu's slipped sweater in Section 6. For controllable output, leave room to iterate on strength, clothing-prompt weight, and seed.

## 8. Conclusion

The measurements in this article support four conclusions:

- **A small dataset and a light patch are enough for character customization**: 196–238 images, rank 32, about 2,000 steps and under half an hour produce a usable character LoRA; the result is about 102–155 MB, roughly 1/175–1/41 of the base model's size (Figure 1), so storage, distribution and rollback are all cheap.
- **The best epoch is decided by the learning rate, and must be verified one by one**: at lr 1e-4 the first epoch was best and structure degraded afterwards; at 2e-5 the final epoch was best (Figure 4). The reliable workflow is to keep a checkpoint per epoch and select with the same prompt and seed.
- **A character LoRA rewrites more than the character**: at strength 1.0, clothing, environment and the color system are rewritten by the dataset style (Sections 6 and 7). Controllable generation means leaving room to iterate on strength, prompt weight and seed.
- **Choose the base by task and license**: for realistic or general subjects, or when commercial licensing matters, choose MOSS-Image (Apache-2.0); for anime subjects, generation speed and low cost, choose Anima — under its non-commercial license (Table 2).

The limitations are equally clear: the three runs were not a systematic hyperparameter comparison, epoch quality was judged qualitatively by eye, and the conclusions apply to the "small dataset + character/style LoRA" setting. Filtering structurally distorted dataset samples, per-image detailed captions and a systematic learning-rate comparison are left to a follow-up record.

## References / Endnotes

<p class="ref-item" id="ref-1">1. Hu, E. J. et al. <em>LoRA: Low-Rank Adaptation of Large Language Models</em>. arXiv:2106.09685, 2021. <a href="https://arxiv.org/abs/2106.09685">https://arxiv.org/abs/2106.09685</a> (accessed 2026-12-07)</p>
<p class="ref-item" id="ref-2">2. CircleStone Labs. <em>Anima</em> model card. Hugging Face. <a href="https://huggingface.co/circlestone-labs/Anima">https://huggingface.co/circlestone-labs/Anima</a> (accessed 2026-12-07)</p>
<p class="ref-item" id="ref-3">3. OpenMOSS Team. <em>MOSS-Image-Base</em> model card. Hugging Face. <a href="https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base">https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base</a> (accessed 2026-12-07)</p>
<p class="ref-item" id="ref-4">4. ModelScope. <em>DiffSynth-Studio</em>. GitHub. <a href="https://github.com/modelscope/DiffSynth-Studio">https://github.com/modelscope/DiffSynth-Studio</a> (accessed 2026-12-07)</p>
<p class="ref-item" id="ref-5">5. NVIDIA. <em>Cosmos-Predict2-2B-Text2Image</em>. Hugging Face. <a href="https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image">https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image</a> (accessed 2026-12-07)</p>
