---
layout: default
title: "LoRA Training Records: MOSS-Image and Anima, Trained and Compared"
article: true
date: 2026-12-07
tags: [lora, moss-image, anima, training]
topic: Image Generation
---

Other languages: [简体中文](../zh-Hans/moss-image-lora-training.md) · [繁體中文](../zh-Hant/moss-image-lora-training.md) · [日本語](../ja/moss-image-lora-training.md)

> My first complete LoRA training run, recorded in full: the concepts, the process, and every parameter, validation result and pitfall from the session on a Colab G4.
> Date: 2026-12-07 | Author: Brooks | Toolchain: Google Colab CLI + DiffSynth-Studio

---

## 1. What is LoRA?

**LoRA (Low-Rank Adaptation)** is a way to "patch" a large model instead of retraining it:

- It leaves the base model's original weights untouched and attaches a small set of low-rank matrices alongside them (the larger the rank, the more the patch can learn)
- Training only updates those small matrices, so the file is tiny (155 MB here, vs. the 27 GB base model), training is fast, and VRAM usage is low
- At inference time the LoRA is blended onto the base model at a chosen **strength (alpha)** to teach it a new character, style, or concept
- **Trigger word**: a specific token repeated in every training caption; putting it in your prompt "wakes up" what the LoRA learned

In one sentence: the base model is the artist; the LoRA is a reference sheet you hand them.

## 2. How to train one (general process)

1. **Prepare a dataset**: collect images of the target character/style (dozens to a few hundred). Quality and consistency matter more than quantity
2. **Caption them**: write a text description for every image and include the trigger word in all of them. Per-image captions are more accurate than one uniform caption
3. **Pick the right base**: train on the **raw Base version**, not a distilled/fine-tuned one (such as SFT or Turbo). Keep the text encoder frozen; train only the DiT
4. **Set the parameters**: rank, learning rate, epochs, and dataset repeats are the four that matter most
5. **Train**: save one checkpoint per epoch
6. **Validate and pick the winner**: with the **same prompt and same seed**, generate comparisons — no LoRA vs. each epoch vs. different strengths — and pick the best. The last epoch is often *not* the best; overfitting is common
7. **Ship it**: export the winner as a standard `.safetensors` file, ready to share on platforms like Civitai

## 3. This run: a MOSS-Image LoRA

### 3.1 Environment

| Item | Details |
|---|---|
| Cloud GPU | Google Colab G4 session (pay-as-you-go, 12.35 units/hour) |
| GPU | NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM |
| CPU / RAM / Disk | AMD EPYC 9B45, 48 cores / ~177 GB / 253 GB |
| Training framework | DiffSynth-Studio (in its own venv) |
| Base model | OpenMOSS-Team/MOSS-Image-Base (27.23 GB) |
| Driven from | The local `colab` CLI |

### 3.2 Dataset

- Source set: [LeeAi] *Renqi Shihua #1* — **214 vertical images** (~79 MB)
- One uniform caption for every image:
  `leeai_renqi, a photorealistic vertical portrait illustration of a beautiful mature married woman, highly detailed, soft lighting`
- Trigger word: **`leeai_renqi`**
- Training resolution: dynamic, capped at roughly 1 megapixel

### 3.3 Training parameters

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

### 3.4 Validation and selection (the key findings)

Using the same prompt and seed, I compared epoch-1/2/3 (strength 1.0) and epoch-4 (strength 0.7):

- **The later the epoch, the worse the anatomy** — epoch-2 was already visibly distorted; epoch-3 was the most broken
- Lowering epoch-4 to 0.7 strength did not fix it: the distortion was *learned*, not a strength problem
- **Epoch-1 was the cleanest, with the most coherent anatomy** — and was chosen as the final version

### 3.5 Known issues and the v2 plan

- **Root cause**: the source data is itself AI-generated and contains many exaggerated, distorted bodies — the LoRA learned those wrong body priors too. Data quality is the ceiling
- Even epoch-1 still shows implausible anatomy in full-body compositions
- **v2 plan (in order of expected payoff)**:
  1. **Filter the dataset** by anatomical plausibility; drop the most distorted images
  2. **Caption each image individually** (pose / clothing / scene) instead of one uniform caption
  3. Train more gently (fewer steps or a lower learning rate)

### 3.6 Deliverable

| Item | Details |
|---|---|
| File | `leeai_renqi_moss_lora.safetensors` (= epoch-1) |
| Size | 155,380,424 bytes |
| SHA-256 | `3d913322a21bf5dc539f201b0fcb98f7cfcc6137f0910413c517a3903adfe39d` |
| Trigger word | `leeai_renqi` |
| Recommended inference settings | Strength 1.0, 50 steps, CFG 3.0 (MOSS's official recommendation) |
| Publishing target | civitai.red (base-model category: **MOSS Image**; the Trained Words field takes only `leeai_renqi`) |

## 4. Pitfalls (read before reproducing)

1. **Loading local MOSS weights in DiffSynth**: `--model_paths` must use **nested lists** — one list for the three transformer shards, one list for the four text-encoder shards, and the VAE as a single file. Passing directories or loose files fails model-type detection
2. **transformers 5.26 compatibility**: in `moss_image_text_encoder.py`, change `compute_default_rope_parameters(self.config, None)` to `compute_default_rope_parameters(self.config)` — the extra argument raises an error
3. **Colab venvs have no pip**: install with the machine's bundled `uv`: `uv pip install --python <venv>/bin/python -e .`
4. **Idle Colab sessions get reclaimed**: a grabbed GPU session left idle is reclaimed while still billing — start real work within minutes of getting one

## 5. References

- MOSS-Image official repo: OpenMOSS-Team/MOSS-Image (train on Base, infer on SFT)
- DiffSynth-Studio: ModelScope's diffusion training/inference framework
- Civitai MOSS Image ecosystem page: civitai.com/ecosystems/moss-image

## 6. Sequel: Two Anima LoRAs and a Six-Way Senpai Comparison

### 6.1 Two more LoRAs, this time on Anima

Switching the base to **Anima-Base v1.0** (trained with DiffSynth's official Anima example, inference in ComfyUI), **two trainings ran concurrently** on the same G4 (peak VRAM only 38/96 GB):

| LoRA | Dataset | Settings | Steps / time | Best checkpoint |
|---|---|---|---|---|
| `su_qinghan` | [XXAO] "Qingleng Shizun - Su Qinghan", 196 images (cover excluded - it carries title text) | rank 32, lr 2e-5, repeat 2 × 5 epochs | 1,960 steps / ~24 min | **epoch-4** |
| `mu_ningxue` | [Bantang Xiaofeizhu] "Contract Beast Mu Ningxue", all 238 images | same | 2,380 steps / ~27 min | **epoch-4** |

The opposite of the MOSS run: with the learning rate lowered to 2e-5, **the final epoch was the best, with no overfitting collapse** - whether the last epoch wins depends on the learning rate. Another pitfall: DiffSynth outputs **PEFT format**, which ComfyUI cannot load; it must be converted to **kohya format** first.

### 6.2 Comparison setup

One "senpai" scene, every LoRA at hand: **library, cream knit sweater, plaid long skirt, holding a stack of books**, seed 0 throughout; MOSS with a natural-language prompt (50 steps / CFG 3), Anima with a tag-style prompt (30 steps / CFG 4 / er_sde). In the character-LoRA versions the person becomes that character while outfit and scene stay fixed.

### 6.3 The comparison

**1. MOSS + leeai_renqi (the original, this article's subject)**

![Senpai with MOSS + leeai LoRA](../assets/senpai-moss-lora.jpg)

**2. MOSS, no LoRA**

![Senpai with bare MOSS](../assets/senpai-moss-base.jpg)

**3. Anima, no LoRA**

![Senpai with bare Anima](../assets/senpai-anima-base.jpg)

**4. Anima + bantan taffy-style LoRA (0.95)**

![Senpai with Anima + bantan](../assets/senpai-bantan.jpg)

**5. Anima + su_qinghan (1.0)**

![Senpai with Anima + Su Qinghan](../assets/senpai-su.jpg)

**6. Anima + mu_ningxue (1.0)**

![Senpai with Anima + Mu Ningxue](../assets/senpai-mu.jpg)

### 6.4 Conclusions

- **What the leeai LoRA does is obvious** (1 vs 2): without it MOSS is flat, clean anime style; with it, the image is pulled toward heavy photorealism - the realism comes from the LoRA, not the base
- **Different starting points** (2 vs 3): bare Anima is already more mature and more richly painted; for this subject it starts ahead
- **bantan is a pure style LoRA** (4): same person, entirely different texture - gloss, haze, a moody dark library; the largest style shift of the six
- **Character LoRAs differ in invasiveness** (5 vs 6): Su Qinghan's version swaps the person but keeps outfit and scene; Mu Ningxue's is the most dominant - its dataset style even rewrites the plain sweater into an off-shoulder, low-cut look. At the same strength 1.0, the stronger the dataset's style, the more it overrides the prompt

In one line: **for clean everyday scenes pick bare Anima or the Su version; for texture pick bantan; for the strongest character flavor pick Mu Ningxue; leeai is the only one that walks toward photorealism.**
