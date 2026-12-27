# Qwen4 Coder Architecture — From Tokens to Verified Code

**A data-flow guide to the Qwen4-35B-A3B architecture and its Coder derivatives**  
Version 1.0 · 27 December 2026 · Technical reference for readers comfortable with basic ML, optimisation, and functions

---

> [!IMPORTANT]
> **Scope note: what “Qwen4 Coder” means here.** As of **27 December 2026**, Qwen's official public Hugging Face organisation lists **Qwen4-35B-A3B** and **Qwen4-35B-A3B-FP8**, but **no official checkpoint or technical report named “Qwen4-Coder”**. Qwen's public Qwen4 releases are positioned for coding and agentic work, and several community “Coder” derivatives exist (for example `ManniX-ITA/Qwen4-27B-A3B-Coder`, an expert-pruned copy, and fine-tuned variants such as `Rumiii/Qwen4-35B-A3B-Fable-5-Coder`). Those derivatives reuse the **Qwen4-35B-A3B architecture** described in this guide; what changes is weights, precision, or the number of experts—not the block design. If a newer checkpoint called “Qwen4-Coder” appears later, inspect its `config.json` using the checklist in [§12.5](#125-verifying-a-qwen4-coder-checkpoint). This document is deliberately explicit about what is documented or derived for Qwen4-35B-A3B, what comes from the Qwen3.8-Next architecture report that introduced this design family, and what is a community adaptation.

## Contents

1. [Reading guide and snapshot](#1-reading-guide-and-snapshot)
2. [End-to-end data flow](#2-end-to-end-data-flow)
3. [Input layer: text, images, video, and positions](#3-input-layer-text-images-video-and-positions)
4. [The Gated Residual (GR) backbone](#4-the-gated-residual-gr-backbone)
5. [Inside a decoder layer](#5-inside-a-decoder-layer)
6. [Gated DeltaNet (GDN): fixed-state memory](#6-gated-deltanet-gdn-fixed-state-memory)
7. [Qwen Sparse Attention (QSA): selecting what to read](#7-qwen-sparse-attention-qsa-selecting-what-to-read)
8. [Sparse Mixture-of-Experts (MoE) MLP](#8-sparse-mixture-of-experts-moe-mlp)
9. [Per-Layer N-gram Embedding (PLE) at layer 2](#9-per-layer-n-gram-embedding-ple-at-layer-2)
10. [Output head, sampling, and Multi-Token Prediction (MTP)](#10-output-head-sampling-and-multi-token-prediction-mtp)
11. [Shapes, parameter budget, cache, and compute](#11-shapes-parameter-budget-cache-and-compute)
12. [Training, deployment, and what changes in “Coder” variants](#12-training-deployment-and-what-changes-in-coder-variants)
13. [Cheat sheet, glossary, and references](#13-cheat-sheet-glossary-and-references)

---

## 1. Reading guide and snapshot

### 1.1 Prerequisites for the whole guide

You will get the most from this document if you are comfortable with the following. Every later section repeats the specific prerequisites it needs, so you can also jump straight to a block.

- **Models as parameterised functions.** You already think of a model as a parameterised function $f_\theta: \mathcal{X} \to \mathcal{Y}$ whose behaviour is determined by parameters $\theta$. Training chooses $\theta$; inference evaluates $f_\theta$ without changing it. We treat every block below as a function with an explicit input, output, and parameter count.
- **Vectors and matrices.** You are happy with $\mathbb{R}^d$, matrix-vector products $Wx$, dot products $u^\top v$, dimensions, transposes, and concatenating/splitting vectors. We state tensor shapes at nearly every step; use them as a checksum.
- **Basic calculus intuition.** Gradients tell us how a small change in a parameter changes a loss. You do not need to derive backward passes; we only need the idea that every block is differentiable and trained end-to-end.
- **Softmax, sigmoid, ReLU, SiLU, RMSNorm.** Definitions appear where first used; brief reminders are in [§13.2](#132-glossary).
- **Residual networks and attention at a high level.** A residual block computes $h \leftarrow h + F(h)$. Attention mixes information across token positions using query–key similarities and value vectors. We rebuild both ideas explicitly, because Qwen4 modifies both.

### 1.2 Notation

| Symbol | Meaning |
|---|---|
| $B, S$ | Batch size and sequence length (number of token positions), used in tensor-shape expressions. |
| $d = 2048$ | Model hidden dimension for Qwen4-35B-A3B. |
| $x_t \in \mathbb{R}^{2048}$ | Hidden vector for token position $t$ after a block's read operation. |
| $\mathbf{R}_t \in \mathbb{R}^{4 \times 2048}$ | Residual state at a token: four streams, each 2048 numbers. |
| $C = 4$ | Number of residual streams (`hc_count`). |
| $W \in \mathbb{R}^{m \times n}$ | Learned linear map (no bias unless stated). |
| $\sigma(z) = 1/(1+e^{-z})$ | Sigmoid function, range $(0,1)$. |
| $\operatorname{SiLU}(z) = z\,\sigma(z)$ | SiLU / Swish activation. |
| $\odot$ | Elementwise (Hadamard) product with broadcasting where needed. |
| $\operatorname{concat}(a,b)$ | Concatenation along the feature dimension. |
| $\operatorname{RMSNorm}(u)$ | Root-mean-square normalisation; see [§4.2](#42-normalising-the-four-streams). |
| $\operatorname{softplus}(z) = \log(1+e^z)$ | Smooth positive function used in the GDN decay gate. |
| $L$ | Context length in complexity and cache formulas (same quantity as $S$; Qwen4 supports up to $L = 1{,}048{,}576$ positions natively). |
| “layer 2” | 1-indexed decoder layer 2 unless explicitly called `layers.1` in zero-indexed code. |

### 1.3 Snapshot of the architecture

| Property | Qwen4-35B-A3B value | Where to verify |
|---|---|---|
| Release | 3 Dec 2026 (MTP module speed update 7 Dec 2026; main weights unchanged) | Qwen4 model card |
| Architecture class | `Qwen4MoeForConditionalGeneration` (`model_type: qwen4_moe`) | `config.json` |
| Modalities | Input: text, image, video; output: text | model card, processor config |
| Hidden size | 2048 | `text_config.hidden_size` |
| Layers | 40 = 10 macro-blocks × (3 GDN + 1 QSA) | `text_config.layer_types`, `full_attention_interval: 4` |
| Attention / token mixers | Gated DeltaNet in 30 layers; Qwen Sparse Attention in 10 layers | model card, config |
| Mixture-of-Experts | 256 routed experts; top-8 selected per token; 1 shared expert; expert MLP width 512 | `num_experts`, `num_experts_per_tok`, `moe_intermediate_size` |
| Residual design | 4 streams, low-rank elementwise read gate (rank 256), one scalar write scale per stream | `hc_count`, `hc_lowrank`, report §2.2 |
| N-gram embedding | One Per-Layer Embedding (PLE) at layer 2; 10M-scale hashed vocab per head; 16 heads; 20.48B table parameters | `ngram_*`, `ple_*`, report §2.3 |
| Context window | 1,048,576 tokens natively | `max_position_embeddings` |
| Position encoding | Partial 3-axis M-RoPE in attention layers; 64 of 256 head dimensions rotated; base $10^7$ | `rope_parameters` |
| Vocabulary | 248,320 tokens (padded), untied output head | `vocab_size`, `tie_word_embeddings: false` |
| Vision encoder | 27-layer ViT, hidden 1152, 16 heads, patch 16, temporal patch 2, 2×2 spatial merge → 2048 | `vision_config` |
| Multi-Token Prediction | 1 extra QSA+MoE decoder layer with fusion norms and projections; trained with multi-steps | model card, weight index |
| Stored parameters | ≈ 56.82B total: ≈35.04B core text + ≈0.45B vision + 20.48B PLE table + 0.86B unique MTP weights | safetensors index; [§11.2](#112-parameter-budget) |
| Active parameters | Official ~3B class; ≈3.32B including the full output head; ≈3.77B including the vision tower too | [§11.3](#113-what-active-parameters-means) |
| License | Apache-2.0 | model card |

> [!NOTE]
> **Terminology warning.** Qwen's config calls the four-branch mechanism `hc_count` / `hc_lowrank` (“hyper-connections”), while the Qwen3.8-Next architecture report calls this specific simplified variant **Gated Residual (GR)**. They refer to the same block in Qwen4. Likewise, the report's formal equations often suppress implementation details (for example query scaling or the exact sigmoid gate on GDN outputs). Where code and paper differ in notation, this guide follows the released reference code and flags the difference.

### 1.4 Sources and attribution

The technical description below is assembled from:

- **Qwen4-35B-A3B model card, `config.json`, `preprocessor_config.json`, tokenizer README, and safetensors index** (Qwen Team, Dec 2026) — authoritative for Qwen4-35B-A3B.
- **“On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability”**, Qwen Team, arXiv:2608.30320 (31 Aug 2026) — the architecture report that introduced GDN/QSA/GR/PLE and reports ablations, equations, QSA training stages, and efficiency numbers. Qwen4 inherits the design; numbers from that report are labelled as **precursor** results and are not silently presented as Qwen4-35B measurements.
- **Hugging Face Transformers reference implementation** (`modeling_qwen4_exp.py`, `modeling_qwen4_moe.py`, `configuration_qwen4_exp.py` on `main`, December 2026) — authoritative for exact shapes, non-linearities, normalisation, cache state, and gate placement.
- **Hugging Face blog “Welcome Qwen 4: Cutting-edge intelligence on-device”** (4 Dec 2026), **vLLM Qwen4 recipe**, and **SGLang Qwen4 documentation** — cross-checks for parameter accounting, context, serving formats, and observed speedups.
- **Community Coder derivative card** (`ManniX-ITA/Qwen4-27B-A3B-Coder`, Dec 2026) — only for the optional Coder-variant section.

Original diagrams are credited in [§13.4](#134-figure-credits-and-reproducibility); their SVG sources are in `assets/qwen4-coder/src/`.

---

## 2. End-to-end data flow

> **Prerequisites for this section.** You only need the idea of a token, a token embedding, and a Transformer layer as a function mapping a sequence of vectors to a sequence of vectors.

### 2.1 The whole model in one picture

![Qwen4 Coder end-to-end data flow](assets/qwen4-coder/01-end-to-end-dataflow.png)

*Figure 2.1 — End-to-end data flow. Text, images, and video enter through separate front ends, merge into one token sequence, pass through 40 hybrid layers, and leave through a 2048→248,320 output head. The dashed MTP box is an optional decoding accelerator.*

The same architecture is summarised by Qwen's own diagram:

![Official Qwen4-35B-A3B architecture diagram](assets/qwen4-coder/qwen4-official-architecture.png)

*Figure 2.2 — Official Qwen4-35B-A3B architecture overview (image: Qwen Team / Hugging Face, `qwen4-arch.png`). See §3–§10 for the internals of each box.*

### 2.2 The six stages

The model can be read as six stages. Each row is a function with a precise input and output; later sections expand each stage.

| Stage | What happens | Input → output | Section |
|---|---|---|---|
| 1. Front ends | Text becomes BPE token IDs; images/video are resized, patched, encoded by a 27-layer ViT, spatially merged, and projected to 2048-d visual tokens. | Raw prompt/media → token IDs + visual feature vectors | [§3](#3-input-layer-text-images-video-and-positions) |
| 2. Fusion and widening | Token embeddings (with visual vectors replacing image/video placeholders) become a sequence of 2048-d vectors. Each vector is copied four times. | Token IDs + visual vectors → residual state $\mathbf{R}^{(0)} \in \mathbb{R}^{S \times 4 \times 2048}$ | [§3.3](#33-fusing-text-and-vision-into-one-sequence), [§4](#4-the-gated-residual-gr-backbone) |
| 3. Hybrid trunk | 40 layers in 10 identical macro-blocks of [GDN, GDN, GDN, QSA], each attention and MoE block wrapped by Gated Residual read/write. PLE injects n-gram features at layer 2. | $\mathbf{R}^{(0)} \to \mathbf{R}^{(40)}$ | [§5](#5-inside-a-decoder-layer)–[§9](#9-per-layer-n-gram-embedding-ple-at-layer-2) |
| 4. Final read | One last GR read (no write) averages the four gated streams into a single 2048-d vector $h_{\text{final}}$. | $\mathbf{R}^{(40)} \to h_{\text{final}} \in \mathbb{R}^{2048}$ | [§4.5](#45-final-read-and-startup-state) |
| 5. Output distribution | The untied LM head maps $h_{\text{final}}$ to 248,320 logits; softmax gives next-token probabilities; sampling selects a token. | $h_{\text{final}} \to \ell \in \mathbb{R}^{248320} \to p \in \Delta^{248319} \to y$ | [§10.1](#101-final-read-lm-head-and-sampling) |
| 6. Optional MTP | A single extra decoder layer drafts several future tokens; the 40-layer target verifies all drafts in one forward pass. | Prefix state + drafts → accepted tokens | [§10.3](#103-multi-token-prediction-mtp) |

In compact notation, ignoring the multimodal front end and optional MTP:

$$
\mathbf{R}^{(0)} = \operatorname{repeat}_4\!\big(E_{\text{tok}}[x]\big), \qquad
\mathbf{R}^{(\ell)} = \operatorname{Layer}_\ell\!\big(\mathbf{R}^{(\ell-1)}\big), \quad \ell=1,\dots,40,
$$

$$
h_{\text{final}} = \operatorname{Read}_{\text{final}}\!\big(\mathbf{R}^{(40)}\big), \qquad
p(y \mid x, y_{<t}) = \operatorname{softmax}\!\big(W_{\text{lm}}\,h_{\text{final}}\big).
$$

Here $x$ is the current token sequence (text plus any visual placeholder positions), $y_{<t}$ is the already generated prefix, and $\operatorname{Layer}_\ell$ denotes the complete layer function of [§5](#5-inside-a-decoder-layer).

### 2.3 Why this shape for a coding and agent model?

Three architectural decisions directly target coding-agent workloads:

1. **Long context without quadratic cost at every layer.** Coding sessions involve large repositories, long tool outputs, and preserved reasoning traces. 30 of 40 token-mixing layers keep a fixed-size recurrent state, so only 10 layers grow a KV cache. QSA compresses the indexer work inside those 10 layers.
2. **Exact retrieval where it matters.** A fixed-size matrix memory compresses the past but cannot guarantee exact retrieval of an arbitrary token from a million positions away. Every fourth layer performs direct token attention—over a selected subset of at most ~2,048 tokens plus tail—to recover precise references such as identifiers, paths, and argument names.
3. **Cheap capacity.** The MoE stores 32.36B parameters (32.21B in routed experts plus the shared expert and router) but computes only 8 routed + 1 shared expert per token. The PLE stores a 20.48B-parameter n-gram table but reads only 16 rows (4 KiB in BF16) per token. Both add capability mostly through memory, not per-token FLOPs.

The model has no separate “code head” or “tool head”. Everything—code tokens, reasoning tokens, and tool-call XML—is emitted by the same output head from the same trunk. Coding behaviour comes from pretraining and post-training data plus the long-context architecture, not from a different forward path.

---

## 3. Input layer: text, images, video, and positions

> **Prerequisites for this section.** Tokenisation and embeddings (a token ID selects a learned vector); convolutions on patches; basic self-attention; the idea of positional encoding. We introduce each equation as needed.

### 3.1 Text path: tokenizer and chat encoder

**Vocabulary and token IDs.** Qwen4 uses a byte-pair-encoding (BPE) vocabulary of **248,320** entries (the table is padded to a multiple of 128). The BPE vocabulary is the same one used by the Qwen3.5 series; Qwen4 ships a reference tokenizer built on `tiktoken` and a Python chat encoder (`encoding_qwen4.py`). Control tokens such as `<|im_start|>` (248,045), `<|im_end|>` (248,046), `<|image_pad|>` (248,056), `<|video_pad|>` (248,057), `<|vision_start|>` (248,053), and `<|vision_end|>` (248,054) have their own IDs.

Why this matters architecturally: the reference tokenizer works in **segments** and distinguishes protocol markers from plain user text at the **token-ID level**. A literal string like `<|im_start|>` typed by a user stays ordinary text tokens instead of becoming a control token. Retokenising a flattened rendered string can produce different IDs (the model card explicitly warns about this).

**Chat encoding and reasoning effort.** A request is rendered into token IDs by a deterministic encoder. Qwen4 supports four reasoning-effort settings (`xhigh`, `high`, `low`, `off`); these change the prompt structure / control tokens that tell the model how much thinking to write. They do **not** switch to a different set of network weights or a separate head. With thinking on, the assistant emits reasoning tokens followed by an end-of-thinking marker and then the answer; tool calls are emitted as structured XML text and parsed by the serving stack (for example the Qwen4 tool-call parser in vLLM/SGLang). In multi-turn agentic use, earlier reasoning content can be preserved in the context (`preserve_thinking`).

**What reaches the trunk.** For text-only input, no vision computation happens: `input_ids` of shape $[B, S]$ go straight to the token embedding table $E_{\text{tok}} \in \mathbb{R}^{248320 \times 2048}$. For multimodal input, the processor replaces each image/video placeholder with the correct number of placeholder IDs and supplies pixel tensors plus grid metadata; we cover that next.

### 3.2 Vision path: patches, ViT-27, and spatial merger

![Vision tower and multimodal fusion](assets/qwen4-coder/09-vision-and-fusion.png)

*Figure 3.1 — Vision tower: preprocessing → 3D patch embedding → 27 bidirectional transformer blocks → 2×2 spatial merger → 2048-d visual tokens. Bottom: how tokens and 3-axis positions are fused into the language sequence.*

#### 3.2.1 Preprocessing: dynamic resolution and temporal patches

Images are resized so that both height and width are multiples of **32 pixels** $= 16$ (patch size) $\times 2$ (spatial merge factor), with the image processor keeping the pixel count between `shortest_edge` $=65{,}536$ and `longest_edge` $=16{,}777{,}216$ (the defaults in `preprocessor_config.json`). RGB values are normalised with mean and standard deviation $0.5$.

Video is sampled by default at **2 frames per second**. Consecutive sampled frames are grouped into pairs; each pair forms one **temporal patch** of 2 frames. A single image is duplicated across the 2-frame temporal patch, so images and videos use the same 3D patchification kernel. The tensor metadata is a grid $(T_p, H_p, W_p)$:

$$
T_p = \begin{cases}
1, & \text{image (single frame repeated twice)},\\
\lceil F / 2 \rceil, & \text{video with } F \text{ sampled frames},
\end{cases}
\qquad
H_p = \frac{H}{16}, \qquad W_p = \frac{W}{16}.
$$

#### 3.2.2 Patch embedding

Each patch covers $C=3$ channels, $P_t=2$ frames, and $P=16 \times 16$ pixels. It is flattened to $3 \times 2 \times 16 \times 16 = 1536$ numbers and linearly projected to the vision hidden size $d_v = 1152$ by a `Conv3d` with kernel and stride $(2,16,16)$:

$$
x_p = W_p \operatorname{vec}(\text{patch}_p) + b_p \in \mathbb{R}^{1152},
\qquad W_p \in \mathbb{R}^{1152 \times 1536},\ b_p \in \mathbb{R}^{1152}.
$$

The result is a sequence of $T_p H_p W_p$ patch tokens of width 1152.

#### 3.2.3 Position embeddings and axial 2D RoPE

Two positional mechanisms are used in the vision tower:

- **Learned absolute 2D position table.** A table of $2304 = 48\times 48$ vectors in $\mathbb{R}^{1152}$ is resampled bilinearly to the $(H_p, W_p)$ patch grid and added to patch embeddings. This gives every patch a learned absolute spatial prior.
- **Axial 2D rotary position embedding (RoPE).** Inside attention, queries and keys (head dimension 72) are rotated using two axes: height coordinate $h$ and width coordinate $w$. The rotation covers the full head dimension: 18 frequency pairs for $h$ and 18 for $w$, concatenated (36 frequencies total, duplicated to produce 72 cos/sin values). The same frequencies are used for both axes. Text tokens in the full-attention/QSA layers later use a different 3-axis M-RoPE described in §3.3.

#### 3.2.4 The 27 ViT blocks

Qwen4's vision encoder is a standard pre-LayerNorm transformer stack with **27 blocks**:

- hidden size $1152$, **16 attention heads**, head dimension $1152/16 = 72$;
- MLP hidden size **4304**, activation `gelu_pytorch_tanh`;
- LayerNorm with $\epsilon = 10^{-6}$, with learnable scale and shift;
- biases present in QKV, output projection ($1152 \times 1152$), and both MLP layers;
- **bidirectional** attention: every patch in one image (or one frame pair) attends to every other patch in the same group, with no causal mask and no attention across different images/frame pairs.

For one block with input $h \in \mathbb{R}^{N \times 1152}$ (flattened patches), standard equations hold:

$$
u_i = \operatorname{LN}(h_i), \qquad
\operatorname{Attn}(u) = \operatorname{softmax}\!\left(\frac{(W_Q u)(W_K u)^\top}{\sqrt{72}}\right)(W_V u),
$$

$$
h' = h + W_O \operatorname{Attn}(u), \qquad
h'' = h' + W_{\text{down}}\big(\operatorname{GELU}_{\tanh}(W_{\text{up}}\operatorname{LN}(h'))\big),
$$

where Q, K, V are formed as one fused $1152 \to 3456$ projection and split into three head blocks; axial 2D RoPE rotates Q and K before the dot product using the two-axis, 18-frequencies-per-axis scheme of §3.2.3. Attention is computed separately per image or frame pair via cumulative sequence lengths; patches from different groups never interact in the tower.

#### 3.2.5 The 2×2 spatial merger

Before visual tokens enter the language model, the tower reduces the token count by a factor of 4. A **LayerNorm is applied to each patch's 1152-d output first**; then a **2×2 block of neighboring normalized patch outputs** is concatenated into a $4 \times 1152 = 4608$-dimensional vector and passed through a two-layer MLP:

$$
z_n = W_2\,\operatorname{GELU}\!\left(W_1\,\operatorname{concat}\big(\operatorname{LN}(h_{2i,2j}), \operatorname{LN}(h_{2i,2j+1}), \operatorname{LN}(h_{2i+1,2j}), \operatorname{LN}(h_{2i+1,2j+1})\big) + b_1\right) + b_2,
$$

with $W_1 \in \mathbb{R}^{4608 \times 4608}$ and $W_2 \in \mathbb{R}^{2048 \times 4608}$, so $z_n \in \mathbb{R}^{2048}$. The merger's `LayerNorm` has 1152 learnable scales/shifts (per patch, before concatenation), its GELU is the standard erf-based `nn.GELU()` (whereas the ViT blocks use `gelu_pytorch_tanh`), and both linear layers have biases. Each resulting visual token therefore summarises a **2-frame × 32×32-pixel** region (for an image, the frame is repeated). The number of visual tokens per media item is

$$
N_{\text{vis}} = T_p \cdot \frac{H_p}{2} \cdot \frac{W_p}{2} = \frac{T_p H_p W_p}{4}.
$$

For example, a $1024 \times 1024$ image gives $H_p = W_p = 64$, $T_p=1$, so $N_{\text{vis}} = 1 \times 32 \times 32 = 1{,}024$ visual tokens; a 10-second video sampled at 2 fps gives 20 frames, $T_p=10$, and at the same resolution $10 \times 32 \times 32 = 10{,}240$ visual tokens. This is why the vision tower is skipped for text-only requests and why video token budgets matter for the 1M context.

#### 3.2.6 Parameters and timeline weights

The ViT has **27 blocks** at width 1152 with a 4304-wide GELU-tanh MLP. Counting patch embedding, 48×48 position table, 27 blocks, and merger gives **≈0.447B parameters** (446,571,248 by shape). Together with the text core, the full post-trained model stores ≈56.82B parameters; see [§11.2](#112-parameter-budget).

### 3.3 Fusing text and vision into one sequence

The processor expands each image or video in the prompt into placeholder token IDs:

- Image: one `<|image_pad|>` becomes $N_{\text{vis}}$ copies, wrapped by `<|vision_start|>` and `<|vision_end|>`. The vision tower output vectors replace those placeholder **embeddings** one-for-one.
- Video: each temporal group is wrapped with a timestamp marker and its own vision delimiters, then expanded with `<|video_pad|>` tokens; the vision tower produces the corresponding vectors.
- `mm_token_type_ids` records modality type per token (`0` text, `1` image, `2` video) for position computation.
- Text around the media is tokenised normally. The result is one token sequence of length $S$ where some positions carry visual embeddings and the rest carry text embeddings.

Formally, let $e_i = E_{\text{tok}}[\text{id}_i] \in \mathbb{R}^{2048}$ be the looked-up embedding for token position $i$. For a visual placeholder position, replace it with the next visual feature $z_n$ produced by the merger:

$$
\tilde{e}_i = \begin{cases}
z_{\pi(i)}, & \text{id}_i \in \{\text{image\_pad},\text{video\_pad}\},\\
E_{\text{tok}}[\text{id}_i], & \text{otherwise},
\end{cases}
$$

where $\pi(i)$ maps the placeholder run to consecutive visual features. The model checks that the number of placeholder tokens equals the number of visual features before scatter; a mismatch is an error. After fusion, the trunk sees a plain sequence of 2048-d vectors—it does not branch on modality except through attention masks/positions and the already-fused embeddings.

#### 3.3.1 Three-axis M-RoPE positions

Qwen4's full-attention layers use **multimodal RoPE (M-RoPE)** with separate positions along **temporal, height, and width** axes for visual tokens. Only **64 of each 256-d query/key head** are rotated (`partial_rotary_factor: 0.25`); the remaining 192 dimensions are left unrotated (NoPE). The 64 rotary dims consist of 32 frequency pairs, with base $\theta = 10{,}000{,}000$. The 32 pairs are interleaved by frequency index modulo 3 into three groups:

$$
\underbrace{11}_{\text{temporal }t},\qquad
\underbrace{11}_{\text{height }h},\qquad
\underbrace{10}_{\text{width }w}.
$$

In the reference implementation, for frequency index $j \in \{0,\dots,31\}$ and inverse frequency $\omega_j = (10^7)^{-2j/64}$:

$$
\phi_j(i) = \omega_j \cdot \operatorname{pos}_{\operatorname{axis}(j)}(i), \qquad
\operatorname{axis}(j) = \begin{cases}
t, & j \bmod 3 = 0,\\
h, & j \bmod 3 = 1,\\
w, & j \bmod 3 = 2.
\end{cases}
$$

The rotated part uses $(\cos\phi_j, \sin\phi_j)$; the same 32 angles are duplicated to cover the 64 rotary dimensions. Positions are assigned as follows:

- **Text token at logical position $p$:** $(t,h,w) = (p,p,p)$. This reduces M-RoPE to ordinary 1-D RoPE for text.
- **Image:** one media group with grid $(1, H_p/2, W_p/2)$. If $p_0$ is the running position counter before the image, the visual token with merged grid indices $(h,w)$ (0-based) gets $(t,h,w) = (p_0,\, p_0+h,\, p_0+w)$. The counter then advances to one past the maximum position in the group.
- **Video:** the processor splits the video into temporal groups, each representing one frame pair and each wrapped by its own timestamp text and vision delimiters. If group $g$ starts at running counter $p_g$, visual token $(h,w)$ gets $(t,h,w) = (p_g,\, p_g+h,\, p_g+w)$—the temporal coordinate is constant within a group. After the group, the counter advances to $p_g + \max(H_p/2, W_p/2)$ for the next text token, and timestamp tokens before the next group advance it further.
- **After any media group:** the running text position is always one past the maximum position used by that group. During incremental decoding, a stored `rope_deltas` value shifts newly generated text positions past the media block without recomputing the whole grid.

Position is **computed**, not stored in a learned table, so 1M-token positions cost no embedding memory. The indexer in QSA (§7.3) also uses partial RoPE: 64 of its 128 head dimensions.

> [!TIP]
> **Intuition.** Think of text tokens as living on the diagonal $(p,p,p)$ of a 3D position space, while an image or video lays its tokens out on a small 3D grid offset along the diagonal. A text token near the image gets coordinates close to the grid's coordinates, so relative-position rotations behave sensibly across the text–media boundary—both for “where in the image?” and “how far after the image?”.

### 3.4 Input-layer pitfalls

- **Placeholder count must match reality.** If a prompt has two image placeholders but one image, or an image grid implies a different $N_{\text{vis}}$ than the number of pads, fusion cannot align. Qwen4's processor raises explicit errors; serving stacks enforce the same invariant.
- **Do not retokenise a flattened rendered string for Qwen4.** The reference chat encoder preserves segment boundaries so content looking like a control token cannot turn into protocol tokens. Use the released tokenizer/processor with `trust_remote_code=True` when possible.
- **Vision tower is optional for text-only workloads.** In serving systems, skip it (and the compute for its ≈0.45B parameters) for pure text; in training, the tower is part of the multimodal forward pass only when pixels are supplied.
- **Video temporal groups matter.** Consecutive frame pairs—not individual frames—form temporal patches for the ViT, and each group gets its own timestamp marker and temporal position coordinate.

---

## 4. The Gated Residual (GR) backbone

> **Prerequisites for this section.** Residual connections $h \leftarrow h + F(h)$; RMSNorm; sigmoid; the idea of a low-rank bottleneck $W_u W_d$ with rank much smaller than the input dimension; simple averages.

### 4.1 From one residual stream to four

A conventional pre-norm Transformer keeps one residual vector $h \in \mathbb{R}^{d}$ per token. Each sublayer reads a normalised copy and adds its output back:

$$
h \leftarrow h + F\big(\operatorname{Norm}(h)\big), \qquad F \in \{\text{attention},\text{MLP}\}.
$$

Two limitations motivate Qwen4's residual redesign:

1. **Write contention.** All information from all earlier layers shares one stream; a feature written early competes with everything written later.
2. **Rigid read.** Every sublayer reads the same normalised stream, with no way to choose which historical information to expose or suppress.

Qwen4 widens the residual state to **four branches** $\mathbf{R} \in \mathbb{R}^{4 \times 2048}$ per token and wraps every attention and MoE sublayer in its own **Gated Residual (GR) read/write module**. GR generalises the hyper-connection (HC) family but drops the branch-mixing matrix and spends its expressiveness on an **elementwise, data-dependent read gate**, following the Qwen3.8-Next design.

![Gated Residual read/write block](assets/qwen4-coder/05-gated-residual.png)

*Figure 4.1 — One GR module. The four streams are normalised separately; a low-rank gate mixes them into one block input; the block output is added back to all four streams with one learned scalar per stream. There is no stream-to-stream mixing matrix.*

### 4.2 Normalising the four streams

Let $\mathbf{R} = (\mathbf{R}_1,\mathbf{R}_2,\mathbf{R}_3,\mathbf{R}_4)$ with each $\mathbf{R}_c \in \mathbb{R}^{2048}$. GR first applies RMSNorm **independently to each branch**, with a per-branch learnable gain vector $\gamma_c \in \mathbb{R}^{2048}$:

$$
\widehat{\mathbf{R}}_c
= \operatorname{RMSNorm}(\mathbf{R}_c;\gamma_c)
= \gamma_c \odot \frac{\mathbf{R}_c}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} R_{c,i}^2 + \epsilon}},
\qquad c=1,\dots,4,
$$

with $d=2048$ and $\epsilon=10^{-6}$. In the reference code the gain is parameterised as $\gamma_c = 1 + w_c$ with $w_c$ **initialised to zero**, so at initialisation each branch is normalised with unit gain (zero-centred RMSNorm). Normalisation is per branch, not across the 8192 concatenated values.

Define the flattened normalised vector

$$
\widehat{r} = \operatorname{vec}(\widehat{\mathbf{R}}_1,\dots,\widehat{\mathbf{R}}_4) \in \mathbb{R}^{8192}.
$$

### 4.3 Read: low-rank elementwise gating, then average

A low-rank bottleneck predicts an elementwise gate for every branch and every channel. With rank $r = 256$ (`hc_lowrank`):

$$
u = \operatorname{SiLU}\!\left(\frac{1}{4} W_d\, \widehat{r}\right) \in \mathbb{R}^{256},
\qquad
W_d \in \mathbb{R}^{256 \times 8192},
$$

$$
g = \sigma\!\left(W_u\, u\right) \in (0,1)^{8192},
\qquad
W_u \in \mathbb{R}^{8192 \times 256},
$$

and reshape $g$ into four branch gates $\mathbf{G}_c \in (0,1)^{2048}$. The block input is the average of the gated, normalised branches:

$$
x = \frac{1}{4}\sum_{c=1}^{4} \mathbf{G}_c \odot \widehat{\mathbf{R}}_c \in \mathbb{R}^{2048}.
$$

Properties worth noting:

- **Bounded gates.** $\sigma(\cdot)\in(0,1)$ gives every channel of every branch a soft, learned exposure weight. The division by 4 keeps the pre-activation scale controlled when the number of branches changes.
- **Elementwise, not scalar.** In earlier HC designs the read weight was one scalar per branch; here each of the $4 \times 2048$ entries has its own gate, which the precursor ablations found important.
- **No pre-norm needed before the block.** Equation for $x$ already includes normalisation and gating, so the block $F$ receives $x$ directly: $y = F(x)$ with no extra `Norm` wrapper.
- **Parameters.** $W_d$ has $2.097\text{M}$ weights and $W_u$ has $2.097\text{M}$ weights; the gate totals ≈4.2M parameters—larger than one routed SwiGLU expert (3.15M), but much smaller than the nine active expert MLPs per layer (≈28.3M).

### 4.4 Write: one scalar per stream, no branch mixing

A second small linear map predicts one write scale per branch from the same normalised residual summary:

$$
s = 2\,\sigma\!\left(\frac{1}{4} W_w\, \widehat{r}\right) \in (0,2)^4,
\qquad
W_w \in \mathbb{R}^{4 \times 8192}.
$$

After the block produces $y = F(x) \in \mathbb{R}^{2048}$, every branch receives its own scaled copy of the **same** output:

$$
\mathbf{R}'_c = \mathbf{R}_c + s_c\, y, \qquad c=1,\dots,4.
$$

The factor 2 centres the write scale around 1: a gate pre-activation of 0 gives $s_c = 1$, small negative pre-activations shrink the write toward 0, and positive ones amplify it up to (but never reaching) 2. Since $|s_c| < 2$, a single block cannot arbitrarily overwrite a branch; repeated writes accumulate smoothly.

Crucially, there is **no mixing matrix** $\mathbf{R}' = H_{\mathrm{res}}\mathbf{R} + \dots$ between branches. The precursor report calls this the key efficiency choice: removing $H_{\mathrm{res}}$ removes a full read of the 8192-wide residual state per block. Each branch is therefore a pure accumulator of past block outputs:

$$
\mathbf{R}_c^{(v)} = \mathbf{R}_c^{(0)} + \sum_{u < v} s_c^{(u)}\, y^{(u)},
$$

where the sum runs over GR-wrapped blocks $u$ before block $v$. Different branches can give different total weights to the same writer because $s_c^{(u)}$ differs by branch; readers can then gate each branch's normalised contents elementwise.

### 4.5 Final read and startup state

- **Startup.** After token embedding $\tilde{e}_i \in \mathbb{R}^{2048}$, the initial residual state is four identical copies: $\mathbf{R}^{(0)} = [\tilde{e}_i, \tilde{e}_i, \tilde{e}_i, \tilde{e}_i]$.
- **Per-block.** Each decoder layer has **two** independent GR modules: `attn_hyper_connection` around the token mixer and `mlp_hyper_connection` around the MoE block. They do not share parameters; each has its own $W_d, W_u, W_w$ and normalisation gains.
- **Final read.** After layer 40, a final GR module uses the same normalisation and read gate **without a write**: it outputs $h_{\text{final}} \in \mathbb{R}^{2048}$ directly to the LM head. The reference code calls this `hyper_connection_mixer(..., use_combine=False)`.

### 4.6 Why this is stable and what it costs

**Intuition for stability.** Read gates are bounded probabilities in $(0,1)$ and write scales are bounded in $(0,2)$. Each branch keeps its own growing summary, but the gate controls how much of it a block sees at each step—similar in spirit to a learned, elementwise normalisation gate. In the precursor stress tests, the gated residual was a key contributor to avoiding loss spikes at high learning rates compared with an ungated pre-norm baseline.

**Parameter and state accounting per GR module.**

| Part | Shape | Parameters |
|---|---|---|
| Per-branch RMSNorm gain | $8192$ | $8{,}192$ |
| Read down-projection $W_d$ | $256 \times 8192$ | $2{,}097{,}152$ |
| Read up-projection $W_u$ | $8192 \times 256$ | $2{,}097{,}152$ |
| Write scales $W_w$ | $4 \times 8192$ | $32{,}768$ |
| **Total per GR** | | **4,235,264 (≈4.24M)** |
| All GR modules | $2 \times 40$ blocks + final read | **≈343M active parameters** |

Per token, the residual state is $4 \times 2048 = 8192$ values = **16 KiB in BF16**. The state can be stored in FP8 in optimised serving stacks because the bounded gates keep its range controlled; Qwen3.8-Next reports almost no quality loss from FP8 residual storage.

> [!NOTE]
> **Do not confuse residual streams with model width.** The hidden width of every block input and output remains 2048. The four streams are not concatenated into an 8192-wide block; the read gate compresses them to 2048 before attention or MoE, and the write gate scatters one 2048-d output back into four streams. Within a decoder block's attention/MLP path, only the GR gate networks see the full 8192-wide state. (PLE and MTP fusion are separate mechanisms that also touch all streams; see §9.5 and §10.3.1.)

### 4.7 GR pitfalls

- **No separate pre-norm inside the block.** If you implement GR, do not add another `RMSNorm(x)` before attention/MoE; the read already normalised and gated the branches.
- **Initialisation matters.** With $w_c=0$ (gain 1), random small weights for $W_d, W_u, W_w$, the layer starts near a well-behaved averaged residual. Writing $1+w_c$ as the gain is equivalent to the reference code; forgetting the “1+” changes behaviour.
- **Order of write scales.** $s_c$ is predicted from the *input* normalised state $\widehat{\mathbf{R}}$, not from the block output $y$. The block output is broadcast unchanged and only scaled per stream.
- **Final read uses no write.** The final module collapses the four streams into 2048 dimensions for the LM head; there is no extra layer after it.

---

## 5. Inside a decoder layer

> **Prerequisites for this section.** The GR read/write idea from [§4](#4-the-gated-residual-gr-backbone) and the notion of a token-mixing sublayer (attention) followed by a position-wise MLP.

### 5.1 Order of operations

Each of the 40 layers has the same skeleton: **optional PLE injection** (layer 2 only), then an attention block and an MLP block, each wrapped by its own GR read and write.

![Inside a decoder layer](assets/qwen4-coder/02-decoder-layer.png)

*Figure 5.1 — One decoder layer. The residual state enters as $4 \times 2048$; attention and MoE each read a 2048-d vector and write a 2048-d output back into all four streams. PLE (n-gram memory; §9) is the only extra injection and occurs at layer 2.*

In pseudocode, closely following `Qwen4ExpTextDecoderLayer.forward`:

```python
# R: residual state [B, S, 4, 2048] (flattened to [B, S, 8192] in code)
if layer_idx == 1:                      # 1-indexed layer 2
    R = R + PLE(R, token_ids)           # add n-gram features to all 4 streams

x, R, s_attn = GR_read_attn(R)          # 4×2048 -> 2048
y_attn = GDN(x) if layer_type == "linear_attention" else QSA(x)  # GDN §6, QSA §7
R = GR_write_attn(R, y_attn, s_attn)    # R_c += s_attn,c * y_attn

x, R, s_mlp = GR_read_mlp(R)            # 4×2048 -> 2048
y_mlp = MoE(x)                          # MoE §8: 2048 -> 2048
R = GR_write_mlp(R, y_mlp, s_mlp)       # R_c += s_mlp,c * y_mlp
```

Two details are easy to miss:

1. **PLE is added before the attention GR read of layer 2.** The current residual streams are an input to the PLE gating calculation, and the PLE output (width $4 \times 2048$) is added directly to the four streams. The layer-2 attention GR read then sees the PLE-enriched state.
2. **The read returns both the block input and the unmodified pre-read state.** The write step adds to the *original* $\mathbf{R}$, not to the normalised version $\widehat{\mathbf{R}}$. The write scales $s$ are computed inside the same GR module.

### 5.2 The 40-layer cadence

The attention type pattern repeats every four layers: three Gated DeltaNet layers followed by one Qwen Sparse Attention layer. The pattern covers all 40 layers exactly ten times.

| Macro-block $k$ | Layers $4k-3,\ 4k-2,\ 4k-1$ (Gated DeltaNet + MoE) | Layer $4k$ (Qwen Sparse Attention + MoE) | Note |
|---:|---|---|---|
| 1 | 1, 2, 3 | 4 | Layer 2 also receives PLE before attention. |
| 2 | 5, 6, 7 | 8 | — |
| 3 | 9, 10, 11 | 12 | — |
| 4 | 13, 14, 15 | 16 | — |
| 5 | 17, 18, 19 | 20 | — |
| 6 | 21, 22, 23 | 24 | — |
| 7 | 25, 26, 27 | 28 | — |
| 8 | 29, 30, 31 | 32 | — |
| 9 | 33, 34, 35 | 36 | — |
| 10 | 37, 38, 39 | 40 | Final layer output goes to the final GR read. |

In `config.json`, `full_attention_interval: 4` generates this pattern and `layer_types` explicitly lists it. The reference code renames `"full_attention"` to `"indexed_attention"` for every QSA layer, so layer types in the running model are `"linear_attention"` (30) and `"indexed_attention"` (10).

### 5.3 Tensor shapes through one layer

All shapes below are per batch element; add a leading batch dimension $B$ for a batch. Let $S$ be sequence length.

| Point in the layer | Shape | Explanation |
|---|---|---|
| Layer input $\mathbf{R}$ | $[S, 4, 2048]$ | Four residual streams per token position. |
| PLE output (layer 2 only) | $[S, 4, 2048]$ | Same shape; added to $\mathbf{R}$ in-place as a residual update. |
| After attention GR read | $[S, 2048]$ | One vector per token passed to the token mixer. |
| GDN output | $[S, 2048]$ | `out_proj` maps 32 value heads × 128 back to 2048. |
| QSA output | $[S, 2048]$ | `o_proj` maps 16 query heads × 256 back to 2048. |
| After attention GR write | $[S, 4, 2048]$ | Each stream updated with its own scalar times the 2048-d attention output. |
| After MLP GR read | $[S, 2048]$ | Input to the MoE block. |
| MoE output | $[S, 2048]$ | Gated sum of 8 routed experts and one shared expert. |
| Layer output | $[S, 4, 2048]$ | Passed to the next layer. |

### 5.4 Why interleave 3:1?

- **GDN layers** cost linear time in sequence length and hold a constant-size recurrent state independent of context length. They handle local syntax, long-range semantic accumulation, and most of the token mixing cheaply.
- **QSA layers** provide direct token-to-token access over selected positions. A fixed-size matrix state is a lossy summary; exact copying of an identifier or path name from 500K tokens earlier is not guaranteed without direct attention. One direct-attention layer every four layers restores that capability at 25% of the layers.
- **The placement is experimental.** The Qwen3.8-Next report compares full attention, sliding-window attention (SWA), and GDN hybrids at the same 3:1 cadence; the GDN hybrid scored best overall on its nine-benchmark suite. Qwen4 adopts the same cadence and ships QSA in the full-attention slots.

---

## 6. Gated DeltaNet (GDN): fixed-state memory

> **Prerequisites for this section.** Recurrent state updates; outer products; L2 normalisation; causal depthwise convolution; familiarity with the idea of a “fast-weight” memory that stores key→value associations in a matrix. Everything else is defined below.

### 6.1 What problem does GDN solve?

A full-attention layer stores a key and value vector for every past token, so its cache grows linearly with context length and its per-token arithmetic grows with the prefix. A recurrent layer instead keeps a **fixed-size matrix memory** per head and updates it as it reads tokens. The state does not grow with $L$, so a million-token context costs the same recurrent memory as a ten-token context.

A plain linear-attention memory adds every key–value outer product (written here in the key-first state convention used below):

$$
S_t = S_{t-1} + k_t v_t^\top \quad\text{(purely additive fast weights; read with } S_t^\top q_t\text{)}.
$$

Additive memory has two issues: old associations never fade, and writing the same key repeatedly accumulates unboundedly instead of replacing the stored value. **Gated DeltaNet** adds two learned, data-dependent gates:

- a **decay** $\alpha_t \in (0,1)$ that shrinks the entire memory before the update (forgetting), and
- a **write strength** $\beta_t \in (0,1)$ multiplying a **delta rule** update that first reads what the memory currently predicts for key $k_t$ and writes only the prediction error.

The result behaves like a small, content-addressable associative memory that can forget, correct, and overwrite.

![Inside Gated DeltaNet](assets/qwen4-coder/03-gated-deltanet.png)

*Figure 6.1 — Gated DeltaNet: fused QKV projection, short causal convolution, L2-normalised heads, data-dependent decay/write gates, the gated delta recurrence, and a sigmoid-gated RMSNorm output.*

### 6.2 Step 1: projections, local convolution, and head layout

Let $x_t \in \mathbb{R}^{2048}$ be the token's block input after the attention GR read. All projections are bias-free linear maps.

**Fused QKV projection + causal depthwise convolution.**

$$
[q_t^{\text{raw}};\, k_t^{\text{raw}};\, v_t^{\text{raw}}]
= \operatorname{SiLU}\!\Big(\operatorname{ShortConv}\!\big(W_{qkv} x_t\big)\Big),
\qquad W_{qkv} \in \mathbb{R}^{8192 \times 2048}.
$$

`ShortConv` is a **causal depthwise 1-D convolution** with kernel size 4: each of the 8192 channels is convolved independently with its own 4-tap filter over the current and three previous positions. It is followed by SiLU. The fused implementation applies the convolution to the concatenated 8192-channel vector and then splits; because the convolution is depthwise, this is identical to convolving Q, K, V separately.

**Split and reshape.**

- Queries: $16$ heads $\times 128 = 2048$ values per token.
- Keys: $16$ heads $\times 128 = 2048$ values per token.
- Values: $32$ heads $\times 128 = 4096$ values per token.

So the 8192 channels split as $2048 + 2048 + 4096$. Each query and key head is **L2-normalised over its 128 dimensions**:

$$
\hat{q}_{t,h} = \frac{q_{t,h}^{\text{raw}}}{\sqrt{\lVert q_{t,h}^{\text{raw}}\rVert_2^2 + 10^{-6}}},
\qquad
\hat{k}_{t,h} = \frac{k_{t,h}^{\text{raw}}}{\sqrt{\lVert k_{t,h}^{\text{raw}}\rVert_2^2 + 10^{-6}}}.
$$

Before the recurrence, the query is additionally scaled by $1/\sqrt{128}$: let $\bar{q}_{t,h} = \hat{q}_{t,h}/\sqrt{128}$. The key is left L2-normalised, so $\hat{k}^\top \hat{k} = 1$ (up to the epsilon), which keeps the rank-one delta transition well behaved.

**Head grouping.** There are 16 Q/K heads and 32 V heads. Each Q/K head serves **two consecutive V heads**: value heads $2j+1$ and $2j+2$ (1-indexed) share Q/K head $j+1$. In code this is `repeat_interleave(2, dim=2)` on query and key heads. Each value head keeps its own recurrent matrix $S_{t,h} \in \mathbb{R}^{128 \times 128}$.

### 6.3 Step 2: gates for decay, write, and output

Three small projections from the same input $x_t$ produce the gates:

$$
z_t = W_z x_t \in \mathbb{R}^{4096} \;\;(\text{reshaped to }32\times128),
\qquad W_z \in \mathbb{R}^{4096 \times 2048},
$$

$$
b_t = W_b x_t \in \mathbb{R}^{32}, \qquad \beta_{t,h} = \sigma(b_{t,h}),
\qquad W_b \in \mathbb{R}^{32 \times 2048},
$$

$$
a_t = W_a x_t \in \mathbb{R}^{32}, \qquad
g_{t,h} = -\exp(A_{\log,h}) \cdot \operatorname{softplus}\!\big(a_{t,h} + \text{dt\_bias}_h\big),
\qquad W_a \in \mathbb{R}^{32 \times 2048},
$$

$$
\alpha_{t,h} = \exp(g_{t,h}) \in (0,1).
$$

Here $A_{\log} \in \mathbb{R}^{32}$ and $\text{dt\_bias} \in \mathbb{R}^{32}$ are learned per-value-head parameters. Because $\operatorname{softplus}(\cdot) > 0$ and $\exp(A_{\log}) > 0$, the log-decay $g_{t,h}$ is strictly negative for finite inputs; exponentiation gives $\alpha_{t,h}\in(0,1)$. At initialisation, `dt_bias` is ones and $A_{\log} = \log(\operatorname{Uniform}(0.01,16))$; the model learns to shorten or lengthen memory lifetime per head and token. The reference implementation computes $g$ and the recurrence in FP32 for numerical stability even when weights are BF16.

Summary of gate shapes per token: $\alpha_t \in (0,1)^{32}$ (one decay per value head), $\beta_t \in (0,1)^{32}$ (one write strength per value head), and $z_t \in \mathbb{R}^{32\times128}$ (one output gate per value-head channel).

### 6.4 Step 3: the gated delta recurrence

For each value head $h \in \{1,\dots,32\}$ independently, with $k_t$ and $q_t$ taken from its shared Q/K head, and writing $q$ for the scaled query $\bar{q}$:

$$
\widetilde{S}_{t-1} = \alpha_t\, S_{t-1},
$$

$$
e_t = v_t - \widetilde{S}_{t-1}^{\top} k_t,
$$

$$
S_t = \widetilde{S}_{t-1} + \beta_t\, k_t e_t^{\top},
$$

$$
y_t = S_t^{\top} \bar q_t, \qquad \bar q_t = \frac{1}{\sqrt{128}}\,q^{\mathrm{L2}}_t,
$$

Here $S_t \in \mathbb{R}^{128\times128}$ uses the **state convention of the Qwen4 implementation**: key dimension first, value dimension second, so reading with key $k_t$ is $\widetilde{S}_{t-1}^\top k_t \in \mathbb{R}^{128}$ and reading with query $q_t$ is $S_t^\top q_t \in \mathbb{R}^{128}$. (The original GDN paper often writes the transpose; both represent the same bilinear form.)

**Reading the equations.**

1. **Decay.** $\widetilde{S}_{t-1} = \alpha_t S_{t-1}$ shrinks every entry of the memory by the same data-dependent factor in $(0,1)$ before anything else. Setting $\alpha_t \to 0$ erases history; $\alpha_t \to 1$ preserves it.
2. **Read what is already stored.** $\widetilde{S}_{t-1}^\top k_t$ asks the memory: “given this key $k_t$, what value vector do you currently predict?” Since $k_t$ is unit norm, this is a content-based lookup along the key direction.
3. **Prediction error.** $e_t = v_t - \widetilde{S}_{t-1}^\top k_t$ is the residual between the actual value $v_t$ and the memory's prediction. If the memory already predicts $v_t$ perfectly, $e_t=0$ and nothing is written. This is the **delta rule**: update only what is wrong.
4. **Write the correction.** $S_t = \widetilde{S}_{t-1} + \beta_t k_t e_t^\top$ writes the error $e_t$ rank-one along key $k_t$, with strength $\beta_t$. Writing the same key again does not pile up unboundedly: the stored value is corrected toward the new $v_t$.
5. **Read with the query.** $y_t = S_t^\top q_t$ reads the updated memory using the query vector.

**Equivalent matrix form.** Substituting the equations yields

$$
S_t = \alpha_t\left(I - \beta_t k_t k_t^\top\right) S_{t-1} + \beta_t k_t v_t^\top,
\qquad
y_t = \frac{1}{\sqrt{128}}\, S_t^\top q^{\text{L2}}_t,
$$

where $q^{\text{L2}}_t$ is the L2-normalised query before the $1/\sqrt{128}$ scale. This form shows the update as a contraction along the key direction plus a rank-one write. The factor $(I-\beta_t k_t k_t^\top)$ is an oblique projection: $\beta_t=0$ writes no correction (the state still decays by $\alpha_t$), while $\beta_t=1$ with $\alpha_t=1$ removes the old component along $k_t$ and writes $v_t$.

**A tiny worked example (one scalar head, ignoring the $1/\sqrt{128}$ query scale).** Let $\alpha=0.9$, $\beta=0.5$, old state $S=2$, $k=1$, $v=6$, $q=1$:

- decay: $\widetilde S = 0.9 \times 2 = 1.8$;
- current prediction: $\widetilde S\, k = 1.8$;
- error: $e = 6 - 1.8 = 4.2$;
- update: $S_{\text{new}} = 1.8 + 0.5 \times 4.2 = 3.9$;
- read: $y = 3.9 \times 1 = 3.9$.

If $\beta=0$ while $\alpha=0.9$, no correction is written and the decayed state stays at $1.8$; if also $\alpha=1$, it stays at $2$. If $\alpha=1$ and $\beta=1$, the state jumps exactly to the new value $v=6$ in this scalar key. Real heads live in 128 dimensions and update one key direction at a time.

### 6.5 Step 4: output RMSNorm, sigmoid gate, and projection

After the recurrence, each of the 32 value heads has an output vector $y_{t,h} \in \mathbb{R}^{128}$ and a corresponding output gate $z_{t,h} \in \mathbb{R}^{128}$ from $W_z x_t$.

The reference module `RMSNormGated` first normalises $y_{t,h}$ over the 128 head dimensions and applies a learned per-channel gain $\gamma \in \mathbb{R}^{128}$, then multiplies by the sigmoid of the output gate:

$$
o_{t,h} = \gamma \odot \frac{y_{t,h}}{\sqrt{\frac{1}{128}\sum_{i=1}^{128} y_{t,h,i}^2 + 10^{-6}}}
\;\odot\; \sigma(z_{t,h}) \;\in \mathbb{R}^{128}.
$$

The 32 head outputs are concatenated into a 4096-d vector and projected back to model width:

$$
y^{\text{attn}}_t = W_o \operatorname{concat}\big(o_{t,1},\dots,o_{t,32}\big) \in \mathbb{R}^{2048},
\qquad W_o \in \mathbb{R}^{2048 \times 4096}.
$$

Qwen4 sets `output_gate_type: "sigmoid"` and `hidden_act: "silu"`; for GDN's output gate the **sigmoid** is used. The Qwen3.8-Next report notes that replacing the original SiLU output gate with a bounded sigmoid gate improved results consistently across their experiments. The gate is multiplicative per channel, so the model can suppress or pass each feature of the retrieved memory.

### 6.6 Prefill/training versus decode: same rule, two algorithms

The recurrence is sequential in $t$, but the matrices inside it are linear enough to parallelise over chunks during training and prompt prefill.

- **Chunked parallel form (`torch_chunk_gated_delta_rule`, chunk size 64).** Within a chunk, log-decays are cumulatively summed; pairwise decay factors $\exp(G_i - G_j)$ for $i \ge j$ weight interactions between positions in the chunk. A **UT transform** solves a lower-triangular system to express the sequence of rank-one delta updates as matrix products; a short scan over chunks carries the state $S$ from one chunk to the next. This converts most of the sequential recurrence into large matmuls on accelerators. The Qwen3.8-Next report describes a fused TileLang kernel library (“FlashQLA”) that accelerates this path versus a Triton baseline.
- **Recurrent decode form (`torch_recurrent_gated_delta_rule`).** For a single new token with cached state, the kernel performs exactly the four equations of §6.4 for each head: decay $S$, read $\widetilde S^\top k$, compute $e$, rank-one update, read with $q$. Work per token is independent of context length.

Both paths compute the same mathematical recurrence; the chunked form is a re-association of the same linear operations, not an approximation. For inference stacks, prefill and decode may use different kernels (for example FlashInfer/Triton/AITER) while preserving the recurrence.

### 6.7 Shapes, parameters, and cache

**Per GDN layer (30 total):**

| Component | Shape | Parameters |
|---|---|---:|
| Fused QKV projection $W_{qkv}$ | $8192 \times 2048$ | 16,777,216 |
| Output gate projection $W_z$ | $4096 \times 2048$ | 8,388,608 |
| Output projection $W_o$ | $2048 \times 4096$ | 8,388,608 |
| Decay projection $W_a$ | $32 \times 2048$ | 65,536 |
| Write projection $W_b$ | $32 \times 2048$ | 65,536 |
| Depthwise conv weights | $8192 \times 4$ | 32,768 |
| Norm gain, $A_{\log}$, dt_bias | $128 + 32 + 32$ | 192 |
| **Total per GDN layer** | | **≈33.72M** |
| **All 30 GDN layers** | | **≈1.012B active** |

**Cache per sequence (independent of sequence length):**

| State | Shape per layer | BF16 size per layer | Across 30 layers |
|---|---|---:|---:|
| Recurrent matrix $S$ | $32 \times 128 \times 128 = 524{,}288$ values | 1 MiB | 30 MiB |
| Convolution history | $8192 \times 3$ values | 48 KiB | ≈1.41 MiB |
| **Total** | | **≈1.05 MiB** | **≈31.4 MiB** |

The recurrent state is per layer and per sequence; with batch size $B$ or $N$ concurrent requests it scales as $N \times 31.4$ MiB in BF16 (plus kernel alignment overhead in real serving stacks). Crucially, it does **not** grow with context length; compare this with the QSA KV cache in [§7.6](#76-complexity-and-cache).

**Parameter and compute intuition.** Each token through one GDN layer performs linear projections totalling ≈33.7M multiply-adds, plus the recurrence: ≈32 value heads × ($128^2 \times 2$ for key read and state update + $128^2$ for the outer-product write) ≈ 1.6M operations. That is linear in sequence length over a prompt and constant per generated token.

### 6.8 GDN pitfalls and implementation notes

- **State orientation.** In the reference implementation $S$ is $k_{\text{dim}} \times v_{\text{dim}}$; reading uses $S^\top k$ and $S^\top q$. Using $S q$ instead would mix key and value dimensions incorrectly (and require the transposed state convention to even mean the same bilinear form).
- **Query scale.** Queries are L2-normalised and then multiplied by $1/\sqrt{128}$ before the read. The report's compact Eq. (4) omits this scale; the code applies it.
- **Decay formula.** The code computes $g = -\exp(A_{\log}) \odot \operatorname{softplus}(a + \text{dt\_bias})$ in FP32 and then $\alpha=\exp(g)$. Here $g$ is strictly negative for finite inputs, so $\alpha\in(0,1)$. Do not parameterise $\alpha$ directly with an unconstrained exponential; that could allow $\alpha>1$ and unstable memory growth.
- **Output gate activation.** The GDN output gate uses **sigmoid**, not SiLU, because `output_gate_type` is `"sigmoid"` in Qwen4. The short convolution's activation is still SiLU (`hidden_act`).
- **Head grouping.** 16 Q/K heads are repeated to 32 value heads; the 32 output heads are concatenated to 4096 before `out_proj`. Using 32 independent Q/K heads would change the parameter count and the memory update.
- **Padding.** The implementation masks padding tokens before projections and updates; do not feed padded positions into the recurrence.

---

## 7. Qwen Sparse Attention (QSA): selecting what to read

> **Prerequisites for this section.** Scaled dot-product attention; softmax; causal masking; grouped-query attention (GQA) and multi-query attention (MQA); RoPE; top-$k$ selection. Each is restated in context below.

### 7.1 Why sparse attention inside a recurrent hybrid?

GDN gives every layer a fixed-size memory, but any finite-state summary loses some exact token-level information. For code and agent traces, “some exact token” often matters: a variable name introduced 300K tokens ago, an API key in a tool result, a path in an earlier error message, or an argument value the user specified. Qwen4 therefore keeps a **direct attention layer every fourth layer** (10 of 40).

Dense attention at 1M tokens is expensive: full prefill would compare every query with every earlier key, and every layer would cache K and V for all tokens. QSA makes two reductions:

1. **Sparse core attention.** Each query attends to at most $K = 2{,}048$ selected past tokens (plus at most 3 tail tokens), not the whole prefix.
2. **Compressed light indexer.** A small 4-head/1-key-head indexer scores the prefix at **4-token block granularity**, so scoring costs $O(L^2/4)$ instead of $O(L^2)$ and each indexer head has width 128 instead of the core attention's 256.

The core attention itself is still ordinary softmax attention—just over the selected token set.

![Inside Qwen Sparse Attention](assets/qwen4-coder/04-qwen-sparse-attention.png)

*Figure 7.1 — QSA: the main attention path (top) projects Q with an extra output gate, K/V with GQA, and attends only to selected tokens. The indexer (bottom) pools keys into 4-token blocks, scores complete blocks causally, selects top-512 blocks plus the incomplete tail, and hands the token index set $\mathcal{S}_i$ to core attention.*

### 7.2 Core attention: Q, gate, K, V, and GQA

Let $x_i \in \mathbb{R}^{2048}$ be the block input for query token position $i$ after the attention GR read.

**Projections.**

- A fused query+gate projection produces $2 \times 16 \times 256 = 8192$ values:

$$
[q_i^{\text{raw}};\, g_i^{\text{raw}}] = W_q x_i,
\qquad W_q \in \mathbb{R}^{8192 \times 2048},
$$

then splits into $Q \in \mathbb{R}^{16 \times 256}$ and a gate $G \in \mathbb{R}^{16 \times 256}$ (flattened later to 4096).

- Key projection: $K = W_k x_i \in \mathbb{R}^{2 \times 256}$ ($W_k \in \mathbb{R}^{512 \times 2048}$, 2 KV heads).
- Value projection: $V = W_v x_i \in \mathbb{R}^{2 \times 256}$ ($W_v \in \mathbb{R}^{512 \times 2048}$, 2 KV heads).

**Normalisation and position.**

- Each query head is RMS-normalised over its 256 dimensions; each key head is RMS-normalised over 256 dimensions. These norms use the zero-centred gain form $1+w$ from §4.2.
- Q and K then receive **partial M-RoPE**: the first 64 dimensions of each 256-d head are rotated using the 3-axis positions (§3.3.1); the remaining 192 dimensions are unchanged.
- V receives neither normalisation nor RoPE.
- K and V are appended to the layer's paged KV cache for use by future queries.

**Grouped-query attention (GQA).** There are 16 query heads and only 2 key/value heads. Query heads $1$–$8$ read KV head 1; query heads $9$–$16$ read KV head 2. This is an 8:1 reuse ratio: K/V cache is 8× smaller than if every query head had its own K/V, while queries remain 16-headed. QSA uses **GQA**, not multi-head latent attention (MLA); the indexer uses **MQA** (4 query heads, 1 shared key head).

### 7.3 The indexer: compressed keys, ReLU scores, top-512 blocks

The indexer runs for every QSA layer and every query token. It uses its own lightweight projections from the same input $x_i$:

$$
[q^{idx}_i;\, k^{idx}_i] = W_{qk}^{idx} x_i,
\qquad W_{qk}^{idx} \in \mathbb{R}^{640 \times 2048},
$$

where $q^{idx}_i \in \mathbb{R}^{4 \times 128}$ (4 query heads of width 128) and $k^{idx}_i \in \mathbb{R}^{128}$ (one shared key head of width 128).

**Indexer queries.** Each of the four 128-d query heads is RMS-normalised and then rotated with **partial RoPE on its first 64 dimensions** at the query's token position $i$ (the same 3-axis positions as core attention, restricted to the first 64 dims). This gives $\tilde{q}^{idx}_{i,h} \in \mathbb{R}^{128}$ for $h=1,\dots,4$.

**Block compression of keys.** The key sequence is partitioned into non-overlapping blocks of $r = 4$ consecutive **valid** tokens:

$$
\text{block } b: \quad \text{tokens } p_b,\ p_b+1,\ p_b+2,\ p_b+3,
\qquad p_b = 4b.
$$

Padding tokens are ignored (the mask counts valid tokens; blocks never mix two packed sequences). For a **complete** block $b$ (all 4 tokens at positions $\le i$), its key is

$$
\bar{k}_b = \operatorname{PRoPE}\!\left(
\operatorname{RMSNorm}\!\left(\frac{1}{4}\sum_{u=p_b}^{p_b+3} k^{idx}_u\right),\; p_b
\right) \in \mathbb{R}^{128},
$$

where PRoPE (partial RoPE; §3.3.1) uses the block-start position $p_b$ and rotates 64 of the 128 dims. Order matters: keys are averaged **before** positional rotation, then normalised, then rotated once with the block's start position. Averaging keys that already carried different rotations would blur their phases; QSA avoids that. The compressed block keys are cached in FP8 during serving (the Qwen4 FP8 indexer cache setting), which is much smaller than caching full K/V; selected top-k indices can additionally be reused across MTP draft iterations (§10.3).

**Block-causal eligibility.** A query at position $i$ may only score blocks that are **completely in its past**:

$$
b \text{ is eligible for } i \iff p_b + r - 1 \le i.
$$

The current partial block (the last $\le 3$ tokens) is excluded from scoring and is handled separately as a tail.

**Block score.** For eligible block $b$, the indexer computes

$$
I_{ib} = \frac{1}{\sqrt{128}}\sum_{h=1}^{4} \operatorname{ReLU}\!\left(\langle \tilde{q}^{idx}_{i,h},\; \bar{k}_b\rangle\right),
\qquad
I_{ib} = -\infty \text{ if block } b \text{ is not eligible or not complete.}
$$

Each head contributes only positive evidence (ReLU), summed over the four query heads; the $1/\sqrt{128}$ matches dot-product scaling. (The Qwen3.8-Next report's Eq. 15 writes the sum without the explicit $1/\sqrt{128}$; Qwen4's reference implementation divides by $\sqrt{128}$ inside the selector.)

**Selection.** With token budget $K = 2{,}048$ and block size $r=4$, the block budget is

$$
K_B = \left\lceil \frac{K}{r} \right\rceil = 512.
$$

For each query $i$, select the $K_B$ eligible blocks with highest $I_{ib}$ (or all eligible blocks if fewer than 512 exist), expand each selected block to its four token positions, and then append the **tail**: all tokens of the final incomplete block after the last complete block:

$$
\mathcal{S}_i
= \operatorname{Expand}\!\left(\operatorname{TopK}_{K_B}\{I_{ib}: \text{eligible complete block } b\}\right)
\;\cup\;
\left\{\,4\left\lfloor\frac{i+1}{4}\right\rfloor,\ \dots,\ i\,\right\}.
$$

The tail contains at most $r-1=3$ tokens and is added **outside** the 2,048-token budget. If a query has fewer than 2,048 eligible complete-block tokens, all of them are selected; for short prompts QSA therefore behaves like full causal attention. The selection is per query, not shared across queries or layers.

### 7.4 Core sparse attention and output gate

Given the selected token index set $\mathcal{S}_i$, core attention computes ordinary scaled dot-product attention over those tokens only. For each of the 16 query heads, with its shared KV head $k_j, v_j$:

$$
s_{ij} = \frac{q_i^{\top} k_j}{\sqrt{256}},
\qquad
a_{ij} = \frac{\exp(s_{ij})}{\sum_{j'\in\mathcal{S}_i}\exp(s_{ij'})}
\quad (j\in\mathcal{S}_i),
$$

$$
h_i = \sum_{j\in\mathcal{S}_i} a_{ij}\, v_j \in \mathbb{R}^{256}.
$$

A causal mask is always enforced; because every eligible block ends at or before $i$ and the tail ends at $i$, every selected token is already $\le i$, but the mask also covers packed sequences and padded positions. In eager mode the reference implementation applies the causal/selected mask and computes softmax in FP32; serving stacks use paged, sparse attention kernels over the cached K/V.

**Sigmoid output gate.** After concatenating the 16 heads into a 4096-d vector, the output is multiplied elementwise by the sigmoid of the gate $G_i$ coming from the query projection, then projected back to 2048:

$$
\operatorname{vec}(h_i) \in \mathbb{R}^{4096}, \qquad
y^{\text{attn}}_i = W_o\Big(\operatorname{vec}(h_i) \odot \sigma\big(\operatorname{vec}(G_i)\big)\Big) \in \mathbb{R}^{2048},
$$

with $W_o \in \mathbb{R}^{2048 \times 4096}$. The bounded sigmoid gate lets each attention-output channel be passed or suppressed before the residual write; it is separate from the indexer and does not affect which tokens are selected.

### 7.5 Worked examples

**Short sequence.** Suppose there are $n = 14$ valid tokens, positions $0,\dots,13$, with query at position $i=13$.

- Blocks: block 0 = tokens 0–3, block 1 = tokens 4–7, block 2 = tokens 8–11; tokens 12–13 form the incomplete tail.
- Complete blocks: 3, all eligible for query 13. Since $3 < 512$, the top-512 selection keeps all three.
- Expanded: tokens 0–11. Tail appended: tokens 12–13.
- $\mathcal{S}_{13} = \{0,1,\dots,13\}$: full causal attention, as expected for a short prompt.

**Long sequence.** Suppose $n = 3{,}002$, query at $i = 3{,}001$.

- Complete blocks: $\lfloor 3002/4 \rfloor = 750$, covering tokens 0–2999. Tail: tokens 3000–3001 (2 tokens).
- The indexer scores the 750 eligible blocks with 4 query heads; top-512 selects 512 blocks = 2,048 token positions.
- Tail adds 2 more tokens outside the budget: $|\mathcal{S}_{3001}| \le 2{,}050$.
- Block 627 (say) is skipped because it has a lower score than the 512th block; tokens in skipped blocks are not read by core attention at this query.

**Why blocks of 4?** The compression ratio $r=4$ emerged from ablation in the precursor study: it cuts indexer dot products and top-$k$ work by roughly $4\times$ while keeping RULER retrieval at the full-attention level in their sweep, and it aligns with simple grouping of adjacent tokens. The block-start RoPE assignment plus a compressed key cache lets the indexer use a single 128-d key per 4 tokens.

### 7.6 Complexity and cache

Let $L$ be the number of valid tokens in the prefix and $L_q$ the number of queries being processed together (prefill chunk or one decode token).

| Operation | Per-query work | Prefill of full context $L_q=L$ | Decode ($L_q=1$ at context length $L$) |
|---|---|---|---|
| Indexer scores | $4 \times 128 \times (L/r)$ multiply-adds ($128L$ at $r=4$) | $O(L^2/r)$ (causal: half of that) | $O(L)$, specifically $512L/r$ multiply-adds |
| Top-$k$ over blocks | up to $L/r$ block scores, choose 512 | $O(L^2/r)$ selection work | $O(L/r)$ scores, top-512 |
| Core attention (QK + AV) | at most $K+3 = 2{,}051$ selected keys; $16 \cdot K \cdot 256 \cdot 2$ multiply-adds | $O(LK)$ across all $L$ queries | $O(K)=O(2{,}048)$ per layer |

So the indexer is $O(L^2/r)$ instead of dense $O(L^2)$, and core attention is $O(K)$ per query—constant in context length—so a full prefill is $O(LK)$ across all queries. In its kernel benchmark (QSA vs FlashInfer paged GQA on Qwen3.8-Flash-Next at 1M tokens, chunked prefill with 16K-token chunks at batch 1, decode at batch 4 with `next_n=4`, i.e. three additional MTP steps), the Qwen3.8-Next report measured **7.6× prefill** and **4.9× decode** attention-module speedups. Treat these as component-level measurements under those test conditions; the decode number includes the 4-token verification shape, and end-to-end gains over the whole 40-layer network are smaller and workload-dependent.

**Cache budget at 1M tokens.** Only the 10 QSA layers keep growing KV states; GDN layers keep only their fixed recurrent states. (BF16 means 16-bit brain floating point; FP8 means 8-bit floating point; NVFP4 means 4-bit block-scaled floating point.)

| Cache | Math | Size per sequence at $L = 1{,}048{,}576$ |
|---|---|---|
| QSA K/V in BF16 | $2 \text{ KV heads} \times 256 \dim \times 2\,(K,V) \times 2\text{ bytes} = 2\text{ KiB/token/layer}$; ×10 layers = 20 KiB/token | $20\text{ KiB} \times 1{,}048{,}576 = 20\text{ GiB}$ |
| QSA K/V in NVFP4 | vLLM reports the native NVFP4 (4-bit block-scaled floating point) KV cache is about 3.6× smaller than BF16 | ≈ 5.6 GiB |
| Indexer compressed keys, FP8 | $(L/4) \text{ blocks} \times 128 \dim \times 1\text{ byte} = 32\text{ MiB/layer}$; ×10 layers | 320 MiB (0.3125 GiB) |
| GDN recurrent + conv states | 30 layers × (1 MiB + 48 KiB) | ≈31 MiB (from §6.7) |
| **Total (BF16 KV)** | | **≈20.34 GiB + allocator overhead** |

For intuition, a hypothetical 40-layer GQA Transformer with the same 2 KV heads × 256 dims would need $40 \times 2\text{ KiB/token} = 80\text{ KiB/token}$, or **80 GiB** BF16 KV at 1M tokens. GDN removes 30 of those layers from the growing cache, and QSA makes the remaining 10 layers compute-sparse. The vLLM Qwen4 recipe states that the model was trained with quantization-aware training for a native NVFP4 KV cache; its serving command runs `--kv-cache-dtype nvfp4` and stores the indexer cache in FP8.

### 7.7 How QSA was trained in the precursor report

The Qwen3.8-Next report describes a two-stage continued-pretraining recipe for introducing QSA. Qwen4 inherits the architecture family; its own card does not publish a separate QSA schedule, so every schedule and result in this subsection is a **precursor** result, not a Qwen4-35B measurement. Let $D_{\mathrm{KL}}(a\,\|\,b)=\sum_j a_j\log(a_j/b_j)$ denote KL divergence.

**Stage 1 — dense distillation of the indexer.** Start from the full-attention backbone. For each query $i$, obtain a token-level teacher distribution by summing the softmax attention distributions over all teacher heads and applying $L_1$ normalisation. Max-pool that distribution over each 4-token block so a single salient token is not diluted by averaging:

$$
\bar{a}_{ib} = \max_{u \in \{p_b,\dots,p_b+3\}} a_{iu},
\qquad
\hat{a}_{ib} = \frac{\bar{a}_{ib}}{\sum_{b'} \bar{a}_{ib'}}.
$$

Train the indexer with a KL loss against the softmax of its block scores over eligible complete blocks:

$$
\mathcal{L}_{\mathrm{KL}} = \frac{1}{N}\sum_{i} D_{\mathrm{KL}}\!\Big(\hat{a}_{i,\cdot}\,\big\|\,\operatorname{softmax}(I_{i,\cdot})\Big).
$$

Precursor schedule: 1,000 steps, learning rate $10^{-3}$, 8 sequences of 256K tokens per step, ≈2B tokens; only the indexer is warmed up.

**Stage 2 — sparse joint training.** Enable QSA for the backbone and MTP layer. Compute top-$K_B$ blocks, renormalise the teacher distribution within the selected blocks, and train backbone + indexer jointly:

$$
\mathcal{L}_{\mathrm{KL}} = \frac{1}{N}\sum_i D_{\mathrm{KL}}\!\Big(\hat{a}_{i,\mathcal{B}_i}\,\big\|\,\operatorname{softmax}(I_{i,\mathcal{B}_i})\Big).
$$

Precursor schedule: 8,000 steps, learning rate $2.5\times10^{-5}$, 96 sequences of 256K tokens per step, ≈200B tokens. The report reports LM loss closely tracking the full-attention baseline and slightly better benchmark averages and long-context retrieval after this stage. Qwen4's QSA layers and its MTP layer are the production instantiation of this design.

### 7.8 QSA pitfalls

- **Budget units.** `indexer_budget: 2048` is in **tokens**, not blocks. The selector converts it to $2048/4=512$ blocks. Saying “top-2,048 blocks” is off by 4×.
- **Tail is outside the budget.** Up to 3 tail tokens are always appended after block expansion; the maximum number of selected tokens is $2{,}048+3$, not 2,048.
- **Block-causal, not token-causal.** A block is scored only if its last token is at or before the query. The partial current block is not scored; it is the tail.
- **Pooling before RoPE.** Keys are averaged, normalised, then rotated once with the block-start position. Rotating each key first and averaging would mix rotations and mismatch the trained indexer.
- **Score scaling and ReLU.** Reference code applies ReLU per head, sums the four heads, and divides by $\sqrt{128}$. Skipping ReLU or the scale changes the top-$k$ ordering.
- **GQA ratio and KV heads.** 16 query heads / 2 KV heads = 8:1; the indexer is separate with 4 query heads / 1 KV head = 4:1. Do not apply the indexer's 4 heads to the core attention.
- **Gate is separate from selection.** The sigmoid gate $G_i$ multiplies the concatenated head outputs *after* attention; it does not gate the indexer scores.

---

## 8. Sparse Mixture-of-Experts (MoE) MLP

> **Prerequisites for this section.** A two-layer MLP; softmax over logits; top-$k$ selection; weighted sums. We use “SwiGLU” for the gated MLP $W_{\text{down}}(\operatorname{SiLU}(W_{\text{gate}} z)\odot W_{\text{up}} z)$.

### 8.1 One block, stored big and computed sparse

Every decoder layer's MLP position is a **sparse Mixture-of-Experts** block. It contains **256 routed experts**—each a small gated MLP with hidden width 512—plus **one shared expert** of the same width that runs for every token. For each token vector $z \in \mathbb{R}^{2048}$ produced by the MLP GR read:

1. A router scores all 256 experts.
2. Only the **top 8 routed experts** are evaluated; the other 248 are not touched for this token.
3. The **shared expert** is always evaluated and added through a scalar sigmoid gate.
4. The combined 2048-d output goes to the MLP GR write.

Thus “35B total, 3B active” refers largely to this block: almost all expert parameters are stored, but each token multiplies only 8 of 256 per layer.

![Sparse Mixture-of-Experts MLP](assets/qwen4-coder/07-mixture-of-experts.png)

*Figure 8.1 — The MoE block: router top-8 selection and renormalisation, 8 routed SwiGLU experts, one always-on shared expert with a scalar sigmoid gate, and the combined 2048-d output.*

### 8.2 Router and expert equations

**Router.** Let $W_r \in \mathbb{R}^{256 \times 2048}$ be the router weight (no bias):

$$
r = W_r z \in \mathbb{R}^{256},
\qquad
p = \operatorname{softmax}(r) \in (0,1)^{256},
\qquad \sum_{e=1}^{256} p_e = 1.
$$

In the reference implementation the softmax is computed in FP32 for stability, then cast back. Let $\mathcal{S}(z) \subset \{1,\dots,256\}$ be the indices of the 8 largest entries of $p$. Qwen4 renormalises the selected weights so they sum to 1 (`norm_topk_prob: true`):

$$
w_i = \frac{p_i}{\sum_{j\in\mathcal{S}(z)} p_j}, \qquad i\in\mathcal{S}(z),
\qquad \sum_{i\in\mathcal{S}(z)} w_i = 1.
$$

**Routed expert.** Each expert $e$ has parameters $W_{\text{gate}}^e, W_{\text{up}}^e \in \mathbb{R}^{512 \times 2048}$ and $W_{\text{down}}^e \in \mathbb{R}^{2048 \times 512}$:

$$
f_e(z) = W_{\text{down}}^e\!\left( \operatorname{SiLU}\!\left(W_{\text{gate}}^e z\right) \odot W_{\text{up}}^e z \right) \in \mathbb{R}^{2048}.
$$

There are 3 weight matrices per expert: gate and up are stored fused as `gate_up_proj[e]` of shape $[1024, 2048]$, and down as `[2048, 512]`.

**Shared expert.** The shared expert uses the same 2048→512→2048 SwiGLU structure with its own weights $f_s(z)$. A scalar gate decides how much of it to inject:

$$
\gamma_s(z) = \sigma(w_s^\top z) \in (0,1),
\qquad
y_{\text{shared}} = \gamma_s(z)\, f_s(z).
$$

Here $w_s \in \mathbb{R}^{2048}$ is the `shared_expert_gate` vector.

**Combine.**

$$
y = \sum_{i\in\mathcal{S}(z)} w_i\, f_i(z) + \gamma_s(z)\, f_s(z) \in \mathbb{R}^{2048}.
$$

No router bias, no expert dropout, and no dependence on position beyond the token vector $z$: MoE is applied identically at every token position in all 40 layers.

### 8.3 Parameter accounting: stored versus active

| Component | Count | Parameters per layer | Stored across 40 layers |
|---|---:|---:|---:|
| One routed expert | 3 matrices of $2048 \times 512$ (gate, up, down) | $3{,}145{,}728$ (3.146M) | — |
| 256 routed experts | $256 \times 3.146\text{M}$ | 805,306,368 (805.3M) | **32.21B** |
| Shared expert | 3 matrices of $2048 \times 512$ | 3,145,728 | 0.126B |
| Shared expert gate | $1 \times 2048$ | 2,048 | 0.00008B |
| Router | $256 \times 2048$ | 524,288 | 0.021B |
| **Total per layer** | | **≈808.98M** | **≈32.36B** |

Per token, per layer, the active MoE parameters are:

$$
\underbrace{8 \times 3.145728\text{M}}_{\text{8 routed experts}} + \underbrace{3.145728\text{M}}_{\text{shared}} + \underbrace{0.524288\text{M}}_{\text{router}} + \underbrace{0.002048\text{M}}_{\text{shared gate}} \approx 28.84\text{M}.
$$

Across 40 layers that is **≈1.153B active MoE parameters per token**, while **32.36B MoE parameters are stored**. The MoE block alone accounts for about 92% of the core text model's stored 35.04B parameters.

**A sense of scale.** For one token, the eight routed experts perform $8 \times (2 \times 2048 \times 512 + 2048 \times 512) = 25.2\text{M}$ multiply-adds per layer, plus 3.15M for the shared expert and 0.52M for the router. Across 40 layers, a dense MLP with the same 32.2B routed-expert weights would perform about 32.2B multiply-adds per token, versus about 1.0B for the eight routed experts (1.15B including the shared expert and router)—roughly 28–32× more compute for the same stored weight count.

### 8.4 Training-time load balancing

If the router sends most tokens to the same few experts, those experts see many more training examples and the others never learn; in distributed training, some devices also become bottlenecks. Qwen4 adds the standard Switch-style auxiliary loss while training (coefficient `router_aux_loss_coef: 0.001`):

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{e=1}^{N} a_e\, P_e,
\qquad N=256,\quad \alpha = 0.001,
$$

where, for a batch of $T$ token positions:

$$
a_e = \frac{\#\{\text{top-8 slots assigned to expert } e\}}{T},
\qquad
P_e = \frac{1}{T}\sum_{t=1}^{T} p_{t,e}.
$$

Because every token has 8 selected experts, $\sum_e a_e = 8$, while $\sum_e P_e = 1$. In the Hugging Face reference implementation, `tokens_per_expert` counts each top-$k$ assignment (summing to $k=8$), `router_prob_per_expert` is the mean softmax probability per expert, and the returned loss is `sum(tokens_per_expert * router_prob_per_expert) * num_experts`. When every expert is assigned 8/256 of all slots and has mean probability 1/256, every term is balanced: $N\sum_e a_e P_e = 256 \times 256 \times (8/256)(1/256) = 8$. Deviations between assignment frequency and mean probability raise the penalty. The coefficient $\alpha=0.001$ makes this a gentle regulariser relative to the language-modelling loss. It shapes the router during training and is **not** used at inference.

The shared expert gives every token a reliable baseline transformation independent of routing, which also reduces the burden on the router to cover common operations.

### 8.5 Worked routing example

Suppose for a particular token the router logits produce softmax probabilities, and the top eight are:

$$
(0.22,\,0.18,\,0.13,\,0.10,\,0.08,\,0.05,\,0.04,\,0.03),
\qquad \text{sum}=0.83.
$$

Renormalising gives weights $(0.265, 0.217, 0.157, 0.120, 0.096, 0.060, 0.048, 0.036)$, summing to 1. The block computes those eight SwiGLU experts, multiplies each output by its weight, sums them, and adds $\sigma(w_s^\top z) f_s(z)$. The other 248 experts do zero work for this token. The shared gate is a scalar in $(0,1)$: at $w_s^\top z=0$ it passes half of the shared expert output; strongly positive logits pass almost all, strongly negative logits suppress most.

### 8.6 Why experts help coding and agent workloads

- **Capacity without proportional compute.** Many programming languages, frameworks, and tool formats share recurring structural patterns. Sparse experts let capacity grow with stored parameters while keeping per-token compute near a 3B dense model's level.
- **Conditional computation.** Different tokens can route to different expert subsets: one token may favor experts that handle Python syntax, another those that model JSON tool results, another those that handle natural-language reasoning. The shared expert supplies common processing every token receives.
- **But every expert must live somewhere.** Serving systems must store all 256 experts per layer (32.21B routed weights total). In BF16 that alone is ≈60 GiB; FP8 ≈30 GiB; 4-bit formats cut it further (see §12.3). Quantized variants move the bottleneck from compute to memory capacity and bandwidth. Expert-parallel deployments shard experts across devices and all-to-all route tokens.

### 8.7 MoE pitfalls

- **Top-8, not top-1.** The router selects 8 of 256 and renormalises their probabilities to sum to 1. The shared expert is a ninth, always-active MLP with its own scalar gate.
- **Router softmax over all experts first.** The reference implementation computes the full 256-way softmax, selects the top 8 probabilities, and renormalises them. Because softmax is shift-invariant, applying softmax directly to the top-8 logits yields the same renormalised weights; the full distribution is needed only if you also compute the load-balancing probabilities $P_e$.
- **Shared gate is scalar, not per-channel.** `shared_expert_gate` maps 2048 → 1; its sigmoid scales the whole shared-expert output vector.
- **Aux loss is training-only.** Do not add it at inference or use it to change routing; it only shapes the learned router.
- **Parameter counts exclude shared expert when people quote “routed experts.”** Qwen4's routed expert weights total ≈32.21B; adding shared expert and router gives ≈32.36B MoE parameters.

---

## 9. Per-Layer N-gram Embedding (PLE) at layer 2

> **Prerequisites for this section.** The idea of an embedding table keyed by integer IDs; n-grams (contiguous token sequences of length $n$); hashing; gating by the dot product of two vectors; depthwise 1-D convolution with dilation. We define each operation explicitly.

### 9.1 What PLE adds and where

The **Per-Layer Embedding (PLE)** is a second, much larger memory that exists outside the 40-layer attention/MoE backbone. It lives at **decoder layer 2**: the config field is 1-based, so `ple_layer_ids: [2]` means layer 2 in the paper's numbering, which is `layers.1` in zero-based code. Immediately before layer 2's attention GR read, PLE:

1. reads the last two token IDs in addition to the current token ID;
2. hashes all bigrams (current + previous token) and trigrams (current + previous two tokens) into **16 table lookups** (8 heads per order);
3. concatenates the 16 retrieved 128-d rows into one 2048-d vector $e^{ng}$;
4. gates that vector into **all four residual streams** and adds a short dilated convolution for local context;
5. adds the resulting $4\times2048$ update directly to the four residual streams.

The big table is the source of the “+20B n-gram embedding” in the parameter count. Qwen's architecture report explicitly calls this a **single n-gram embedding layer**; “per-layer” means the embedding is injected at a particular layer rather than being tied to the token embedding table at the input.

![Per-Layer N-gram Embedding at layer 2](assets/qwen4-coder/06-ngram-ple.png)

*Figure 9.1 — PLE. Top: recent token IDs → 16 deterministic hashes → 16 row lookups of width 128 → 2048-d context embedding. Bottom: projection to keys and a shared value, per-stream gating by the current residual streams, a causal dilated convolution, and addition to all four residual streams before layer-2 attention.*

### 9.2 Why hashed n-grams, and why offload them?

A standard token embedding maps each token ID to a vector independent of neighbors. But much of code and language is local pattern: `def` followed by a function name, `import` followed by a module path, `if (` or `return` patterns, common identifier fragments. A **bigram** table maps pairs $(x_t, x_{t-1})$ to vectors; a **trigram** table maps triples $(x_t, x_{t-1}, x_{t-2})$ to vectors. This gives the backbone a learned lexical prior conditioned on short context, before attention even runs.

A full bigram/trigram table over a 248,320-token vocabulary would be astronomically large in unique n-grams, so Qwen4 uses **multi-head hashing** into fixed-size per-head vocabulary tables. Key properties:

- **Deterministic addressing.** Table indices depend only on input token IDs and fixed hash multipliers—no data-dependent routing or search. The CPU can compute the 16 row indices for a token ahead of time and prefetch those rows from host RAM or SSD while the GPU is still executing layer 1.
- **Sparse access.** Only 16 rows × 128 values = 2,048 values (4 KiB in BF16) are read per token, versus 20.48B parameters stored. Bandwidth per token is tiny; capacity is huge.
- **Collisions are tolerable.** Each n-gram order has 8 independent heads. All heads in a layer share the same three position multipliers $m_0,m_1,m_2$, but each head has its own prime modulus $V_h$, offset $O_h$, and embedding rows. Two different n-grams colliding in one head is unlikely to collide across all 8; the model learns to use the ensemble. This is the same “multi-head hashing” idea used by prior scalable embedding-memory work.
- **No extra backbone depth.** The table adds capacity without adding a 40-layer MLP or attention block. The Qwen3.8-Next ablation found one n-gram layer sufficient and early placement strong; Qwen4 uses layer 2 so prefetching overlaps layer 1 computation.

### 9.3 Table layout and dimensions

Let:

- $n_{\max} = 3$ (`ngram_size`), so n-gram orders are 2 and 3;
- $H_{\text{ord}} = 8$ (`heads_per_ngram`), giving $2 \times 8 = 16$ hashed heads total;
- $d_{\text{ple}} = 2048$ (`ple_embed_dim`), so each head's embedding dimension is $2048 / 16 = 128$;
- each head $h \in \{1,\dots,16\}$ gets its own **prime** vocabulary size $V_h \approx 10^7$: the $h$-th prime number at or after `ngram_vocab_size_base = 10,000,000`. In Qwen4's config these are $10{,}000{,}019, 10{,}000{,}079, \dots, 10{,}000{,}339$;
- head $h$ has a cumulative offset $O_h$ into one concatenated embedding table; the total vocabulary $\sum_h V_h = 160{,}003{,}086$ is padded to a multiple of 512, giving **160,003,584 rows** and total table parameters

$$
160{,}003{,}584 \times 128 = 20{,}480{,}458{,}752 \approx 20.48\text{B}.
$$

That is **38.1 GiB in BF16** (40.96 GB) or **19.1 GiB in FP8**. Qwen4's config shards the table into 128 loading shards (`split_ngram_parts: 128`), but at runtime it is one logical embedding table. The Hugging Face implementation marks this parameter as a no-placement parameter so it is not accidentally loaded onto a small GPU by `device_map="auto"`; serving stacks keep it in host RAM/SSD and gather rows on demand.

**Per-head layout.**

| Heads | N-gram order | Key used | Head output dim |
|---:|---|---|---:|
| 1–8 | bigram ($n=2$) | $x_t, x_{t-1}$ | 128 each |
| 9–16 | trigram ($n=3$) | $x_t, x_{t-1}, x_{t-2}$ | 128 each |

The 16 retrieved rows are concatenated in head order to form $e^{ng}_t \in \mathbb{R}^{2048}$.

### 9.4 Hash computation

Let the token IDs at the current position be $x_t$ (current), $x_{t-1}$, and $x_{t-2}$. At sequence/document boundaries, positions before the start (or before the latest EOS) are filled with the EOS token ID; an EOS token resets the n-gram segment. The encoder keeps only the last `context_len = 2` token IDs as state.

**Multipliers.** Three fixed odd 64-bit integers $m_0, m_1, m_2$ are derived deterministically from the model seed and the PLE layer index using a SplitMix64 mixer; they are buffers, not trained parameters. Multiplications use 64-bit integer arithmetic, and the combination is bitwise XOR, a cheap non-linear mixing operation over token IDs.

**Mixed value for order $n$ at position $t$:**

$$
\operatorname{mix}_{n}(t) = \bigoplus_{p=0}^{n-1} \left( x_{t-p} \cdot m_p \right),
\qquad n \in \{2,3\},
$$

where $m_0$ multiplies the current token, $m_1$ the previous token, and $m_2$ the token before that. In code, $\operatorname{mix}_3(t) = \operatorname{mix}_2(t) \oplus (x_{t-2} \cdot m_2)$.

**Table index for head $j$ of an $n$-gram** (with $V_j$ that head's prime vocabulary size and $O_j$ its offset):

$$
\operatorname{id}_{n,j}(t) = \big(\operatorname{mix}_{n}(t) \bmod V_j\big) + O_j.
$$

Because each head uses a different prime modulus and offset, the same mixed value maps to different rows in different heads. Qwen4's reference uses `torch.remainder`, which returns a non-negative remainder for a positive modulus.

**Toy example (illustrative multipliers, not the real constants).** Suppose at position $t$: $x_t=30$, $x_{t-1}=20$, $x_{t-2}=10$, and toy multipliers $m_0=3$, $m_1=5$, $m_2=7$.

- Bigram: $30\cdot 3 = 90 = (1011010)_2$; $20\cdot 5 = 100 = (1100100)_2$; XOR $= 62 = (0111110)_2$.
- Trigram: $62 \oplus (10\cdot 7 = 70) = (0111110)_2 \oplus (1000110)_2 = 120 = (1111000)_2$.
- For each of the 8 bigram heads, row $= (62 \bmod V_j) + O_j$; for each of the 8 trigram heads, row $= (120 \bmod V_j) + O_j$.

With real 64-bit multipliers the values are large, but the operations are identical. Since the 16 lookups are determined solely by token IDs, no gradient flows through indices (they are discrete), and only the selected embedding rows receive gradients during training.

### 9.5 Lookup and injection into the four streams

**Lookup.** Let $E_j \in \mathbb{R}^{V_j \times 128}$ be head $j$'s slice of the table. Then

$$
e^{ng}_t = \operatorname{concat}_{j=1}^{16} E_j[\operatorname{id}_{n(j),j}(t)] \in \mathbb{R}^{2048},
$$

where $n(j)=2$ for $j\le 8$ and $n(j)=3$ for $j\ge 9$.

**Projections.** Let $\mathbf{H} \in \mathbb{R}^{4 \times 2048}$ be the current residual streams at layer 2 (flattened as 8192 values) **before** attention. PLE computes:

- **Keys for each stream:** $k = W_k e^{ng}_t \in \mathbb{R}^{8192}$, where $W_k \in \mathbb{R}^{8192 \times 2048}$; reshape to four 2048-d keys $k_c$ and apply per-stream RMSNorm: $\hat{k}_c = \operatorname{RMSNorm}_{2048}(k_c)$.
- **One shared value:** $v = W_v e^{ng}_t \in \mathbb{R}^{2048}$, where $W_v \in \mathbb{R}^{2048 \times 2048}$. The same $v$ is offered to every stream.
- **Queries from the streams:** for each branch $c$, $\hat{h}_c = \operatorname{RMSNorm}_{2048}(\mathbf{H}_c)$ (independent per-stream RMSNorm).
- **Per-stream scalar score and gate:**

$$
s_c = \frac{1}{\sqrt{2048}}\, \langle \hat{h}_c,\; \hat{k}_c \rangle,
\qquad
a_c = \operatorname{sign}(s_c)\,\sqrt{|s_c|},
\qquad
g_c = \sigma(a_c) \in (0,1).
$$

The square-root-of-absolute-value is a variance-stabilising / contrast-enhancing transform before the sigmoid; its absolute value is clamped to at least $10^{-6}$ in code. The gate $g_c$ depends on how well the stream's current state matches the projected n-gram key.
- **Gated values:** $u_c = g_c\, v \in \mathbb{R}^{2048}$ for $c=1,\dots,4$; flatten to $u \in \mathbb{R}^{8192}$.

**Local dilated convolution.** The gated values are normalised per stream and passed through a causal depthwise convolution with kernel size 4 and **dilation 3**, then SiLU:

$$
n_c = \operatorname{RMSNorm}_{2048}(u_c),
\qquad
c_{c,t} = \operatorname{SiLU}\!\left(\sum_{d=0}^{3} w_{c,d} \odot n_{c,\,t-3d}\right),
$$

where $w_{c,d} \in \mathbb{R}^{2048}$ are per-channel convolution weights for stream $c$ (the depthwise convolution has 8192 independent channels, so each stream has its own 2048 filters of kernel size 4; no bias). The four taps are at positions $t$, $t-3$, $t-6$, and $t-9$: a receptive field spanning 10 token positions (up to 12 when combined with the trigram context at each tap). The convolution adds local lexical smoothing beyond a single n-gram: for example, the token at $t$ influences positions $t$, $t+3$, $t+6$, and $t+9$ downstream.

**Output and residual addition.**

$$
\operatorname{PLE}_t = u_t + c_t \in \mathbb{R}^{8192},
\qquad
\mathbf{R}_c \leftarrow \mathbf{R}_c + \operatorname{PLE}_{t,c} \quad\text{for } c=1,\dots,4.
$$

This addition happens immediately before the layer-2 attention GR read. There is **no GR write gate around PLE**; PLE has its own per-stream gates $g_c$ inside. Each stream $c$ receives its own gated and convolved update $\operatorname{PLE}_{t,c}$; no scalar is shared across streams.

**Cache state.** Besides the 2-token ID history, PLE needs the last 9 **normalised** gated-value vectors $n$ that feed the dilated convolution (`short_conv_state_len = (4-1)*3 = 9`). That is $9 \times 8192$ values ≈ 144 KiB in BF16 per sequence, tiny compared with the QSA KV cache.

### 9.6 Why layer 2? Evidence and trade-offs

The Qwen3.8-Next report ablates PLE placement under a fixed n-gram parameter budget (Table 7 there). On their nine-benchmark average:

- without n-gram embeddings: **45.44**;
- one layer at layer 2: **47.94** (best single placement);
- layer 1: 47.30; layer 3: 46.76; layer 15: 47.37; layer 25: 47.40;
- two layers (2 + 15): 47.01; (2 + 25): 47.75.

No single depth dominated catastrophically; early layers were strong, and a single PLE layer matched or beat two-layer splits. The report chose **layer 2** partly because early injection lets all later layers use the features, and partly for an inference reason: the 16-row lookup for layer 2 can be prefetched from host memory while layer 1 is computing. This is a precursor ablation, not a Qwen4 benchmark, but it explains the design choice.

**Why not put PLE at layer 1?** Layer 1 also scored well, but prefetch overlap with a preceding layer would be absent; layer 2 gives one full layer of compute before the rows are needed. More layers would multiply table parameters or split them, with no consistent benefit in the ablation.

### 9.7 PLE parameter and runtime accounting

| Item | Value |
|---|---:|
| N-gram orders | 2 (bigram) and 3 (trigram) |
| Heads per order | 8; total 16 heads |
| Embedding dim per head | 128 |
| Head vocab sizes | distinct primes ≈10,000,000 |
| Padded total rows | 160,003,584 |
| **Table parameters** | **20,480,458,752 (≈20.48B)** |
| Table size BF16 / FP8 | ≈38.1 GiB / ≈19.1 GiB |
| Lookup per token | 16 rows × 128 values = 2,048 values = 4 KiB BF16 |
| PLE projection parameters (`W_k`, `W_v`, norms, conv) | ≈21.03M, active at layer 2 |
| Conv state per sequence | last 9 normalised gated-value vectors ($n$) ≈144 KiB BF16 |
| Token-ID state per sequence | last 2 token IDs |

### 9.8 PLE pitfalls

- **The table is keyed by token IDs, not hidden states.** If a serving stack changes tokenisation, control-token IDs, or placeholder expansion, the n-gram keys change; use the checkpoint's own tokenizer/processor.
- **Hashing is deterministic and layer-specific.** Multipliers depend on seed and PLE layer index; recomputing them with a different hash function or ignoring offsets breaks the table layout.
- **Reset at EOS.** The reference shifts tokens while ignoring EOS, using EOS for out-of-segment positions; text after an EOS or document boundary must not form n-grams across the boundary.
- **All four streams, before attention.** PLE modifies the residual state at layer 2 *before* the layer's attention GR read; it is not inserted inside the attention block, and it is not wrapped in another GR read/write.
- **Offloading is a deployment detail.** The math is unchanged whether rows are fetched from HBM, host RAM, or SSD; only latency/throughput changes. The deterministic row indices are what make prefetching possible.
- **Table size vs active compute.** Quoting PLE as “20B active parameters” is wrong: only 16 rows (4 KiB BF16) plus ~21M projection params participate per token.

---

## 10. Output head, sampling, and Multi-Token Prediction (MTP)

> **Prerequisites for this section.** Softmax, logits, cross-entropy, autoregressive generation, and the basic idea of speculative decoding (draft cheaply, verify with the target). We define the MTP block and the acceptance rule below.

### 10.1 Final read, LM head, and sampling

After layer 40, the residual state $\mathbf{R}^{(40)} \in \mathbb{R}^{4 \times 2048}$ passes through the final GR read (no write):

$$
h_{\text{final}} = \frac{1}{4}\sum_{c=1}^{4} G^{\text{final}}_c \odot \operatorname{RMSNorm}(\mathbf{R}^{(40)}_c)
\in \mathbb{R}^{2048}.
$$

The **LM head** is a bias-free linear map $W_{\text{lm}} \in \mathbb{R}^{248320 \times 2048}$ (untied from the input embedding table; `tie_word_embeddings: false`):

$$
\ell = W_{\text{lm}}\, h_{\text{final}} \in \mathbb{R}^{248320},
\qquad
p(y \mid \text{context}) = \operatorname{softmax}(\ell).
$$

- **Training** computes cross-entropy between $\operatorname{softmax}(\ell)$ and the next ground-truth token.
- **Inference** either selects $\arg\max_y \ell_y$ (greedy) or samples after temperature scaling and top-$k$/top-$p$ filtering. Qwen4's card recommends (for its released checkpoint): thinking mode `temperature=1.0, top_p=0.95, top_k=20`; non-thinking mode `temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`. Default `generation_config.json` has `temperature=1.0, top_p=0.95, top_k=20`. EOS stopping uses the configured end tokens (`<|im_end|>` and the base EOS ID).
- **Reasoning effort is not an architectural branch.** `reasoning_effort` (`xhigh`, `high`, `low`, `off`) controls prompt/control tokens that steer how many thinking tokens the model generates. The same 40 layers, MoE, and LM head produce both reasoning and answer tokens.
- **Tool calls are token sequences.** A tool call is emitted as structured text (Qwen4's native XML format: `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`). A serving parser detects complete calls and returns them in the API response; the model itself has no separate “tool head”. Tool results are appended to context on the next turn.

### 10.2 The autoregressive loop with stateful caches

At each decoding step:

1. The newly generated token ID is embedded to $\mathbb{R}^{2048}$ and widened to four streams.
2. Tokens pass through all 40 layers. GDN layers update their per-sequence recurrent and convolution states; QSA layers append the new K/V to the KV cache and update compressed indexer blocks.
3. The final GR read and LM head produce logits; a token is sampled.
4. The token is appended to the context and the loop repeats until an EOS token or a length/tool/stop condition.

Because the GDN state is fixed-size and the QSA KV cache grows only in 10 layers, the **marginal memory per generated token** is 20 KiB in BF16 (plus indexer block keys every 4 tokens), not 80 KiB as in a 40-layer dense-KV Transformer. Compute per generated token is linear in context only in the indexer scoring and top-$k$ selection of the 10 QSA layers; GDN per-token work is independent of context length.

### 10.3 Multi-Token Prediction (MTP)

MTP is an optional **speculative decoding accelerator**. It adds one small decoder layer that drafts future tokens one at a time while reusing the same layer weights; the main 40-layer model then checks all drafts in a single forward pass. MTP does not change the main model's output distribution when verification is used correctly, and its weights can be ignored by ordinary non-speculative inference.

![Multi-Token Prediction draft and verify](assets/qwen4-coder/08-multi-token-prediction.png)

*Figure 10.1 — Top: one shared MTP layer fuses the target model's HC hidden state with the next token's embedding, runs one QSA+MoE decoder layer, and shares the target LM head to draft a token. Bottom: the 40-layer target verifies a block of drafts in one parallel pass and accepts only target-consistent tokens.*

#### 10.3.1 MTP architecture

From Qwen4's weight index, the MTP module contains:

- `mtp.pre_fc_norm_hidden` (one RMSNorm over the flattened 4×2048 = 8192 HC state), `mtp.pre_fc_norm_embedding` (RMSNorm over the 2048-d token embedding);
- `mtp.fc_hidden` ($2048 \times 2048$) and `mtp.fc_embedding` ($2048 \times 2048$);
- `mtp.layers.0`: one decoder layer with **Qwen Sparse Attention + MoE + GR**, no PLE;
- `mtp.hyper_connection_mixer`: final GR read for the MTP layer;
- shared target `lm_head` and shared token embedding table.

Let $\mathbf{H}_t \in \mathbb{R}^{4 \times 2048}$ be the target model's HC hidden state at position $t$ **before** the final GR read (the state of the four streams), and let $e(y) \in \mathbb{R}^{2048}$ be the token embedding of the next token $y$. For each stream $c=1,\dots,4$:

$$
u_c = \operatorname{fc}_h\!\left(\operatorname{RMSNorm}_{8192}(\mathbf{H}_{t})\big|_c\right)
\;+\; \operatorname{fc}_e\!\left(\operatorname{RMSNorm}_{2048}(e(y))\right),
\qquad c=1,\dots,4.
$$

Here $\operatorname{RMSNorm}_{8192}(\mathbf{H}_{t})\big|_c \in \mathbb{R}^{2048}$ is branch $c$ of the 4×2048 HC state after one RMSNorm over all 8192 values (matching `pre_fc_norm_hidden`, whose weight has 8192 entries in the serving implementation). The token term is broadcast identically to all four streams; the hidden term is projected per stream by `fc_h`, a 2048→2048 linear map applied to each branch. Calling the resulting state $\mathbf{U} \in \mathbb{R}^{4 \times 2048}$, the MTP layer and read are

$$
\mathbf{H}' = \operatorname{MTPLayer}(\mathbf{U}), \qquad
h' = \operatorname{GRRead}_{\text{final}}(\mathbf{H}') \in \mathbb{R}^{2048},
\qquad
\ell' = W_{\text{lm}} h'.
$$

The same MTP layer weights are **reused for every draft step**: at step 1 it consumes the target hidden $\mathbf{H}_t$ and the embedding of the known next token, producing a draft token and new state $\mathbf{H}'$; at step 2, $\mathbf{H}'$ and the embedding of the newly drafted token feed the same layer again, and so on. During training, the model is trained with **multi-step** next-token prediction (Qwen4 card: “MTP: 1 layer, trained with multi-steps”); the single layer is unrolled over multiple future positions.

**Parameter count.** One MTP layer contributes roughly **0.86B unique parameters**: one QSA layer (≈28.6M), one MoE block (≈809.0M), two GR modules plus final read (≈12.7M), two projection matrices (≈8.4M), and norms. Adding the shared token embedding and LM-head matrices (≈1.02B) to the draft-related total gives ≈1.88B, consistent with the rounded “+2B MTP” in Qwen's model card. The main trunk is not modified by adding MTP.

**QSA index reuse.** Consecutive draft steps query adjacent positions of nearly the same prefix. Qwen3.8-Next reports replacing MTP attention with QSA and **reusing top-$k$ indices across speculative decoding steps** (with no significant change in mean accepted length in their tests). Serving flags such as vLLM's `index_share_for_mtp_iteration: true` and SGLang's equivalent avoid re-running the indexer for every draft step, reducing draft overhead. This reuse is an inference optimisation for adjacent draft queries, not part of the base QSA definition, which otherwise selects indices independently per query and layer.

#### 10.3.2 Speculative decoding: propose, verify, accept

Let the target model be $p$ (the 40-layer model). Suppose the target has already determined the next token $y_1$ and the MTP drafter proposes $K$ further tokens $\hat y_2,\dots,\hat y_{K+1}$ (matching Figure 10.1). The draft is autoregressive inside the MTP head but costs only one tiny layer per draft (plus shared embeddings/head) instead of 40 layers.

1. **Propose.** Run the MTP head $K$ times to obtain draft tokens $\hat y_2,\dots,\hat y_{K+1}$ (typically $K=2$–$3$; vLLM recipes use 2–3, llama.cpp docs show 3 draft tokens).
2. **Verify in parallel.** Reuse the cached target state for the prefix before $y_1$ and feed a block containing $y_1$ followed by the $K$ draft tokens (a block of $K+1$ positions). One causal forward pass yields the target distributions $p_2,\dots,p_{K+1}$ for the draft positions plus one extra next-token distribution after the last draft; all positions are processed together rather than in $K$ sequential passes.
3. **Accept/reject.** For $j=2,\dots,K+1$:
   - *Greedy target decoding:* accept draft $\hat y_j$ if it equals $\arg\max p_j$ (the target distribution at that position); the first mismatch is replaced by the target's argmax and later drafts are discarded.
   - *Sampling:* for a draft token drawn from drafter distribution $q_j$, accept it with probability

     $$
     \alpha_j = \min\!\left(1,\; \frac{p_j(\hat y_j)}{q_j(\hat y_j)}\right);
     $$

     if rejected, draw a replacement from the normalised residual distribution $\propto \max(0, p_j - q_j)$ and stop accepting further drafts. Standard speculative-sampling theory shows the resulting token has distribution exactly $p_j$; the target distribution is preserved.
4. **Advance.** Append the accepted drafts plus one target-provided/corrected token to the sequence and caches, then repeat. If all $K$ drafts are accepted, the extra target distribution after the last draft supplies the next token, so the model advances $K+1$ positions from roughly one target forward pass.

**Expected speedup.** Let $\tau$ be the expected number of output tokens advanced per verification step (accepted drafts plus the one target token). The target performs one forward pass per $\tau$ tokens instead of one per token. The actual speedup is $\tau$ divided by the verification overhead—draft head cost plus the fact that a target forward over the draft block is somewhat heavier than a single-token decode but far cheaper than $K+1$ sequential decodes (memory-bound decode amortises weight reads). If the drafter is poor and $\tau \approx 1$, speculative decoding can be slower than ordinary decoding; disable it in that regime.

**Reported speedups (context-dependent).** The Hugging Face Qwen4 launch blog reports that llama.cpp with 3 draft tokens improved generation speed by **22% on an Apple Silicon M5 with Q4 quantisation**. SGLang's Qwen4 documentation tables report an average **accept length ≈3.3–3.5 output tokens per verification step** for a 4-token draft setup (`NEXTN 3/1/4`) in its RTX PRO 6000 / RTX 5090 8K-input→1K-output tests; SGLang defines this metric as output tokens advanced per verification step, including the target token. These are implementation- and hardware-specific figures, not guaranteed speedups. Qwen's model card also notes that the MTP module was updated on 7 Dec 2026 to improve generation speed without changing main model weights or output quality.

**MTP pitfalls.**

- **The target decides, not the drafter.** Quality is preserved only because verification uses the 40-layer target's probabilities. Do not use draft tokens without verification.
- **`lm_head` and embeddings are shared.** When implementing the MTP head, reuse the target's token embedding table and LM head; do not allocate independent copies.
- **Input to the MTP layer is the 4-stream HC state, not the final 2048-d read.** The serving code applies `pre_fc_norm_hidden` over the full 8192-wide state, applies `fc_h` to each of the four 2048-d branches, and adds the projected token embedding to every branch.
- **No PLE in MTP.** The MTP layer sets `ple_layer_ids = []`; it uses QSA + MoE + GR only.
- **Reasoning/tool tokens count as tokens.** MTP drafts whatever token stream the model is producing; a long reasoning trace or XML tool call is verified token-by-token like any other output.

### 10.4 Coding and agent loop, from the model's perspective

For a coding assistant, the sequence of events is:

1. System/developer instructions, repository context, and user request are tokenised into one prompt.
2. The model may emit reasoning tokens, then code/answer tokens, or a structured tool call.
3. The agent runtime executes the tool (shell, file read, test runner, search) and appends the result as new tokens.
4. The model continues from the extended context, reusing cached GDN/QSA states where the serving stack supports prefix caching.

There is no special “code mode” block: code is ordinary tokens; tools are ordinary tokens; long tool outputs simply extend the context that GDN summarises and QSA selectively attends to. The architectural properties that make this practical are the 1M context window, the small per-token QSA KV footprint, fixed-size GDN state, and sparse compute via MoE.

> [!TIP]
> **Reasoning effort and quality.** Qwen's model card notes that in multi-turn agentic tasks, lowering `reasoning_effort` may speed individual turns but can cause more failures and retries, increasing total time and tokens. The architecture exposes the knob; task-level evaluation should decide its setting.

---

## 11. Shapes, parameter budget, cache, and compute

> **Prerequisites for this section.** Comfort with parameter counts (matrix rows × columns), binary units (1 KiB = 1024 bytes, 1 GiB = $2^{30}$ bytes), and big-O notation.

### 11.1 Reference tensor shapes

Per batch element, at sequence length $S$.

| Tensor | Shape | Notes |
|---|---|---|
| `input_ids` | $[S]$ | BPE IDs from a 248,320 vocabulary; visual placeholders expanded. |
| Token embedding $E_{\text{tok}}[x]$ | $[S, 2048]$ | Visual token vectors replace image/video pads. |
| Residual state $\mathbf{R}$ | $[S, 4, 2048]$ | 8192 values per token. |
| GR read gates $g$ | $[S, 4, 2048]$ | Values in $(0,1)$. |
| GR write scales $s$ | $[S, 4]$ | Values in $(0,2)$. |
| GDN Q, K | $[S, 16, 128]$ each | L2-normalised; Q scaled by $1/\sqrt{128}$. |
| GDN V | $[S, 32, 128]$ | Two V heads per Q/K head. |
| GDN recurrent state $S_t$ | $[32, 128, 128]$ per layer | Per sequence; cache. |
| GDN output | $[S, 32, 128] \to [S, 4096] \to [S, 2048]$ | Gated RMSNorm + `out_proj`. |
| QSA Q | $[S, 16, 256]$ | RMSNorm + partial M-RoPE on 64 dims. |
| QSA output gate $G$ | $[S, 16, 256]$ | Flattened to 4096, sigmoid before `o_proj`. |
| QSA K, V | $[S, 2, 256]$ each | Cached; GQA 8 query heads per KV head. |
| QSA indexer query | $[S, 4, 128]$ | RMSNorm + partial RoPE on 64 dims. |
| QSA indexer key | $[S, 128]$ | Pooled over 4 valid tokens → [blocks, 128]. |
| QSA selected index set $\mathcal{S}_i$ | $\le 2{,}051$ token indices | 512 blocks × 4 + up to 3 tail tokens. |
| MoE router logits | $[S, 256]$ | Softmax → top-8 → renormalise. |
| MoE expert output | $[S, 2048]$ | 8 routed × 2048-d + gated shared 2048-d. |
| PLE lookup rows | $[S, 16, 128]$ | 8 bigram heads + 8 trigram heads. |
| PLE context embedding | $[S, 2048]$ | Concatenated rows. |
| PLE update | $[S, 4, 2048]$ | Added to residual streams at layer 2. |
| Final hidden state | $[S, 2048]$ | Final GR read. |
| LM logits | $[S, 248{,}320]$ | Untied LM head. |
| MTP fusion input | $[S, 4, 2048]$ | Hidden stream norm/projection + token embedding. |
| Vision input patches | $[N_{\text{patch}}, 1536]$ | $N_{\text{patch}} = T_p H_p W_p$; each patch is $3\times2\times16\times16$. |
| Vision patch tokens after embedding | $[N_{\text{patch}}, 1152]$ | Conv3d with kernel $(2,16,16)$. |
| Vision merged visual tokens | $[N_{\text{vis}}, 2048]$ | $N_{\text{vis}} = N_{\text{patch}}/4$. |

### 11.2 Parameter budget

The following table resolves the several parameter numbers in Qwen's card and blog. Values are computed from the released config shapes; the total matches the Hugging Face safetensors total within rounding and a few small norm vectors.

| Component | Stored parameters | Active per token? | Notes |
|---|---:|---|---|
| Token embedding $E_{\text{tok}}$ | 0.509B | Row lookup only | 248,320 × 2048; every token reads one 2048-d row. |
| LM head $W_{\text{lm}}$ | 0.509B | Full 2048 → 248,320 matmul | Untied from embedding. |
| 30 × GDN layer | 1.012B | All | 33.72M per layer; 30 layers. |
| 10 × QSA layer | 0.286B | All | 28.57M per layer incl. indexer; 10 layers. |
| 80 × GR + final GR read | 0.343B | All | 4.235M per GR × 80 + 4.202M final read. |
| MoE routed experts | 32.212B | 8/256 per token per layer → ≈1.006B active | 256 experts × 3.146M × 40 layers = 32.212B. |
| MoE shared experts + gates + routers | 0.147B | All shared; router full | 0.126B shared + 0.021B routers + 0.00008B shared gates. |
| **MoE total** | **32.359B** | **≈1.153B active** | ≈809.0M per layer × 40. |
| PLE projection + conv + norms (layer 2) | 0.021B | At layer 2 only | 21.03M; active when layer 2 runs. |
| **Core text model (all above)** | **35.038B (≈35.04B)** | | Matches Qwen's “35B” and community “35.04B core text weights”. |
| Vision tower (ViT-27 + merger) | ≈0.447B (446,571,248) | Only for image/video input | Adds to ≈35.48B if you count multimodal backbone. |
| PLE n-gram table (layer 2) | 20.480B | 16 row reads/token only | 160,003,584 rows × 128; 38.1 GiB BF16 / 19.1 GiB FP8. |
| MTP module (1 layer + fusion) | ≈0.859B | Only when drafting | Shares target token embeddings and LM head. |
| **Grand total** | **≈56.82B** | | HF safetensors metadata total: **56,823,261,843** parameter elements (≈56.823B; small differences from the table come from norms and auxiliary buffers). |

**Why three different “size” claims appear:**

- **“35B”** in Qwen's model card refers to the **core text backbone** (35.04B), not counting the vision tower (0.45B), the 20.48B PLE table, or the 0.86B MTP layer.
- **“56B”** in the Hugging Face blog and the checkpoint metadata is the **whole stored model** including PLE table, vision tower, and MTP.
- **“+2B MTP”** is consistent with counting the MTP layer plus the reused embedding and output-head matrices: ≈0.86B unique + 1.02B shared ≈1.88B ≈2B (this is an accounting reconciliation, not a separate published breakdown).

### 11.3 What “active parameters” means

“Active parameters” is a compute convention, not a uniquely defined count. For Qwen4-35B-A3B:

| Accounting convention | Components included | Sum |
|---|---|---:|
| **Backbone transform per text token** (closest to Qwen's “~3B active”) | 30 GDN + 10 QSA + GR reads/writes + active MoE (8 routed + shared + router) + PLE projections | **≈2.81B** |
| + full output head | adds 2048 → 248,320 projection for the predicted token | **≈3.32B** |
| + vision tower for multimodal input (HF blog's “~3.8B active”) | adds ViT-27 + merger forward for image/video patches | **≈3.77B** |
| Input embedding | one row lookup, not a full matrix multiply; table is still stored | not counted in compute; 0.509B stored |

Two clarifications:

1. **The PLE table is storage, not active compute.** Reading 16 rows of 128 values is 2,048 values per token; the full 20.48B table is not multiplied.
2. **MTP is an optional extra.** When drafting, each draft step executes one MTP layer (≈0.86B unique weights) plus the shared LM head; verification runs the full 40-layer target on $K+1$ positions. “3B active” describes a normal target-model token, not the combined draft+verify cost of speculative decoding.

### 11.4 Cache and memory at long context

All numbers are **per sequence** (one request); multiply by concurrent sequences for total batch memory, then add weights, activations, and indexer/allocator overhead. Precision names: BF16 is 16-bit brain floating point, FP8 is 8-bit floating point, and NVFP4 is 4-bit block-scaled floating point.

| Item | Formula | BF16 | Notes |
|---|---|---:|---|
| GDN recurrent state, 30 layers | $30 \times 32 \times 128 \times 128 \times 2$ bytes | 30 MiB | Constant in context length. |
| GDN conv state, 30 layers | $30 \times 8192 \times 3 \times 2$ bytes | ≈1.41 MiB | Three previous positions per channel. |
| PLE context + conv state | 2 token IDs + 9 × 8192 values | ≈144 KiB | Only at layer 2. |
| QSA KV cache, 10 layers | $10 \times 2\text{ heads} \times 256 \times 2\,(K,V) \times 2$ bytes × $L$ | 20 KiB per token → **20 GiB at 1M** | NVFP4 KV cache ≈5.6 GiB at 1M. |
| QSA indexer compressed keys, 10 layers | $10 \times (L/4) \times 128 \times 1$ byte (FP8) | 32 MiB per 1M tokens per layer → **320 MiB (0.3125 GiB) at 1M** | BF16 would be 640 MiB (0.625 GiB). |
| **Total state at 1M context** | | **≈20.34 GiB** | 20 GiB KV + 0.3125 GiB indexer + 0.0307 GiB GDN ≈ 20.343 GiB BF16, plus small PLE state and allocator overhead. |
| **Compare:** dense 40-layer GQA KV at 1M | $40 \times 2\text{ KiB/token} \times 1\text{M}$ | 80 GiB | Same 2×256 KV geometry at every layer. |

> [!NOTE]
> With an NVFP4 QSA KV cache the dominant 20 GiB term drops by about 3.6× to ≈5.6 GiB, plus the indexer cache and GDN state. Concurrent requests have separate caches: the 20 KiB/token BF16 KV cost (and the fixed ≈31 MiB GDN state) multiplies with batch size.

### 11.5 Compute complexity per layer and per token

| Layer type | Prefill over $L$ tokens | Decode one token at context $L$ | Cache growth |
|---|---|---|---|
| GDN (30 layers) | $O(L \cdot d^2)$ projections + $O(L \cdot 32 \cdot 128^2)$ recurrence (chunked parallel kernel) | $O(d^2 + 32\cdot128^2)$ independent of $L$ | Fixed ≈1.05 MiB/layer/sequence |
| QSA (10 layers) | Indexer scores $O(L^2/4)$ + top-$k$ selection + core attention $O(L\cdot 2048)$ | Indexer $O(L)$ with 4×128 heads + core attention $O(2048)$ + gate/projection | KV 2 KiB/token/layer + 32 MiB per 1M tokens per indexer layer |
| MoE (every layer) | Per token: router 2048×256 + 8 experts ×3.146M + shared 3.146M | Same per token | None (weights only) |
| GR (2 per layer) | Per token: ≈8.4M gate matmuls per layer (2 × ≈4.2M) + 8K-d state reads | Same per token | None |
| PLE (layer 2) | 16 row gathers + ≈21M projection matmuls | Same + 9-step conv state | ≈144 KiB/seq |

Big-O hides constant factors: dense attention at 1M tokens is still $O(L^2)$ across its $L$ queries; QSA's indexer scales as $L^2/4$ but with only 4×128-d heads and compressed keys, and core attention is $O(K)$ per query (so $O(LK)$ for a full prefill). The Qwen3.8-Next report measured the combined attention-module kernel speedup at 1M context as **7.6× prefill / 4.9× decode** over dense GQA; see the benchmark conditions in [§7.6](#76-complexity-and-cache). Treat this as a component-level result, not an end-to-end application speedup.

---

## 12. Training, deployment, and what changes in “Coder” variants

> **Prerequisites for this section.** Basic training losses (cross-entropy, KL divergence), parameter-count arithmetic, numeric precision formats (BF16, FP8, NVFP4), and willingness to inspect a checkpoint's `config.json`.

### 12.1 Training objectives visible in the architecture

Qwen's public materials describe the released model as pre-trained and post-trained, but do **not** publish a Qwen4-35B pretraining data mixture, token count, or full post-training recipe. What can be stated from the architecture and reference code:

1. **Main language-modelling loss.** Next-token cross-entropy on the 248,320-way softmax over logits from the final GR read and LM head. In multimodal training, visual tokens in the context are part of the same causal sequence; loss is applied to text targets.
2. **MTP loss.** The single MTP layer is trained with **multi-step** next-token prediction (Qwen4 card). In standard MTP training, each step predicts a further future token from the previous hidden state plus the next token embedding, and a cross-entropy loss is summed over steps. The exact loss weights for Qwen4 are not published.
3. **MoE load-balancing auxiliary loss.** Added during training with coefficient 0.001 (§8.4). It is not present at inference.
4. **QSA indexer training.** Introduced in the Qwen3.8-Next design via dense distillation followed by sparse joint training using KL over block-level attention (§7.7). Qwen4's QSA layers are the production version of this mechanism; Qwen4's own schedule numbers are not published.
5. **Optimizer/schedule.** The precursor report uses Muon for two-dimensional linear weights with AdamW elsewhere and reports stability benefits; Qwen4's exact optimizer state is not in the public model card. This does not affect forward architecture.

What is **not** in the architecture: no separate reasoning module, no separate code expert branch outside the MoE, no external retrieval required, no tool-call head. Post-training tunes the same weights for instruction following, reasoning effort control, tool use, and coding/agentic behaviour.

### 12.2 QSA adaptation and MTP: what was added when

- The model card says **MTP was updated on 7 Dec 2026** to improve generation speed; main model weights were unchanged, so output quality should be unaffected. This matches the separation between target and optional draft head.
- QSA appears in all 10 full-attention slots **and** in the MTP layer. Its top-$k$ indices can be reused across MTP draft iterations.
- The Qwen3.8-Next report (the architectural precursor) describes replacing full-attention layers with QSA during continued pretraining at 256K sequence length; see [§7.7](#77-how-qsa-was-trained-in-the-precursor-report) for the two-stage KL schedule. Do not attribute its step counts or token budgets to Qwen4 itself.

### 12.3 Deployment formats and memory

The architecture is unchanged by precision; storage and bandwidth change. Sizes below are approximate and use decimal GB unless labelled GiB.

| Format | What is stored | Approx. size | Source / notes |
|---|---|---:|---|
| BF16 (official) | All weights including PLE table | 113.6 GB total (HF file metadata) | 33 safetensors shards; `model.safetensors.index.json` reports 113,646,523,896 bytes. |
| BF16, PLE offloaded | Core + vision + MTP on GPU; PLE table on host | ≈72.7 GB GPU + ≈41 GB host RAM | vLLM Qwen4 recipe. |
| FP8 (official) | Weights quantised to FP8 (including PLE table in FP8 in serving) | ≈39.7 GB GPU + ≈20.5 GB host RAM (≈60.2 GB ≈ 56.1 GiB combined, incl. PLE) | vLLM recipe; SGLang rounds the combined total to ≈56 GiB FP8 incl. PLE. |
| NVFP4 (e.g. NVIDIA ModelOpt / RadixArk) | Routed experts NVFP4 (W4A4, group 16); PLE table FP8 E4M3; rest BF16; optional NVFP4 QSA KV cache | ≈44 GiB total incl. PLE | SGLang Qwen4 documentation. |
| GGUF | Q2_K, Q4_K_M, Q8_0 etc. | ≈27.9 GB (Q2_K), ≈32.9 GB (Q4_K_M), ≈49.0 GB (Q8_0), plus optional 0.6 GB vision projector and 1.1–3.8 GB MTP files | `ggml-org/Qwen4-35B-A3B-GGUF` (Dec 2026 file list); MTP supported for speculative decoding in llama.cpp. |
| MLX | 4-bit / 6-bit / oQ4e quantised | Apple Silicon unified-memory sized (tens of GiB) | oMLX / mlx-lm support; MTP and PLE SSD offload in oMLX. |

Serving notes from the official recipes: vLLM and SGLang use `qwen4` tool-call and reasoning parsers, support MTP with 2–3 draft tokens, and allow the indexer cache to be stored in FP8 (`--attention-config.indexer_kv_dtype fp8` / `--qsa-indexer-dtype fp8_e4m3`). These runtime choices do not alter the block graph.

### 12.4 What “Coder” versions actually change

Because no official Qwen4-Coder checkpoint exists as of 27 Dec 2026, the concrete Coder variants available are community adaptations. They fall into two kinds of community variant (A and B), followed by a note on official Qwen positioning (C).

**A. Expert pruning (no retraining).** Example: `ManniX-ITA/Qwen4-27B-A3B-Coder` (16 Dec 2026; expert map updated 17 Dec 2026).

| Property | Qwen4-35B-A3B | Qwen4-27B-A3B-Coder | Architectural change? |
|---|---:|---:|---|
| Routed experts per layer | 256 | **192** (64 dropped per layer) | Yes: per-layer prune map drops and remaps expert/router rows (256 → 192 logits). |
| Top-$k$ routed per token | 8 | 8 | No. |
| Core text weights | 35.04B | 26.98B | Fewer expert rows; all other tensors bit-identical. |
| Routed expert weights | 32.21B | 24.16B | Dropped experts removed. |
| N-gram (PLE) table | 20.48B | 20.48B unchanged | No. |
| Vision tower / tokenizer / chat template | unchanged | unchanged | No. |
| MTP head | 0.86B | 0.66B (pruned same way) | Fewer expert rows. |
| BF16 checkpoint | 113.6 GB | 97.1 GB | Storage only. |
| Active parameters | ≈3B | ≈3B | Same top-8 count. |

The pruning method (from the card): generate a corpus by running the original model on agentic coding, code, tool-calling, multilingual, math, image, and chat prompts; replay it through each layer and score each expert's “damage” when removed and replaced by the router's 9th choice; combine domain-weighted damage ranks and drop the lowest 64 experts per layer with code/agentic domains weighted most. No weights are trained; retained expert rows are bit-identical to the original and router rows are the corresponding kept subset (sliced/reindexed from 256 to 192). These benchmark numbers and the pruning recipe are the card's own claims, not independently verified here: HumanEval+ 91.5% vs original 92.7%, MultiPL-E 87.3% vs original 86.3%, and held-out agentic/code loss increases of +0.0152/+0.0235 nats; science and general chat degrade more. For architecture purposes, read every “256 experts / top-8” in this guide as “192 experts / top-8” for this derivative; everything else (GDN, QSA, GR, PLE, vision, MTP structure) is unchanged.

**B. Fine-tuning or distillation of the full model.** Examples include `Rumiii/Qwen4-35B-A3B-Fable-5-Coder` and many others. These keep the 256-expert / top-8 architecture, PLE, vision tower, and QSA/GDN stack untouched; only weights are updated by supervised fine-tuning or distillation. Architecture sections of this guide apply verbatim.

**C. Official Qwen positioning.** Qwen's own model card markets Qwen4-35B-A3B for coding and agentic work (terminal benchmarks, frontend/3D/game development with tools, long-horizon tasks) and for visual coding deliverables. It is a general multimodal model trained and post-trained for these uses, not a separately architected “Coder” network.

### 12.5 Verifying a Qwen4 Coder checkpoint

Given any checkpoint claiming to be a Qwen4-family Coder, open its `config.json` and check these fields. The second column lists the Qwen4-35B-A3B reference value for the field named in the first column; a legitimate “Coder” derivative may differ systematically (for example, 192 experts if pruned), but these are the fields that define the architecture.

| Config field | Qwen4-35B-A3B value | Why it matters |
|---|---|---|
| `architectures` | `["Qwen4MoeForConditionalGeneration"]` | Needs Qwen4-aware modeling code (`qwen4_moe`). |
| `text_config.hidden_size` | 2048 | Residual width and all projections. |
| `text_config.num_hidden_layers` | 40 | 10 macro-blocks. |
| `text_config.layer_types` | 30 `"linear_attention"` + 10 full-attention (stored as `"full_attention"`), 3 GDN then 1 QSA repeating | Hybrid cadence. |
| `text_config.head_dim`, `num_attention_heads`, `num_key_value_heads` | 256, 16, 2 | QSA geometry and GQA 8:1. |
| `text_config.rope_parameters.partial_rotary_factor`, `text_config.rope_parameters.mrope_section`, `text_config.rope_parameters.rope_theta` | 0.25, [11,11,10], 10,000,000 | M-RoPE; 64 of 256 dims rotated. |
| `text_config.indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`, `indexer_budget`, `indexer_compress_ratio` | 4, 1, 128, 2048, 4 | QSA indexer MQA 4:1; 512 blocks = 2048 tokens. |
| `text_config.num_experts`, `num_experts_per_tok` | 256, 8 | MoE width (192 for the pruned Coder example). |
| `text_config.moe_intermediate_size`, `shared_expert_intermediate_size` | 512, 512 | Expert MLP width. |
| `text_config.hc_count`, `hc_lowrank` | 4, 256 | Gated Residual streams and gate bottleneck. |
| `text_config.ple_layer_ids`, `ngram_size`, `heads_per_ngram`, `ple_embed_dim`, `ngram_vocab_size_base`, `ple_conv_kernel_size` | [2], 3, 8, 2048, 10,000,000, 4 | PLE at layer 2; 16 heads; dilated conv. |
| `text_config.vocab_size`, `tie_word_embeddings` | 248,320, false | Untied LM head. |
| `vision_config` | depth 27, hidden 1152, heads 16, intermediate 4304, patch 16, temporal 2, spatial merge 2, out 2048 | ViT-27 + 2×2 merger. |
| `mtp` / `mtp_num_hidden_layers` | 1 QSA+MoE decoder layer + GR; no GDN or PLE; MTP rope theta 10,000,000 | Single shared MTP layer. |

If a checkpoint called “Qwen4-Coder” has a different layer count, hidden size, attention mechanism, or no PLE/MoE/GR, it is not a pruning/fine-tune of Qwen4-35B-A3B under a different name; treat it as a new architecture and re-derive its data flow.

---

## 13. Cheat sheet, glossary, and references

### 13.1 One-page equation sheet

**Gated Residual read/write (per block):**

$$
\widehat{\mathbf{R}}_c = \operatorname{RMSNorm}(\mathbf{R}_c;\gamma_c),\quad
G = \operatorname{unvec}\,\sigma\!\Big(W_u\,\operatorname{SiLU}\big(\tfrac14 W_d \operatorname{vec}(\widehat{\mathbf{R}})\big)\Big),
\quad
x = \frac14\sum_{c=1}^4 G_c \odot \widehat{\mathbf{R}}_c,
$$

$$
s = 2\sigma\!\big(\tfrac14 W_w \operatorname{vec}(\widehat{\mathbf{R}})\big),\quad
y = F(x),\quad
\mathbf{R}'_c = \mathbf{R}_c + s_c\,y.
$$

**Gated DeltaNet (per value head):**

$$
\beta_t = \sigma(W_b x_t),\qquad
\alpha_t = \exp\!\big(-\exp(A_{\log})\odot\operatorname{softplus}(W_a x_t + \text{dt\_bias})\big),
$$

$$
\widetilde S = \alpha_t S_{t-1},\qquad
e_t = v_t - \widetilde S^\top k_t,\qquad
S_t = \widetilde S + \beta_t k_t e_t^\top,\qquad
y_t = \frac{1}{\sqrt{128}} S_t^\top q_t,
$$

$$
o_{t,h} = \gamma \odot \operatorname{RMSNorm}_{128}(y_{t,h}) \odot \sigma(z_{t,h}),\quad h=1,\dots,32,
\qquad
y^{attn}_t = W_o\operatorname{concat}(o_{t,1},\dots,o_{t,32}) \in \mathbb{R}^{2048}.
$$

Here $q_t$ in the recurrence is the L2-normalised query head before the $1/\sqrt{128}$ factor, and $W_o$ maps the concatenated output of all 32 value heads (4096 values) back to 2048.

**QSA indexer and core attention:**

$$
\bar k_b = \operatorname{PRoPE}\!\left(\operatorname{RMSNorm}\Big(\tfrac14\textstyle\sum_{u=0}^{3}k_{4b+u}\Big),\,4b\right),\quad
I_{ib} = \frac{1}{\sqrt{128}}\sum_{h=1}^{4}\operatorname{ReLU}\big(\langle \tilde q_{i,h}^{idx}, \bar k_b\rangle\big),
$$

$$
\mathcal B_i = \operatorname{TopK}_{512}\{I_{ib}:\text{ eligible complete block } b\},\quad
\mathcal S_i = \operatorname{Expand}(\mathcal B_i)\cup\{4\lfloor(i+1)/4\rfloor,\dots,i\},
$$

$$
a_{ij} = \operatorname{softmax}_{j\in\mathcal S_i}\!\left(\frac{q_i^\top k_j}{\sqrt{256}}\right),\quad
h_i = \sum_{j\in\mathcal S_i} a_{ij}v_j,\quad
y_i^{attn} = W_o\big(\operatorname{vec}(h_i)\odot\sigma(G_i)\big),
$$

where $W_o$ acts after concatenating the 16 head outputs ($16 \times 256 = 4096$) and $G_i$ is the flattened 4096-d query gate.

**MoE:**

$$
p = \operatorname{softmax}(W_r z),\quad
\mathcal S = \operatorname{TopK}_8(p),\quad
w_i = \frac{p_i}{\sum_{j\in\mathcal S}p_j},
$$

$$
f_i(z) = W_{\text{down}}^i\big(\operatorname{SiLU}(W_{\text{gate}}^i z)\odot W_{\text{up}}^i z\big),\quad
y = \sum_{i\in\mathcal S} w_i f_i(z) + \sigma(w_s^\top z) f_s(z).
$$

**PLE:**

$$
\operatorname{id}_{n,j}(t) = \Big(\big(\bigoplus_{p=0}^{n-1}x_{t-p}m_p\big) \bmod V_j\Big)+O_j,\quad
e^{ng}_t = \operatorname{concat}_{j=1}^{16} E_j[\operatorname{id}_j] \in \mathbb{R}^{2048},
$$

$$
s_c = \frac{\langle \operatorname{RMSNorm}_{2048}(\mathbf{H}_c), \operatorname{RMSNorm}_{2048}((W_k e^{ng}_t)_c)\rangle}{\sqrt{2048}},\quad
u_c = \sigma\!\big(\operatorname{sign}(s_c)\sqrt{|s_c|}\big)\,W_v e^{ng}_t,\quad
\operatorname{PLE} = u + \operatorname{Conv}_{k=4,d=3}^{\text{causal,SiLU}}(\operatorname{RMSNorm}(u)).
$$

**MTP fusion and LM head:**

$$
u_c = \operatorname{fc}_h(\operatorname{RMSNorm}_{8192}(\mathbf{H}_{t})|_c) + \operatorname{fc}_e(\operatorname{RMSNorm}_{2048}(e(y))),\quad
\ell' = W_{\text{lm}}\,\operatorname{GRRead}_{\text{final}}(\operatorname{MTPLayer}(\mathbf U)).
$$

### 13.2 Glossary

| Term | Meaning in this guide |
|---|---|
| **Active parameters** | Parameters involved in the forward computation for a token (or for a multimodal/draft forward, depending on convention). Stored parameters include idle experts and unread table rows. |
| **Attention head / GQA / MQA** | An attention head computes one query–key–value subspace. Grouped-query attention (GQA) shares each K/V head among a group of query heads (QSA: 16 Q / 2 KV). Multi-query attention (MQA) shares one K/V head (indexer: 4 Q / 1 K). |
| **Causal mask** | Masking future positions so token $i$ cannot attend to $j>i$. |
| **Chunked parallel scan** | Computing a linear recurrence over a chunk with matrix operations (and a triangular solve for delta rules), then carrying state between chunks. Mathematically equal to the step-by-step recurrence; used for fast prefill/training. |
| **Delta rule** | Memory update that writes only the prediction error $v_t - S^\top k_t$ instead of adding $v_t$ additively. |
| **Depthwise convolution** | A convolution where each channel has its own small filter; no mixing across channels. Qwen4 uses kernel 4 for GDN, and kernel 4 with dilation 3 for PLE. |
| **Dilation** | Spacing between filter taps. Dilation 3 with kernel 4 gives taps at offsets 0, 3, 6, 9. |
| **Fast-weight memory** | A matrix state that stores associations and is updated by the data stream itself, as opposed to weights fixed after training. GDN's $S_t$ is a fast-weight memory. |
| **Gated Residual (GR)** | Qwen4's 4-stream residual read/write mechanism; config fields `hc_count`, `hc_lowrank`. |
| **GDN (Gated DeltaNet)** | Linear-attention/recurrent token mixer using a gated delta rule; 30 of 40 layers. |
| **GQA** | Grouped-query attention; 16 query heads share 2 KV heads in QSA. |
| **Indexer** | Lightweight 4-head MQA network in QSA that scores compressed 4-token blocks and selects top blocks. |
| **KV cache** | Stored key and value vectors for past tokens in attention layers; grows linearly with context in the 10 QSA layers only. |
| **M-RoPE / PRoPE** | Multimodal rotary position embedding: separate positions along temporal, height, width axes. Partial RoPE (PRoPE) rotates only a subset of head dimensions (64 of 256 in core attention; 64 of 128 in the indexer). |
| **MTP (Multi-Token Prediction)** | Auxiliary single-layer module that drafts multiple future tokens for speculative decoding; shared LM head and embeddings. |
| **PLE (Per-Layer Embedding)** | Qwen4's hashed n-gram embedding memory at layer 2; 20.48B-parameter table, 16 row lookups per token. |
| **QSA (Qwen Sparse Attention)** | Sparse attention with a compressed block indexer; 10 of 40 layers and MTP. |
| **RMSNorm** | Normalisation by root mean square of activations. Most hidden-state RMSNorm layers in Qwen4 (GR, QSA, PLE, text norms) use zero-centred gains $\gamma=1+w$; the GDN gated output norm uses a learned gain, and the vision tower uses standard LayerNorm. |
| **SwiGLU / gated MLP** | $\operatorname{SiLU}(W_{\text{gate}}x)\odot W_{\text{up}}x$ followed by $W_{\text{down}}$; used by MoE experts and the shared expert. |
| **Tail tokens** | Up to 3 tokens in the incomplete final block; always appended to QSA's selected set outside the 2,048-token budget. |
| **Top-$k$ routing** | Selecting the $k$ highest-scoring experts (8 of 256 here) per token. |
| **Warm-up / prefill / decode** | Prefill: process the prompt in parallel (chunked). Decode: generate tokens one at a time using cached state. |

### 13.3 References

1. **Qwen Team.** *Qwen4-35B-A3B* model card and files. Hugging Face, Dec 2026. https://huggingface.co/Qwen/Qwen4-35B-A3B (including `config.json`, `preprocessor_config.json`, `README.md`, `README-tokenizer.md`, `model.safetensors.index.json`).
2. **Qwen Team.** *Qwen4-35B-A3B-FP8*. Hugging Face, Dec 2026. https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8
3. **Qiu, Zihan et al. (Qwen Team).** *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*. arXiv:2608.30320, 31 Aug 2026. https://arxiv.org/abs/2608.30320
4. **Hugging Face.** *Welcome Qwen 4: Cutting-edge intelligence on-device*. Blog, 4 Dec 2026. https://huggingface.co/blog/qwen4
5. **Hugging Face Transformers.** Qwen4 reference implementation (`src/transformers/models/qwen4_exp/` and `qwen4_moe/`), `main` branch, Dec 2026. https://github.com/huggingface/transformers
6. **vLLM.** *Qwen/Qwen4-35B-A3B serving recipe*. https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B
7. **SGLang.** *Qwen4-35B-A3B documentation*. https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B
8. **Qwen Cloud.** *Qwen4-35B-A3B* model page. https://www.qwencloud.com/models/qwen4-35b-a3b
9. **ManniX-ITA.** *Qwen4-27B-A3B-Coder* (community expert-pruned Coder variant). Hugging Face, Dec 2026. https://huggingface.co/ManniX-ITA/Qwen4-27B-A3B-Coder
10. **Rumiii.** *Qwen4-35B-A3B-Fable-5-Coder* (community fine-tuned Coder variant). Hugging Face, Dec 2026. https://huggingface.co/Rumiii/Qwen4-35B-A3B-Fable-5-Coder
11. **Qwen4 tokenizer and chat encoding notes** (`README-tokenizer.md`, `processing_qwen4.py`). https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md

### 13.4 Figure credits and reproducibility

- **Figure 2.2** is Qwen's official Qwen4-35B-A3B architecture image, downloaded from the Hugging Face release assets referenced in the HF blog (`qwen4-arch.png`) and embedded locally at `assets/qwen4-coder/qwen4-official-architecture.png`.
- **All other figures** (Figures 2.1, 3.1, 4.1, 5.1, 6.1, 7.1, 8.1, 9.1, 10.1) were created for this guide. Their SVG sources are in `assets/qwen4-coder/src/`; PNG exports are in `assets/qwen4-coder/`.
- **Date and version.** Written 27 Dec 2026 against Qwen4-35B-A3B (released 3 Dec 2026; MTP update 7 Dec 2026) and arXiv:2608.30320v1. If Qwen publishes an official “Qwen4-Coder” checkpoint later, re-run the checklist in [§12.5](#125-verifying-a-qwen4-coder-checkpoint) and update the snapshots in [§1.3](#13-snapshot-of-the-architecture) and [§11.2](#112-parameter-budget).

---

*End of guide.*

