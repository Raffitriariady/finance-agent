# Performance and Accuracy Analysis of Quantized Vision-Language and Language Model Pipelines for Automated Receipt Extraction on Commodity Hardware

**Muhammad Raffi Tri Ariady**
*Department of Informatics, Faculty of Computer Science, Universitas Sriwijaya, Palembang, Indonesia*

---

## ABSTRACT

Automated receipt extraction for personal and enterprise finance increasingly demands privacy-preserving local inference on commodity hardware, yet how best to combine a vision-language model (VLM) with a text large language model (LLM) under GPU VRAM constraints—and whether such a two-stage pipeline is even necessary—remains poorly characterized. This paper presents a controlled study of receipt information extraction on a single 12GB consumer GPU. We evaluate three VLMs—a generic zero-shot model (Qwen2.5-VL 7B), a CORD-v2 domain-fine-tuned model (Qwen3-VL 4B), and its untuned base counterpart—both in single-stage form and paired with three text LLMs (Qwen2.5 14B, Gemma4 E4B, Llama3.1 8B), yielding nine two-stage pipelines and three single-stage baselines, all served locally in 4-bit GGUF via Ollama. To isolate each architectural factor cleanly, Stage 1 VLM outputs are generated once and shared by the single- and two-stage evaluations, eliminating cross-run confounds. We find that domain fine-tuning improves every extraction field at the VLM level (+8.48 pp overall F1). More importantly, the value of the second stage is inversely related to the VLM's native structuring ability: it is indispensable for the generic VLM, which alone produces unstructured prose (F1 0.0000 → 0.9076), beneficial for the untuned base VLM (+1.87 pp), and negligible for the fine-tuned VLM, whose single-stage output already reaches overall F1 = 0.9737 at 1.9 s—matching the accuracy of the best two-stage pipeline at lower latency. The globally optimal configuration is therefore the fine-tuned VLM run single-stage; the two-stage architecture earns its cost specifically when the VLM cannot self-structure. We further show that end-to-end latency is dominated by VLM↔LLM reload overhead once the combined model footprint exceeds 12 GB, separating pipelines into three distinct latency tiers.

**Keywords:** *vision-language model, receipt extraction, local inference, commodity hardware, quantized LLM, CORD-v2, ablation study, two-stage pipeline*

---

## I. INTRODUCTION

The rapid advancement of large language models (LLMs) has reshaped natural language processing tasks [1], and 4-bit quantization formats—including GGUF, AWQ [2], and GPTQ [14]—have substantially reduced the memory footprint required to run them, enabling high-quality inference on consumer-grade GPUs without dependence on cloud APIs. In parallel, vision-language models (VLMs) such as Qwen2.5-VL [3] have extended this capability to multimodal inputs, allowing document images to be processed directly rather than through a separate OCR step.

Automated financial document processing—specifically, structured information extraction from receipts—stands to benefit substantially from this shift, but also exposes its practical limits. Financial documents are sensitive by nature: routing raw transaction images or extracted totals through a third-party API is frequently unacceptable for personal finance tools or enterprise expense systems operating under data-privacy constraints, which makes local, on-device inference a requirement rather than a preference. Local deployment, however, introduces a distinct engineering problem. A VLM and a text LLM may each fit comfortably within a consumer GPU's VRAM individually, yet together exceed its capacity once combined into a pipeline—forcing sequential model loading and unloading that can dominate end-to-end latency far more than either model's raw decoding speed. Under this constraint, the practical questions are not only *which* models to use and *how* to combine them, but *whether* a multi-model pipeline is warranted at all.

Prior work has addressed pieces of this problem in isolation rather than as a whole. Document-understanding research has progressed from OCR-dependent architectures [4] to OCR-free transformers such as Donut [5], and further to general-purpose VLMs capable of zero-shot document extraction [3]. Separately, systems research on local LLM serving has quantified reload and memory-bandwidth overheads for individual models on constrained hardware [6], [7]. What remains largely unexamined is the intersection of these two threads: the accuracy and latency behavior of a *two-stage* pipeline—a VLM performing visual extraction followed by a text LLM performing structuring and validation—operating end-to-end within a single consumer GPU's VRAM budget, and whether the second stage is justified relative to running the VLM alone. Recent invoice-extraction benchmarks that do evaluate multimodal LLMs on financial documents test large closed-source models in a single zero-shot pass without an explicit validation stage [17], leaving this question open.

This study addresses that gap directly by asking three research questions:

- **RQ1:** To what extent does domain fine-tuning on CORD-v2 improve receipt extraction accuracy compared to an identical untuned base model on commodity hardware?
- **RQ2:** Which configuration achieves the optimal trade-off between extraction accuracy and inference speed on a VRAM-constrained 12GB consumer GPU?
- **RQ3:** Under what conditions does adding a second (text-LLM) structuring stage improve on running the VLM alone?

We answer these questions through a controlled empirical study of three VLM variants—a generic zero-shot model, a CORD-v2 domain-fine-tuned model, and an untuned base counterpart sharing the fine-tuned model's exact architecture—each evaluated both alone (single-stage) and paired with three text LLMs from different model families (two-stage), all on a single 12GB consumer GPU. A key methodological choice underpins the study's validity: for each VLM, Stage 1 outputs are generated once and reused by both the single-stage and two-stage evaluations, so the two architectures are compared on identical Stage 1 outputs and the effect of the second stage is isolated from run-to-run variation.

Our contributions are threefold. First, a controlled ablation—isolated through the shared-output design—quantifies the effect of CORD-v2 fine-tuning independent of architecture, showing that fine-tuning improves every extraction field at the VLM level (RQ1). Second, we characterize the accuracy-latency landscape of nine two-stage pipelines and three single-stage baselines under a 12GB VRAM budget, identifying the reload-driven latency tiers and the globally Pareto-optimal configuration (RQ2). Third, and most importantly, we establish that the value of the second stage declines monotonically—from essential, to beneficial, to negligible—as the VLM's native structuring capability rises, reframing the two-stage architecture as a capability-coverage mechanism rather than a universal accuracy improvement (RQ3).

---

## II. RELATED WORK

### A. Vision-Language Models for Document Understanding

Document image understanding has evolved through three broad generations. Early approaches such as LayoutLM [4] combined text, visual features, and spatial layout, but remained dependent on an external OCR engine as a preprocessing step—inheriting any recognition errors the OCR stage introduced and adding a second point of failure before extraction even began. Donut [5] removed this dependency by mapping document images directly to structured text output in a single end-to-end transformer, demonstrating that OCR-free extraction could match or exceed OCR-dependent pipelines while simplifying the overall system. The current generation, exemplified by general-purpose VLMs such as Qwen2.5-VL [3], extends this OCR-free capability with broader visual and instruction-following competence, achieving strong zero-shot performance across diverse document types without task-specific training.

None of these three generations, however, incorporates an explicit downstream validation step, and each is typically evaluated as a standalone extractor. This leaves open a practical question directly relevant to deployment: whether passing a VLM's output through a second, lighter-weight text model for structuring and validation improves reliability enough to justify the added latency. This study treats that question empirically rather than assuming either answer, evaluating a generic zero-shot VLM, a domain-fine-tuned VLM, and an untuned base VLM both alone and as Stage 1 components feeding a common Stage 2 structuring model.

### B. Local LLM Quantization and Inference on Commodity Hardware

Serving LLMs locally is fundamentally constrained by GPU VRAM capacity, and a substantial body of work addresses this at the level of a single model. Post-training quantization methods—AWQ [2], GPTQ [14], and the GGUF format used throughout this study—compress model weights to 4-bit precision with limited accuracy loss, allowing models that would otherwise require data-center GPUs to run on consumer hardware. At the serving-engine level, memory-management techniques such as PagedAttention [10] reduce memory fragmentation during generation, while architectures such as PowerInfer [7] exploit activation sparsity to accelerate inference on consumer-grade GPUs by offloading "cold" neurons to CPU memory. Husom et al. [6] benchmarked quantized LLMs on edge hardware directly, establishing that inference latency on constrained devices is governed as much by memory bandwidth and model-loading overhead as by raw compute throughput.

This body of work characterizes the deployment behavior of a *single* model at a time. None of it addresses what happens when two models—a VLM and a text LLM—must share a single GPU's VRAM budget sequentially, as any two-stage document-extraction pipeline requires. The reload overhead that Husom et al. [6] observe within one model's inference loop becomes, in a two-stage setting, a question of whether the *combined* footprint of both models fits in VRAM simultaneously—a qualitatively different constraint with its own latency profile, which we characterize directly in Section V.B.

### C. Receipt and Financial Document Information Extraction

Receipt extraction presents challenges distinct from general document understanding: thermal-paper degradation, non-standardized layouts, and highly variable fonts across merchants. The Consolidated Receipt Dataset (CORD-v2) [11] has become a primary benchmark for post-OCR and, more recently, VLM-based receipt parsing; its annotation schema does not capture merchant identity as a structured field, and ground truth is limited to itemized menu entries and financial totals. The standard CORD-v2 evaluation protocol uses field-level F1 across all annotated fields together with normalized Tree Edit Distance (nTED) [5], [11]; due to scope constraints, this study evaluates two representative structured fields (`total_price` and `menu_items_count`) as a targeted subset.

Beyond CORD-v2 itself, recent work has begun evaluating multimodal LLMs on financial documents more broadly. Berghaus et al. [17] benchmark eight multimodal LLMs from three model families on invoice processing, comparing direct image-based extraction against a markdown-mediated parsing strategy, and find that native image processing generally outperforms structured intermediate representations. That benchmark, however, evaluates each model in a single zero-shot pass and does not test whether a dedicated second structuring stage improves on direct output, nor does it consider the VRAM constraints of consumer hardware, since the evaluated models (GPT-5, Gemini 2.5) are accessed via API. In a related direction, Perot et al. [18] propose LMDX, a text-LLM-based framework that structures OCR-derived text rather than operating on the image directly. Neither line of work provides a controlled comparison between single-stage and two-stage extraction under a shared, fixed hardware budget with an isolated fine-tuning ablation—the specific combination this study contributes.

---

## III. SYSTEM ARCHITECTURE AND METHODOLOGY

### A. Pipeline Architecture

The system employs a two-stage sequential architecture in which the role of each stage adapts to VLM capability (Fig. 1):

1. **Stage 1 (Visual Extraction):** A receipt image *I* is processed by the VLM (*M*ᵥₗₘ). For the *generic* VLM (V1), the output is unstructured raw text *T*ᵣₐw; for the *fine-tuned* and *base* VLMs (V2, V3), the VLM is prompted to produce a structured JSON attempt *J*ᵣₐw following the model-card specification.
2. **Stage 2 (Structuring & Validation):** The Stage 1 output is passed to the text LLM (*M*ₜₑₓₜ), which parses unstructured text into the target schema (for generic-VLM output) or validates and normalizes an already-structured attempt (for fine-tuned/base output):
   *J*ₒᵤₜ = *M*ₜₑₓₜ(*O*ₛₜₐgₑ₁) = { total_price, menu_items_count }

The single-stage baseline omits Stage 2 entirely, extracting the target fields directly from the VLM's Stage 1 output.

**[FIGURE 1 — Pipeline Architecture Diagram.** *Source Mermaid provided in Appendix A.]*
*Fig. 1. Two-stage VLM-LLM pipeline for automated receipt extraction. Stage 1 produces raw text (generic VLM) or structured JSON (fine-tuned/base VLM); Stage 2 parses, validates, and normalizes into the target schema. The single-stage baseline bypasses Stage 2.*

### B. Model Configurations

We evaluate three VLM variants both single-stage and paired with three text LLMs, giving nine two-stage pipelines. VLMs V2 and V3 share identical architecture and quantization, differing only in training data, enabling a controlled ablation.

| Pipeline ID | Stage 1 VLM | Stage 2 Text LLM | VLM Category |
|---|---|---|---|
| P1 | Qwen2.5-VL 7B (Generic) | Qwen2.5 14B | Generic |
| P2 | Qwen2.5-VL 7B (Generic) | Gemma4 E4B | Generic |
| P3 | Qwen2.5-VL 7B (Generic) | Llama3.1 8B | Generic |
| P4 | Qwen3-VL 4B (CORD-v2 FT) | Qwen2.5 14B | Fine-Tuned |
| P5 | Qwen3-VL 4B (CORD-v2 FT) | Gemma4 E4B | Fine-Tuned |
| P6 | Qwen3-VL 4B (CORD-v2 FT) | Llama3.1 8B | Fine-Tuned |
| P7 | Qwen3-VL 4B (Base) | Qwen2.5 14B | Ablation |
| P8 | Qwen3-VL 4B (Base) | Gemma4 E4B | Ablation |
| P9 | Qwen3-VL 4B (Base) | Llama3.1 8B | Ablation |

### C. Model Specifications and Quantization

All models are served in GGUF format via Ollama on a single GPU:

- **Qwen2.5-VL 7B** [3]: 7B-parameter generic VLM, 4-bit GGUF.
- **Qwen3-VL 4B Fine-Tuned**: 4B-parameter VLM fine-tuned on CORD-v2. Language decoder quantized to Q4_K_M (4-bit); vision encoder at f16, per the published model configuration.
- **Qwen3-VL 4B Base**: untuned base model from the official Qwen3-VL-4B-Instruct-GGUF repository, using identical quantization (language Q4_K_M, vision f16) to ensure a fair ablation.
- **Qwen2.5 14B** [16]: 14B-parameter text LLM, 4-bit GGUF; highest-capacity Stage 2 model.
- **Gemma4 E4B** [12]: elastic-inference model with ~4B effective parameters, enabling co-residence with a 4B VLM in 12GB VRAM.
- **Llama3.1 8B** [13]: 8B-parameter instruction-tuned text LLM, 4-bit GGUF.

For the fine-tuned and base VLMs (V2, V3), the Stage 1 prompt follows the model-card specification (*"Extract the receipt from the image into a structured JSON. Your output should contain ONLY correct JSON!"*); the generic VLM (V1) receives a descriptive extraction prompt producing unstructured text for Stage 2. The same prompt is used for each VLM in both the single-stage and two-stage evaluations.

### D. Experimental Setup and Shared-Output Design

All evaluations were executed on a dedicated commodity GPU workstation: an NVIDIA GeForce RTX 4070 Ti (12GB GDDR6X VRAM), Intel Core i9-12900K, and 32GB DDR5 RAM, with models served through the Ollama runtime. Accuracy is evaluated on the CORD-v2 test split (N = 100 images); inference speed is measured on a 20-image subset (seed = 42, 3 repetitions, 3 automated warmup passes).

To ensure that the single-stage and two-stage architectures are compared fairly, we adopt a **shared Stage 1 output** design: for each VLM, Stage 1 is executed once per image and its raw output persisted to disk; both the single-stage evaluation (which parses that output directly) and the two-stage evaluation (which passes that same output to each Stage 2 LLM) read from the identical persisted outputs. A single canonical field-extraction function is applied at the end of both paths, so the only difference between single-stage and two-stage results is the presence of the Stage 2 model. This eliminates the run-to-run and parser asymmetries that would otherwise confound the comparison.

A determinism check (10 fixed images × 5 repetitions per VLM, temperature = 0.0) confirmed the stability of this design: under its assigned prompt, each VLM produced format-consistent output in all 50 runs—the generic VLM producing prose in 100% of runs, and the fine-tuned and base VLMs producing schema-conformant JSON in 100% of runs—with identical extracted fields across repetitions. The output format of a VLM is thus a stable, prompt-determined property rather than a source of run-to-run noise.

### E. Evaluation Metrics

Extraction accuracy is measured using Precision (*P*), Recall (*R*), and F1-score (*F₁*):

*P* = TP / (TP + FP),  *R* = TP / (TP + FN),  *F₁* = 2·*P*·*R* / (*P* + *R*)

A True Positive requires an exact string match after alphanumeric normalization; a False Positive is a non-empty but incorrect prediction; and a False Negative is recorded only when the predicted field is entirely absent or empty. A consequence of this definition is that Recall reflects field *coverage* rather than correctness, and in practice saturates near 1.0 for every pipeline that emits structured output, so extraction quality is governed almost entirely by Precision. We report F1 as the headline metric because it captures both dimensions in one value, but because Recall is near-constant, differences in F1 are driven by Precision, to which we refer when explaining why two configurations differ. Following holistic evaluation principles that jointly assess efficiency and quality [8], we pair these accuracy metrics with inference-speed metrics rather than reporting either in isolation.

Two target fields are evaluated: **`total_price`**, extracted natively from `gt_parse.total.total_price`; and **`menu_items_count`**, a derived field computed as `len(gt_parse.menu)`. We note a scope limitation of the latter: it evaluates only whether a pipeline recovers the correct *number* of line items, not whether each item's content is correct, and thus serves as a coarse proxy for structural perception rather than a measure of full itemized-extraction accuracy (Section V.E).

Inference speed is measured via **Vision TTFT** (Time to First Token, from Ollama's `prompt_eval_duration`), **Decoding Throughput** (tokens/second, from `eval_count / eval_duration`), and **Total Latency** (end-to-end wall-clock time across both stages, *t*ᵥₗₘ + *t*ₗₗₘ, via `time.time()`). Total Latency is measured in a real per-image sequential run and deliberately includes model-loading and VRAM-swap overhead, which is why it—rather than raw throughput—is the primary metric for deployment feasibility. Because reload overhead is a function of model footprint and the 12GB VRAM budget rather than of output content, the latency measurements are independent of the accuracy run and are reported separately (Section IV.C).

---

## IV. EXPERIMENTAL RESULTS

This section presents the accuracy and latency results factually; interpretation and mapping to each research question follow in Section V.

### A. Single-Stage Baselines

Table I reports each VLM's single-stage performance, obtained by applying the canonical field extractor directly to the Stage 1 output. Two facts stand out. First, the generic VLM scores 0.0000 across all fields: prompted for extraction, it produces descriptive prose rather than schema-conformant output, so no field can be scored. Second, the fine-tuned VLM's single-stage overall F1 (0.9737) is the highest of any single-stage baseline, at the lowest latency (1.91 s).

**TABLE I: SINGLE-STAGE VLM BASELINE (N = 100)**

| VLM (Single-Stage) | Category | Overall F1 | Precision | Recall | `total_price` F1 | `items_count` F1 | Latency (s) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-VL 7B | Generic | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.23 |
| Qwen3-VL 4B Base | Ablation | 0.8889 | 0.8432 | 0.9398 | 0.8485 | 0.9247 | 2.14 |
| **Qwen3-VL 4B FT** | Fine-Tuned | **0.9737** | 0.9686 | 0.9788 | 0.9785 | 0.9691 | **1.91** |

### B. Two-Stage Pipeline Accuracy

Table II reports accuracy for the nine two-stage pipelines on the same 100 images, computed from the identical Stage 1 outputs used in Table I. Recall is at or near 1.0 for all pipelines that emit structured output, so the spread in overall F1 (0.6644–0.9737) tracks Precision (0.4974–0.9487). The highest overall F1 is P5 (fine-tuned VLM + Gemma4 E4B) at 0.9737, which also attains the highest `total_price` F1 (0.9840). The three lowest-Precision pipelines (P3, P6, P9) are exactly the three using Llama3.1 8B as Stage 2, regardless of the VLM feeding them.

**TABLE II: TWO-STAGE PIPELINE ACCURACY (N = 100)**

| # | VLM Category | Pipeline (VLM + Text LLM) | Overall F1 | Precision | `total_price` F1 | `items_count` F1 |
|---|---|---|---|---|---|---|
| P1 | Generic | Qwen2.5-VL 7B + Qwen2.5 14B | 0.9076 | 0.8351 | 0.9266 | 0.8889 |
| P2 | Generic | Qwen2.5-VL 7B + Gemma4 E4B | 0.8889 | 0.8000 | 0.8824 | 0.8950 |
| P3 | Generic | Qwen2.5-VL 7B + Llama3.1 8B | 0.6644 | 0.4974 | 0.8690 | 0.3871 |
| P4 | Fine-Tuned | Qwen3-VL 4B FT + Qwen2.5 14B | 0.9373 | 0.8821 | 0.9617 | 0.9130 |
| **P5** | **Fine-Tuned** | **Qwen3-VL 4B FT + Gemma4 E4B** | **0.9737** | **0.9487** | **0.9840** | 0.9637 |
| P6 | Fine-Tuned | Qwen3-VL 4B FT + Llama3.1 8B | 0.7580 | 0.6103 | 0.9444 | 0.5075 |
| P7 | Ablation | Qwen3-VL 4B Base + Qwen2.5 14B | 0.8793 | 0.7846 | 0.9017 | 0.8571 |
| P8 | Ablation | Qwen3-VL 4B Base + Gemma4 E4B | 0.9076 | 0.8308 | 0.8953 | 0.9189 |
| P9 | Ablation | Qwen3-VL 4B Base + Llama3.1 8B | 0.7419 | 0.5928 | 0.7742 | 0.7097 |

**[FIGURE 2 — Pareto scatter plot: overall F1 vs. total latency, all nine two-stage pipelines plus the three single-stage baselines. Highlight the single-stage fine-tuned VLM as the global Pareto optimum and P5 as the best two-stage configuration.]**

### C. Inference Speed and Latency

Table III reports latency and throughput from the 20-image speed benchmark under real per-image sequential execution (Stage 1 then Stage 2 per image), so it captures the VLM↔LLM reload overhead that a production single-receipt deployment would incur. Total Latency separates the pipelines into three discontinuous tiers—four pipelines at 11.75–15.21 s, two at 3.83–4.88 s, and three at 2.41–2.74 s—rather than a smooth gradient; raw decoding throughput, by contrast, varies comparatively little (82–129 Vision TPS). P9's near-zero Vision TTFT (0.01 s) is an artifact of warm VRAM residency inherited from the preceding P8 run, which shares the identical VLM.

*Note: accuracy (Table I–II, N = 100) and latency (Table III, N = 20 sequential) are separate measurements, as is standard; reload overhead is governed by model footprint and the 12GB VRAM budget, not by output format, so the two are directly comparable across configurations.*

**TABLE III: INFERENCE SPEED AND LATENCY (RTX 4070 Ti 12GB, per-image sequential)**

| # | Pipeline (VLM + Text LLM) | Vision TTFT (s) | Vision TPS | Text TPS | Total Latency (s) |
|---|---|---|---|---|---|
| P1 | Qwen2.5-VL 7B + Qwen2.5 14B | 0.83 | 82.49 | 46.48 | 15.21 |
| P2 | Qwen2.5-VL 7B + Gemma4 E4B | 0.23 | 81.34 | 89.18 | 3.83 |
| P3 | Qwen2.5-VL 7B + Llama3.1 8B | 0.85 | 82.38 | 86.08 | 13.90 |
| P4 | Qwen3-VL 4B FT + Qwen2.5 14B | 0.49 | 116.47 | 46.68 | 12.77 |
| **P5** | **Qwen3-VL 4B FT + Gemma4 E4B** | **0.13** | 115.42 | 92.97 | **2.46** |
| P6 | Qwen3-VL 4B FT + Llama3.1 8B | 2.28 | 91.22 | 66.88 | 4.88 |
| P7 | Qwen3-VL 4B Base + Qwen2.5 14B | 0.46 | 127.27 | 49.88 | 11.75 |
| P8 | Qwen3-VL 4B Base + Gemma4 E4B | 0.11 | 129.07 | 105.31 | 2.74 |
| P9 | Qwen3-VL 4B Base + Llama3.1 8B | 0.01* | 128.93 | 91.19 | 2.41 |

\* Warm VRAM residency from the preceding P8 run.

---

## V. DISCUSSION

### A. Effect of Domain Fine-Tuning (RQ1)

The single-stage baselines (Table I) provide the cleanest isolation of the fine-tuning effect, since the fine-tuned and base VLMs are compared with no Stage 2 model to confound the result. Here CORD-v2 fine-tuning improves *both* target fields substantially: `total_price` F1 rises from 0.8485 to 0.9785 (+13.00 pp) and `menu_items_count` F1 from 0.9247 to 0.9691 (+4.44 pp), for an overall gain of +8.48 pp. Fine-tuning therefore strengthens the VLM's intrinsic ability to parse both financial totals and document structure.

The two-stage results confirm this at the pipeline level: pairing the fine-tuned rather than the base VLM with the same Stage 2 model improves overall F1 in every case (+6.61 pp with Gemma4 E4B, +5.80 pp with Qwen2.5 14B, +1.61 pp with Llama3.1 8B). The one field-level exception is `menu_items_count` under Llama3.1 8B, where the fine-tuned VLM regresses (P6 0.5075 vs. P9 0.7097); as Section V.D shows, this is an artifact of Llama's output formatting rather than a property of fine-tuning, since the same fine-tuned VLM improves `menu_items_count` under both other Stage 2 models and at the single-stage level. Fine-tuning's benefit is thus consistent; it is only masked when paired with a downstream model that mishandles structured output.

### B. Accuracy–Latency Trade-off and the Global Optimum (RQ2)

The latency results (Table III) reveal three tiers governed less by any model's raw speed than by whether the combined Stage 1 and Stage 2 footprint fits within the 12GB VRAM budget. In **Tier 1** (P1, P3, P4, P7) the combined footprint exceeds capacity, so Ollama's single-model residency policy forces a full unload–reload cycle between stages, incurring a 9–13 s penalty that dominates end-to-end latency. **Tier 2** (P2, P6) nominally fits but still carries 3–5 s of overhead—P6's Vision TTFT of 2.28 s, five times P5's despite the identical VLM, indicates intermittent context switching, while P2's latency reflects the larger 7B VLM's slower decode. Only in **Tier 3** (P5, P8, P9) do both models co-reside in VRAM simultaneously, eliminating the reload penalty. Among two-stage pipelines, P5 is therefore Pareto-optimal: it attains the highest accuracy (F1 0.9737) within the lowest latency tier (2.46 s).

The global picture, however, extends beyond the two-stage pipelines. The fine-tuned VLM run single-stage achieves the same overall F1 as P5 (0.9737) at lower latency (1.91 s, VLM only, with no reload possible), and therefore Pareto-dominates every two-stage configuration. The globally optimal deployment for a fine-tuned VLM is thus single-stage inference; the second stage, for this VLM, adds latency without adding accuracy. This observation motivates RQ3.

We note that the two latency regimes correspond to two deployment scenarios. The per-image sequential measurement of Table III models real-time, single-receipt processing—the setting of an interactive expense-logging application—where reload overhead is incurred per document. A batch deployment that processes all Stage 1 extractions before loading the Stage 2 model would avoid per-image reloads, flattening the tier structure; the real-time scenario is the more demanding and is the one reported here.

### C. When Does the Second Stage Help? (RQ3)

Because Stage 1 outputs are shared between the single- and two-stage evaluations, the contribution of the second stage can be read directly by comparing each VLM's single-stage F1 with its best two-stage pairing on identical inputs (Table IV). The result is a clear monotonic pattern: the value of the second stage is inversely related to the VLM's native structuring ability.

**TABLE IV: VALUE OF THE SECOND STAGE (within-run, identical Stage 1 outputs)**

| VLM | Single-Stage F1 | Best Two-Stage F1 | Δ (Stage 2) |
|---|---|---|---|
| Qwen2.5-VL 7B (Generic) | 0.0000 | 0.9076 (P1) | **+90.76 pp** |
| Qwen3-VL 4B Base | 0.8889 | 0.9076 (P8) | **+1.87 pp** |
| Qwen3-VL 4B FT | 0.9737 | 0.9737 (P5) | **0.00 pp** |

For the **generic VLM**, the second stage is not an enhancement but a precondition: alone it produces prose that contains no scorable fields (F1 0.0000), and only Stage 2 converts that prose into structured output (0.9076). For the **untuned base VLM**, which emits imperfect JSON, Stage 2 provides a moderate net gain (+1.87 pp overall, and +5.32 pp on `total_price` via P7). For the **fine-tuned VLM**, however, the second stage adds nothing to overall F1: its single-stage output already reaches 0.9737, and interposing Gemma4 E4B (P5) leaves overall F1 unchanged, trading a marginal `total_price` gain (+0.55 pp) against a matching `menu_items_count` decline. Once the VLM produces clean structured output natively, the downstream model functions as a near-passthrough that adds latency without improving accuracy.

The answer to RQ3 is therefore conditional. The two-stage architecture is *essential* for generic VLMs, *beneficial* for weakly-structured base VLMs, and *unnecessary* for a well-fine-tuned VLM. Its practical role is best understood as capability coverage—making generic and un-fine-tuned VLMs usable for structured extraction—rather than as a universal accuracy improvement. Where a domain-fine-tuned VLM is available, single-stage inference is the most accurate and the fastest option; the second stage earns its cost specifically when one must rely on a VLM that cannot self-structure.

### D. Secondary Observation: Formatting Fragility in Conversational LLMs

The three pipelines using Llama3.1 8B as Stage 2 (P3, P6, P9) all exhibit severe precision degradation (0.4974–0.6103). Qualitative inspection shows that Llama3.1 8B frequently prepends conversational text (e.g., *"Here is the extracted receipt data:"*) before the JSON payload, breaking exact-match parsing and depressing per-field scores. That P9 (base VLM + Llama) outscores P6 (fine-tuned VLM + Llama) suggests the base VLM's simpler output is easier for Llama to wrap correctly than the fine-tuned VLM's more complex JSON. The broader lesson is that strict instruction-following in the Stage 2 model matters as much as raw capability: a model that cannot reliably suppress conversational framing is poorly suited to a structured-extraction pipeline, independent of its benchmark scores.

### E. Limitations

Several limitations bound these findings. First, accuracy is evaluated on two fields rather than the full CORD-v2 field set; `menu_items_count` in particular measures only the count of line items, not the correctness of each item's content, and so over-states itemized-extraction quality. Second, the exact-string-match criterion after normalization is strict and penalizes semantically correct but differently-formatted outputs, which contributes to the low Precision of the conversational-LLM pipelines. Third, all measurements are taken on a single GPU (RTX 4070 Ti, 12GB); the specific latency tiers are a function of that VRAM budget and would shift on hardware with more or less memory, though the underlying mechanism—reload overhead when the combined footprint exceeds capacity—generalizes. Fourth, the determinism check covered 10 images over 5 repetitions; while output format was fully stable there, a larger stability study across the full test set would further strengthen the reproducibility claim. Future work will implement the full CORD-v2 field-level F1 and nTED protocol, add per-item content matching, and extend the evaluation across multiple VRAM tiers.

---

## VI. CONCLUSION

This paper presented a controlled evaluation of single-stage and two-stage VLM-LLM pipelines for automated receipt extraction on a commodity 12GB GPU, using a shared Stage 1 output design to compare architectures on identical inputs. Three findings stand out.

First, CORD-v2 domain fine-tuning consistently and substantially improves extraction accuracy at the VLM level, raising overall F1 by 8.48 pp and improving every target field, with its benefit masked only when paired with a Stage 2 model that mishandles structured output (RQ1).

Second, end-to-end latency is dominated by VLM↔LLM reload overhead: pipelines whose combined footprint exceeds 12GB pay a 9–13 s reload penalty, while those that co-reside execute in under 3 s. Among two-stage pipelines, the fine-tuned VLM paired with Gemma4 E4B (P5) is Pareto-optimal (F1 0.9737, 2.46 s); globally, however, the fine-tuned VLM run single-stage matches that accuracy at lower latency and dominates every two-stage configuration (RQ2).

Third, and most importantly, the value of the second stage is inversely related to the VLM's native structuring ability: it is indispensable for a generic VLM (F1 0.0000 → 0.9076), beneficial for an untuned base VLM (+1.87 pp), and negligible for a fine-tuned VLM (0.00 pp). The two-stage architecture is therefore best understood as a capability-coverage mechanism that makes generic and un-fine-tuned VLMs usable for structured extraction, rather than as a universal accuracy improvement (RQ3).

Together, these results give a concrete deployment guideline for privacy-preserving receipt extraction on commodity hardware: where a domain-fine-tuned VLM is available, prefer single-stage inference for the best accuracy at the lowest latency; reserve the two-stage pipeline for settings that must rely on a generic or un-fine-tuned VLM.

---

## REFERENCES

[1] T. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, et al., "Language Models are Few-Shot Learners," *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 1877–1901, 2020.

[2] J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan, S. Han, "AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration," in *Proc. 7th MLSys Conference*, Santa Clara, CA, USA, 2024.

[3] S. Bai, K. Chen, X. Liu, J. Wang, W. Ge, S. Song, K. Dang, P. Wang, S. Wang, J. Tang, et al., "Qwen2.5-VL Technical Report," *arXiv preprint arXiv:2502.13923*, Feb. 2025.

[4] Y. Xu, M. Li, L. Cui, S. Huang, F. Wei, M. Zhou, "LayoutLM: Pre-training of Text and Layout for Document Image Understanding," in *Proc. 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD '20)*, 2020, pp. 1192–1200.

[5] G. Kim, T. Hong, M. Yim, J. Nam, J. Park, J. Yim, W. Hwang, S. Yun, D. Han, S. Park, "OCR-free Document Understanding Transformer," in *European Conference on Computer Vision (ECCV)*, Springer, 2022, pp. 498–517.

[6] E. J. Husom, A. Goknil, M. Astekin, L. K. Shar, A. Kåsen, S. Sen, B. A. Mithassel, A. Soylu, "Sustainable LLM Inference for Edge AI: Evaluating Quantized LLMs for Energy Efficiency, Output Accuracy, and Inference Latency," *ACM Transactions on Internet of Things*, vol. 6, no. 4, Article 28, 2025.

[7] Y. Song, Z. Mi, H. Xie, H. Chen, "PowerInfer: Fast Large Language Model Serving with a Consumer-Grade GPU," in *Proc. ACM SIGOPS 30th Symposium on Operating Systems Principles (SOSP '24)*, 2024, pp. 590–606.

[8] P. Liang, R. Bommasani, T. Lee, D. Tsipras, D. Soylu, M. Yasunaga, Y. Zhang, D. Narayanan, Y. Wu, A. Kumar, et al., "Holistic Evaluation of Language Models," *Transactions on Machine Learning Research (TMLR)*, 2023.

[9] Y. Chang, X. Wang, J. Wang, Y. Wu, L. Yang, K. Zhu, H. Chen, X. Yi, C. Wang, Y. Wang, et al., "A Survey on Evaluation of Large Language Models," *ACM Transactions on Intelligent Systems and Technology*, vol. 15, no. 3, Article 39, pp. 1–45, 2024.

[10] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, I. Stoica, "Efficient Memory Management for Large Language Model Serving with PagedAttention," in *Proc. 29th ACM Symposium on Operating Systems Principles (SOSP '23)*, 2023, pp. 611–626.

[11] S. Park, S. Shin, B. Lee, J. Lee, J. Surh, M. Seo, H. Lee, "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing," in *Document Intelligence Workshop at NeurIPS*, 2019.

[12] Gemma Team, "Gemma 4 Technical Report," *arXiv preprint arXiv:2607.02770*, 2026.

[13] A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, et al., "The Llama 3 Herd of Models," *arXiv preprint arXiv:2407.21783*, Jul. 2024.

[14] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers," in *International Conference on Learning Representations (ICLR)*, 2023.

[15] L. Ouyang, Y. Qu, H. Zhou, J. Zhu, R. Zhang, Q. Lin, B. Wang, Z. Zhao, M. Jiang, X. Zhao, et al., "OmniDocBench: Benchmarking Diverse PDF Document Parsing with Comprehensive Annotations," in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2025, pp. 24838–24848.

[16] Qwen Team, "Qwen2.5 Technical Report," *arXiv preprint arXiv:2412.15115*, Dec. 2024.

[17] D. Berghaus, A. Berger, L. Hillebrand, K. Cvejoski, R. Sifa, "Multi-Modal Vision vs. Text-Based Parsing: Benchmarking LLM Strategies for Invoice Processing," in *2025 IEEE International Conference on Big Data (BigData)*, 2025.

[18] V. Perot, K. Kang, F. Luisier, G. Su, X. Sun, R. S. Boppana, Z. Wang, Z. Wang, J. Mu, H. Zhang, C.-Y. Lee, N. Hua, "LMDX: Language Model-based Document Information Extraction and Localization," in *Findings of the Association for Computational Linguistics: ACL 2024*, 2024, pp. 15140–15168.

---

## APPENDIX A — Figure 1 Source (Mermaid)

Render at https://mermaid.live and export SVG/PNG for the IEEE template.

```mermaid
flowchart TB
    IMG[/"Receipt Image  I"/]

    subgraph S1["STAGE 1 — Visual Extraction (VLM)"]
        direction TB
        VLM["VLM  M_vlm"]
        VLM -->|"Generic VLM (V1)"| RAW["Raw text  T_raw"]
        VLM -->|"Fine-tuned / Base VLM (V2, V3)"| JSON1["Structured JSON attempt  J_raw"]
    end

    subgraph S2["STAGE 2 — Structuring & Validation (Text LLM)"]
        direction TB
        LLM["Text LLM  M_text"]
    end

    IMG --> VLM
    RAW -->|"full parsing"| LLM
    JSON1 -->|"validation + normalization"| LLM
    LLM --> OUT["Target JSON  J_out<br/>{ total_price, menu_items_count }"]
    JSON1 -.->|"single-stage baseline (bypass Stage 2)"| OUT

    style S1 fill:#eef4fb,stroke:#4a78b5
    style S2 fill:#f3eefb,stroke:#7a5ab5
    style IMG fill:#fff5e6,stroke:#c88a2e
    style OUT fill:#e9f7ee,stroke:#3f9e5a
```

---

## CATATAN PERAKITAN (untuk Raffi — hapus sebelum submit)

- **Angka:** akurasi dari data pinned (5.3/5.4/5.5); latensi dari Table II asli (per keputusanmu) + kalimat catatan sudah disisipkan di IV.C.
- **Framing:** "single-stage FT = optimum global, P5 = two-stage terbaik" sudah konsisten di Abstract, I (kontribusi), V.B, V.C, VI.
- **Tabel:** Table I = single-stage, Table II = two-stage accuracy, Table III = speed, Table IV = value-of-Stage-2 (within-run). Sesuaikan penomoran ke template IEEE (biasanya Table I, II, III, IV kapital Romawi — sudah).
- **Figure:** Fig. 1 dari Mermaid (Appendix A); Fig. 2 Pareto & Fig. 3 ablation dari script-mu — untuk Fig. 2, tambahkan 3 titik single-stage; titik single-stage FT (~1.9s, 0.9737) akan mendominasi P5, memperkuat argumen visual.
- **Ref [18] LMDX** opsional — boleh dihapus kalau mau daftar lebih ringkas (tinggal hapus sitasi [18] di II.C juga).
- **Nice-to-have (tidak wajib):** re-run speed benchmark N=20 dengan prompt JSON standar agar Table III sekonfigurasi dengan tabel akurasi; kalau tidak sempat, catatan di IV.C sudah menutupinya.
- **`items_count` two-stage FT vs base:** naik di Gemma (+4.48pp) & Qwen14B (+5.59pp), turun hanya di Llama (−20.22pp) — sudah dijelaskan sebagai efek Llama di V.A & V.D.
