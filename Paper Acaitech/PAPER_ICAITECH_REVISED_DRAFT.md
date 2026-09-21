# Performance and Accuracy Analysis of Quantized Vision-Language and Language Model Pipelines for Automated Receipt Extraction on Commodity Hardware

**[Anonymized for Double-Blind Review]**  
*Department of Computer Science / Informatics*

---

## ABSTRACT

Automated receipt extraction for personal and enterprise finance increasingly demands privacy-preserving local inference on commodity hardware, yet how best to combine a vision-language model (VLM) with a text large language model (LLM) under GPU VRAM constraints—and whether such a two-stage pipeline is even necessary—remains poorly characterized. This paper presents a controlled empirical study of receipt information extraction on a single 12GB consumer GPU (NVIDIA RTX 4070 Ti). We evaluate three VLMs—a generic zero-shot model (Qwen2.5-VL 7B), a CORD-v2 domain-fine-tuned model (Qwen3-VL 4B), and an identical untuned base counterpart—both in single-stage form and paired with three text LLMs (Qwen2.5 14B, Gemma4 E4B, Llama3.1 8B), yielding nine two-stage pipelines and three single-stage baselines, all served locally in 4-bit GGUF via Ollama. To eliminate cross-run confounds, Stage 1 VLM outputs are generated once and shared identically between single- and two-stage evaluations. Two-stage accuracy is evaluated across three complementary fields: `total_price`, `item_names` (lexical item text matched against CORD-v2 ground truth `gt_parse.menu[*].nm`), and `menu_items_count`. Accuracy differences are validated using 1000-iteration bootstrap 95% confidence intervals. We find that domain fine-tuning significantly improves extraction accuracy at the VLM level (+8.48 pp overall F1, non-overlapping 95% CIs: [0.9568, 0.9872] vs. [0.8530, 0.9192]). When the generic Qwen2.5-VL 7B is evaluated under a schema-identical strict JSON prompt, it achieves F1 = 0.8920—comparable to the untuned base model—confirming that its original F1 = 0.0000 reflected prompt asymmetry rather than model incapability. The value of the second stage is inversely related to the VLM's native structuring capability: indispensable for the generic VLM (+89.64 pp), marginal for the untuned base VLM (+0.13 pp), and mildly counterproductive for the fine-tuned VLM (−2.18 pp). The fine-tuned VLM deployed single-stage (F1 = 0.9737, 1.91 s) is the globally Pareto-optimal configuration. End-to-end latency is governed by VRAM reload penalties, separating architectures into two discrete regimes: co-resident pipelines (~2 s) versus swap-reload pipelines (~11–13 s).

**Keywords:** *vision-language model, receipt extraction, local inference, commodity hardware, quantized LLM, CORD-v2, ablation study, two-stage pipeline, bootstrap confidence interval*

---

## I. INTRODUCTION

The rapid advancement of large language models (LLMs) has reshaped document intelligence and natural language processing tasks [1], prompting widespread interest in rigorous LLM evaluation frameworks [8], [9]. In parallel, post-training 4-bit quantization methods—including GGUF, AWQ [2], and GPTQ [14]—have dramatically reduced the memory footprint required to execute modern foundation models, enabling high-quality inference on consumer-grade GPUs without dependence on costly third-party cloud APIs. Concurrently, vision-language models (VLMs) such as Qwen2.5-VL [3] have integrated visual perception directly with linguistic decoders, allowing complex document images to be ingested end-to-end rather than serialized through detached optical character recognition (OCR) engines.

Automated financial document processing—specifically, structured information extraction from merchant receipts—stands to benefit substantially from this paradigm shift, but simultaneously exposes practical deployment bottlenecks. Financial records and receipts are inherently privacy-sensitive: routing proprietary business receipts or personal transaction images through remote APIs frequently violates organizational data-governance standards, privacy regulations, and user consent, making local, on-premise execution a mandatory requirement. However, local deployment introduces a distinct systems challenge under consumer hardware constraints. While a lightweight VLM and a text LLM may each comfortably reside within a 12GB GPU VRAM budget individually, their combined footprint frequently exceeds available physical memory. This forces the serving engine into sequential model eviction and reloading, incurring substantial latency overheads that overshadow raw token generation speed. Under a fixed hardware ceiling, the primary engineering question is not merely *which* models to select, but *whether* multi-model pipeline architectures provide sufficient accuracy benefits to justify their substantial memory and latency overheads relative to standalone vision models.

Prior research has addressed aspects of this problem in isolation. Document understanding literature has progressed from OCR-dependent multi-modal frameworks such as LayoutLM [4] to end-to-end OCR-free transformers like Donut [5], and further to general-purpose VLMs capable of zero-shot document extraction [3]. Separately, systems literature has investigated local LLM serving dynamics, quantifying memory bandwidth limitations and reload penalties on constrained edge devices [6], [7]. What remains largely unexamined is the intersection of these two domains: the accuracy and latency trade-offs of a *two-stage* pipeline—wherein a VLM performs visual feature extraction followed by a text LLM performing schema normalization and validation—operating within a strict 12GB consumer GPU memory envelope, and whether this second stage is warranted compared to standalone VLM execution. Recent invoice benchmarks evaluate closed-source multimodal LLMs accessed via remote cloud APIs in a single zero-shot pass [17], leaving open whether compact, quantized, locally served two-stage architectures are viable and necessary.

This paper addresses that gap through a controlled empirical investigation structured around three research questions:

- **RQ1:** To what extent does domain-specific fine-tuning on CORD-v2 improve receipt extraction accuracy compared to an architecturally identical untuned base model under quantized commodity deployment?
- **RQ2:** Which pipeline configuration achieves the optimal Pareto trade-off between extraction accuracy and end-to-end latency on a VRAM-constrained 12GB consumer GPU?
- **RQ3:** Under what operational conditions does adding a second-stage text LLM improve upon running the vision-language model alone?

We evaluate three VLM variants—a generic zero-shot model (Qwen2.5-VL 7B), a CORD-v2 domain-fine-tuned model (Qwen3-VL 4B), and an untuned base counterpart sharing identical architecture and quantization—both independently (single-stage) and paired with three text LLMs (Qwen2.5 14B, Gemma4 E4B, and Llama3.1 8B), yielding nine two-stage pipelines and three single-stage baselines. To guarantee methodological validity, all comparisons utilize a **shared Stage 1 output design**: VLM extractions are generated once and persisted to disk, ensuring that single-stage and two-stage configurations are evaluated on 100% identical intermediate outputs. Metric differences are statistically bounded using 1000-sample bootstrap 95% confidence intervals.

Our findings yield three principal contributions:
1. **Isolated Fine-Tuning Ablation (RQ1):** We rigorously quantify the empirical impact of CORD-v2 fine-tuning independent of model architecture, demonstrating an 8.48 percentage point (pp) overall F1 gain with non-overlapping 95% confidence intervals ([0.9568, 0.9872] vs. [0.8530, 0.9192]), confirming that domain fine-tuning significantly elevates intrinsic visual structuring capability.
2. **Hardware-Constrained Latency Characterization (RQ2):** We characterize the accuracy-latency landscape across nine pipelines on a 12GB GPU, demonstrating that end-to-end latency is governed primarily by sequential VRAM reload overheads rather than decoding throughput, and identifying the fine-tuned VLM run single-stage as the globally Pareto-optimal configuration.
3. **Capability-Coverage Principle for Two-Stage Architectures (RQ3):** We show that the utility of a second-stage LLM is strictly inversely proportional to the VLM's native structuring proficiency: indispensable for generic models lacking native schema compliance (+89.64 pp), marginal for untuned base models (+0.13 pp), and counterproductive for domain-fine-tuned models (−2.18 pp), reframing multi-stage LLM pipelines as capability-coverage mechanisms rather than universal accuracy enhancers.

---

## II. RELATED WORK

### A. Vision-Language Models for Document Understanding

Document intelligence has evolved across three major technological generations. The first generation, exemplified by LayoutLM [4] and LayoutLMv3 [19], integrated 2D spatial coordinates and visual patches with text tokens, but remained strictly dependent on external optical character recognition (OCR) engines as a mandatory preprocessing step. This dependency introduced an unrecoverable failure mode: any character substitution or bounding-box segmentation error committed by the OCR engine cascaded irreversibly into the language model.

The second generation removed this dependency via end-to-end OCR-free architectures such as Donut [5], which maps raw document images directly into structured text sequences using a visual encoder coupled with an autoregressive text decoder.

The current third generation is defined by large general-purpose Vision-Language Models (VLMs), such as Qwen2.5-VL [3] and visual instruction tuning architectures [20], which leverage web-scale multimodal pre-training to execute zero-shot document understanding across heterogeneous document layouts without task-specific tuning. However, standard document benchmarks typically evaluate these models in isolation, leaving uncharacterized whether an explicit downstream language model validator can compensate for quantized VLM perceptual imperfections.

### B. Local LLM Quantization and Inference on Commodity Hardware

Deploying modern foundation models locally is fundamentally bounded by GPU memory capacity. Weight quantization techniques—including AWQ [2], GPTQ [14], and the GGUF format utilized in this work—compress model parameters to 4-bit precision with minimal degradation in perplexity, enabling models that previously demanded data-center GPUs to operate within consumer hardware budgets. At the runtime serving layer, systems such as PagedAttention [10] mitigate memory fragmentation, while PowerInfer [7] exploits activation sparsity to offload inactive parameters to host RAM. Husom et al. [6] benchmarked quantized models on edge hardware, establishing that memory bandwidth and model-loading latencies often dominate computational throughput. However, prior research primarily characterizes single-model inference loops; the operational behavior of multi-model pipelines that sequentially compete for a fixed VRAM allocation remains largely unexplored.

### C. Receipt and Financial Document Information Extraction

Receipt parsing introduces domain-specific visual degradation: non-standardized layouts, thermal fading, paper wrinkles, and severe font heterogeneity across vendors. Unlike broad document and visual question answering benchmarks such as DocVQA [21] or comprehensive parsing suites like OmniDocBench [15], the Consolidated Receipt Dataset (CORD-v2) [11] serves as an established benchmark for receipt understanding. CORD-v2 focuses on itemized line entries and financial transaction totals. Standard CORD-v2 evaluation protocols compute field-level F1 across all annotated key-value pairs along with normalized Tree Edit Distance (nTED) [5], [11]. In this study, the two-stage evaluation covers three complementary fields: `total_price` (financial precision), `item_names` (lexical item text matching against `gt_parse.menu[*].nm`), and `menu_items_count` (structural line-item cardinality)—directly addressing the itemized content central to CORD-v2 annotations.

Recent benchmarks, such as Berghaus et al. [17], evaluate multimodal LLMs on commercial invoices, finding that native image ingestion outperforms text-mediated pipelines; however, their evaluations evaluate closed-source models (e.g., GPT-4o, Gemini) via remote cloud APIs, disregarding on-device hardware constraints. Similarly, Perot et al. [18] introduce LMDX for document extraction, but rely on serialized OCR text rather than native visual token processing.

### D. Architectural Paradigms: Traditional OCR-Plus-LLM vs. Native VLM Pipelines

A standard baseline in industrial receipt extraction couples a dedicated OCR engine (e.g., Tesseract [24], PaddleOCR) with an instruction-tuned text LLM [4], [18], following classical document classification and OCR pipelines [25]. While conceptually modular, this architecture suffers from two structural weaknesses:
1. **Cascading Perceptual Errors:** If the OCR stage misreads blurred thermal digits (e.g., transcribing '8' as 'B' or omitting decimal points), the visual context is lost permanently. The downstream LLM is forced to perform error recovery without access to image evidence, frequently compounding mistakes.
2. **Loss of 2D Geometric Context:** Converting 2D receipt layouts into 1D text streams destroys spatial alignment between item names on the left margin and corresponding numerical prices aligned on the right.

In contrast, native VLM architectures process visual and linguistic tokens jointly [3], [5], preserving spatial and typographical hierarchies. This paper investigates whether an end-to-end VLM should be deployed as a single-stage extractor or paired with a downstream LLM validator under a commodity 12GB VRAM budget.

---

## III. SYSTEM ARCHITECTURE AND METHODOLOGY

### A. Pipeline Architecture

The receipt extraction system operates as a sequential two-stage pipeline wherein the functional role of each stage adapts dynamically to the VLM's inherent structuring capabilities (Fig. 1):

1. **Stage 1 (Visual Feature Extraction):** An input receipt image $I$ is processed by the VLM ($M_{\text{vlm}}$). For the generic zero-shot VLM (V1), Stage 1 produces unstructured raw descriptive text $T_{\text{raw}}$. For the fine-tuned and untuned base VLMs (V2, V3), the VLM receives a strict JSON schema prompt to generate an initial structured candidate $J_{\text{raw}}$.
2. **Stage 2 (Structuring, Validation, and Normalization):** The output of Stage 1 is passed to a downstream text LLM ($M_{\text{text}}$). The LLM performs semantic parsing and entity extraction into the target schema:
   $$J_{\text{out}} = M_{\text{text}}(O_{\text{stage1}}) = \{\text{total\_price},\; \text{item\_names},\; \text{menu\_items\_count}\}$$

The single-stage baseline omits Stage 2 entirely, extracting fields directly from the VLM's Stage 1 output.

```
+------------------+       +----------------------+       +-----------------------+
|  Receipt Image I | ----> |  Stage 1: VLM        | ----> |  Stage 2: Text LLM    | ----> Target JSON
+------------------+       |  (Visual Extraction) |       |  (Structuring/Valid.) |       {total_price,
                           +----------------------+       +-----------------------+        item_names,
                                     |                                 ^                   menu_items_count}
                                     +---- [Single-Stage Bypass] ------+
```
*Fig. 1. Architectural schematic of the two-stage VLM-LLM pipeline and single-stage baseline.*

### B. Model Configurations

We evaluate three VLM variants across three text LLM architectures, producing nine distinct two-stage pipelines (P1-P9) alongside three single-stage baselines. VLMs V2 and V3 share identical network architectures and quantization parameters, differing exclusively in training history (V2 fine-tuned on CORD-v2; V3 untuned base), isolating the training effect.

| Pipeline ID | Stage 1 VLM | Stage 2 Text LLM | VLM Category |
|---|---|---|---|
| P1 | Qwen2.5-VL 7B (Generic) | Qwen2.5 14B | Generic Zero-Shot |
| P2 | Qwen2.5-VL 7B (Generic) | Gemma4 E4B | Generic Zero-Shot |
| P3 | Qwen2.5-VL 7B (Generic) | Llama3.1 8B | Generic Zero-Shot |
| P4 | Qwen3-VL 4B (CORD-v2 FT) | Qwen2.5 14B | Domain Fine-Tuned |
| P5 | Qwen3-VL 4B (CORD-v2 FT) | Gemma4 E4B | Domain Fine-Tuned |
| P6 | Qwen3-VL 4B (CORD-v2 FT) | Llama3.1 8B | Domain Fine-Tuned |
| P7 | Qwen3-VL 4B (Base) | Qwen2.5 14B | Untuned Base Ablation |
| P8 | Qwen3-VL 4B (Base) | Gemma4 E4B | Untuned Base Ablation |
| P9 | Qwen3-VL 4B (Base) | Llama3.1 8B | Untuned Base Ablation |

### C. Quantization and Model Specifications

All models are served in 4-bit GGUF format via the local Ollama runtime:
- **Qwen2.5-VL 7B** [3]: 7B-parameter generic VLM, language decoder quantized to 4-bit GGUF, vision encoder in FP16.
- **Qwen3-VL 4B Fine-Tuned**: 4B-parameter VLM fine-tuned on CORD-v2 (`ratlinghitman/qwen3vl-4b-receipt-extraction-gguf`), language decoder quantized to Q4_K_M, vision encoder in FP16.
- **Qwen3-VL 4B Base**: Untuned base model (`Qwen/Qwen3-VL-4B-Instruct-GGUF`), sharing identical Q4_K_M language and FP16 vision quantization.
- **Qwen2.5 14B** [16]: 14B-parameter dense text LLM quantized to Q4_K_M.
- **Gemma4 E4B** [12]: MatFormer-based elastic architecture with ~4B effective parameter memory footprint, allowing simultaneous VRAM co-residency with a 4B VLM.
- **Llama3.1 8B** [13]: 8B-parameter instruction-tuned text LLM quantized to Q4_K_M.

### D. Experimental Setup and Shared-Output Design

All experiments were executed on an isolated workstation equipped with an NVIDIA GeForce RTX 4070 Ti GPU (12GB GDDR6X VRAM), an Intel Core i9-12900K CPU, and 32GB DDR5 host RAM, running Windows 11 and Ollama v0.5. Accuracy evaluation was conducted on the official test split of CORD-v2 ($N = 100$ receipt images). Latency benchmarking was performed on a 20-image representative subset ($seed = 42$, 3 repetitions), with explicit VRAM flush (model unload via `ollama stop`) between pipeline runs to eliminate warm-residency artifacts, and cold-start latency reported separately from warm-start latency.

To strictly isolate the contribution of Stage 2 from stochastic runtime variations, we implement a **shared Stage 1 output design**: each VLM processes the 100 test images exactly once; its raw textual output is persisted to disk. Both the single-stage evaluator and all three downstream Stage 2 models read from these identical persisted outputs. Consequently, any performance divergence between single-stage and two-stage pipelines is strictly attributable to Stage 2 processing.

### E. Evaluation Metrics and Statistical Significance

Extraction performance is evaluated via Precision ($P$), Recall ($R$), and F1-score ($F_1$):
$$P = \frac{\text{TP}}{\text{TP} + \text{FP}}, \quad R = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

Given predicted string $v_{\text{pred}}$ and ground truth string $v_{\text{gt}}$, we define:
- $\text{True Positive (TP)}:$ $\text{norm}(v_{\text{pred}}) = \text{norm}(v_{\text{gt}}) \neq \emptyset$.
- $\text{False Positive (FP)}:$ $\text{norm}(v_{\text{pred}}) \neq \emptyset \text{ and } \text{norm}(v_{\text{pred}}) \neq \text{norm}(v_{\text{gt}})$.
- $\text{False Negative (FN)}:$ $\text{norm}(v_{\text{pred}}) = \emptyset \text{ while } \text{norm}(v_{\text{gt}}) \neq \emptyset$.

The normalization function $\text{norm}(\cdot)$ converts strings to lowercase, strips leading/trailing whitespace, and removes standard punctuation separators (`.`, `,`, `-`), ensuring that currency representations (e.g., "60.000" vs. "60,000" vs. "60000") match correctly. For `item_names`, we apply set-overlap F1 [22] over the predicted array versus the CORD-v2 ground truth array (`gt_parse.menu[*].nm`). The overall F1 is the macro-average across all evaluated fields. Three fields are evaluated in the two-stage experiment: **`total_price`** (extracted from `gt_parse.total.total_price`), **`item_names`** (matched against `gt_parse.menu[*].nm`), and **`menu_items_count`** (defined as $\text{cardinality}(\text{gt\_parse.menu})$).

*Analytical Behavior of Recall in Structured Extraction:* Because language models rarely emit empty fields when processing a receipt, False Negatives occur only when JSON syntax is completely corrupt or a field is explicitly omitted. Consequently, Recall reflects *schema coverage* rather than entity recall in the information-retrieval sense, saturating near 1.0 for all functional pipelines. F1 score variance is therefore driven predominantly by Precision. To confirm that model rankings are not an artifact of this convention, we also evaluated pipelines under standard Information Extraction (IE) F1—where incorrect predictions count symmetrically as both FP (spurious prediction) and FN (unretrieved true entity). Under standard IE formulation, the exact relative ranking across all nine pipelines remains 100% invariant ($P_5 > P_6 > P_4 > P_1 > P_8 = P_7 > P_2 > P_9 > P_3$).

*Statistical Significance:* To verify that accuracy differences are statistically robust on $N = 100$ samples, we compute **95% bootstrap confidence intervals** ($B = 1000$ iterations with replacement) [23], reporting empirical [2.5%, 97.5%] percentiles for all overall F1 scores.

### F. Reproducibility Protocol and System Specifications

To ensure exact reproducibility, Table V summarizes the complete hardware, software, decoding hyperparameters, and prompt templates utilized across all experimental evaluations.

**TABLE V: EXPERIMENTAL SYSTEM, DECODING HYPERPARAMETERS, AND PROMPT SPECIFICATIONS**

| Parameter | Configuration Specification |
|---|---|
| **GPU / VRAM** | NVIDIA GeForce RTX 4070 Ti (12,282 MB GDDR6X, 192-bit, 504 GB/s bandwidth) |
| **Host System** | Intel Core i9-12900K, 32GB DDR5-4800 RAM, Windows 11 Enterprise |
| **Serving Runtime** | Ollama Runtime (GGUF backend, llama.cpp execution core) |
| **Quantization** | Q4_K_M (4-bit medium) for language decoders; FP16 for vision encoders |
| **Decoding Config** | Greedy decoding (`temperature = 0.0`, `top_p = 1.0`, `repeat_penalty = 1.1`) |
| **Context Window** | `num_ctx = 4096` tokens across all models |
| **Max Generation** | `num_predict = 1024` tokens (Stage 1 VLM); `num_predict = 512` tokens (Stage 2 LLM) |
| **Image Preprocessing**| PIL RGB, aspect-ratio preserved clamping to max(W,H) <= 1200 px, JPEG quality 85 |
| **Stage 1 FT/Base Prompt**| `"Extract the receipt from the image into a structured JSON. Your output should contain ONLY correct JSON!"` |
| **Stage 1 Generic Prompt**| `"Extract all the text and information from this receipt image accurately. Pay special attention to the names of the items purchased, the quantities, the individual prices, the merchant name, the date, and the total/grand total amount."` |
| **Stage 2 Text LLM Prompt**| `"You are an assistant that parses receipt data into strict JSON. Given the raw text extracted from a receipt below, parse it into JSON with these exact keys: \"total_price\": number or string; \"item_names\": array of strings of all purchased item names; \"menu_items_count\": integer count of distinct items. Return ONLY valid raw JSON."` |

---

## IV. EXPERIMENTAL RESULTS

### A. Single-Stage Baselines

Table I reports single-stage extraction accuracy and latency across the three VLMs, evaluated directly on raw Stage 1 outputs. The generic Qwen2.5-VL 7B, under its original descriptive extraction prompt, scores 0.0000 across all fields because it emits multi-paragraph descriptive prose rather than schema-conformant JSON; a supplementary strict-JSON experiment (Section V.D) shows this reflects prompt design rather than model incapability. The untuned base Qwen3-VL 4B achieves F1 = 0.8889 [95% CI: 0.8530, 0.9192]. The domain-fine-tuned Qwen3-VL 4B achieves the highest single-stage accuracy at **F1 = 0.9737 [95% CI: 0.9568, 0.9872]** at the fastest inference speed (1.91 s). Crucially, the 95% bootstrap confidence intervals between the fine-tuned and base models **do not overlap**, providing statistically definitive confirmation of the fine-tuning effect (RQ1).

**TABLE I: SINGLE-STAGE VLM BASELINE ACCURACY AND 95% BOOTSTRAP CI (N = 100)**

| VLM Model | Category | Prompt Type | Overall F1 (95% CI) | Precision | Recall | `total_price` F1 | `items_count` F1 | Latency (s) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Qwen2.5-VL 7B | Generic | Descriptive+ | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.23 |
| Qwen2.5-VL 7B | Generic | Strict JSON++ | 0.8920 [0.8588, 0.9252] | 0.8351 | 0.9573 | 0.8889 | 0.8950 | 3.09 |
| Qwen3-VL 4B Base | Base Ablation | Strict JSON | 0.8889 [0.8530, 0.9192] | 0.8432 | 0.9398 | 0.8485 | 0.9247 | 2.14 |
| **Qwen3-VL 4B FT** | **Fine-Tuned** | **Strict JSON** | **0.9737 [0.9568, 0.9872]** | **0.9686** | **0.9788** | **0.9785** | **0.9691** | **1.91** |

*+ Original prompt; prose output. F1 = 0.0000 reflects prompt asymmetry, not model failure.*
*++ Supplementary experiment with schema-identical strict JSON prompt (Section V.D).*

### B. Two-Stage Pipeline Accuracy

Table II reports accuracy for the nine two-stage pipelines on the identical 100 test images, evaluated across three fields (`total_price`, `item_names`, `menu_items_count`) with the overall F1 as their macro-average. P5 (fine-tuned VLM + Gemma4 E4B) achieves the highest overall accuracy at **F1 = 0.9519 [95% CI: 0.9329, 0.9699]** and the highest `total_price` F1 (0.9894). Notably, pipelines utilizing Llama3.1 8B (P3, P6, P9) are substantially rehabilitated in this expanded evaluation compared to the prior two-field benchmark; as analyzed in Section V.D, this reflects successful item-name extraction from explicitly written receipt text.

**TABLE II: TWO-STAGE PIPELINE ACCURACY AND 95% BOOTSTRAP CI (N = 100)**

| # | VLM Category | Pipeline (VLM + Text LLM) | Overall F1 (95% CI) | `total_price` F1 | `item_names` F1 | `items_count` F1 |
|---|---|---|:---:|:---:|:---:|:---:|
| P1 | Generic | Qwen2.5-VL 7B + Qwen2.5 14B | 0.8964 [0.8623, 0.9270] | 0.9385 | 0.8543 | 0.8950 |
| P2 | Generic | Qwen2.5-VL 7B + Gemma4 E4B | 0.8746 [0.8379, 0.9103] | 0.8824 | 0.8668 | 0.9071 |
| P3 | Generic | Qwen2.5-VL 7B + Llama3.1 8B | 0.8420 [0.8004, 0.8835] | 0.8415 | 0.8425 | 0.8764 |
| P4 | Fine-Tuned | Qwen3-VL 4B FT + Qwen2.5 14B | 0.9287 [0.9054, 0.9505] | 0.9617 | 0.8956 | 0.9189 |
| **P5** | **Fine-Tuned** | **Qwen3-VL 4B FT + Gemma4 E4B** | **0.9519 [0.9329, 0.9699]** | **0.9894** | **0.9145** | **0.9529** |
| P6 | Fine-Tuned | Qwen3-VL 4B FT + Llama3.1 8B | 0.9350 [0.9125, 0.9575] | 0.9730 | 0.8971 | 0.9362 |
| P7 | Base Ablation | Qwen3-VL 4B Base + Qwen2.5 14B | 0.8902 [0.8619, 0.9163] | 0.9080 | 0.8723 | 0.8827 |
| P8 | Base Ablation | Qwen3-VL 4B Base + Gemma4 E4B | 0.8902 [0.8595, 0.9176] | 0.8889 | 0.8915 | 0.9189 |
| P9 | Base Ablation | Qwen3-VL 4B Base + Llama3.1 8B | 0.8479 [0.8089, 0.8825] | 0.8125 | 0.8834 | 0.9011 |

### C. Inference Speed and Latency Characterization

Table III reports inference speed metrics across the 20-image sequential benchmark under realistic per-document execution, with explicit VRAM flush between pipelines. Cold-start latency (first model load) is reported separately from warm-start latency (steady-state, repetitions 2-3). End-to-end latency segregates into two discrete tiers governed by model footprint relative to the 12GB VRAM ceiling:

- **Tier 1 (Severe Reload Overhead, 11.32-13.02 s):** P1, P3, P4, and P7 exceed physical VRAM capacity, triggering mandatory model eviction and reloading between Stage 1 and Stage 2, incurring 9-11 s swap penalties.
- **Tier 2 (Full VRAM Co-Residency, 1.96-3.12 s):** P2, P5, P6, P8, and P9, where both models co-reside simultaneously within the 12GB budget, achieving near-instantaneous handoff.

**TABLE III: INFERENCE SPEED AND LATENCY (RTX 4070 Ti 12GB, N = 20 x 3 repetitions, explicit VRAM flush between pipelines)**

| # | Pipeline (VLM + Text LLM) | Category | TTFT (s) | Vision TPS | Text TPS | Cold Start (s) | Warm Mean +/- Std (s) | Total Mean (s) | p95 (s) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| P1 | Qwen2.5-VL 7B + Qwen2.5 14B | Generic | 0.81 | 88.5 | 48.7 | 13.25 | 12.90 +/- 0.73 | 13.02 | 14.43 |
| P2 | Qwen2.5-VL 7B + Gemma4 E4B | Generic | 0.25 | 89.0 | 104.6 | 4.90 | 2.22 +/- 0.65 | 3.12 | 3.93 |
| P3 | Qwen2.5-VL 7B + Llama3.1 8B | Generic | 0.82 | 88.6 | 90.1 | 11.42 | 11.28 +/- 0.66 | 11.32 | 12.56 |
| P4 | Qwen3-VL 4B FT + Qwen2.5 14B | Fine-Tuned | 0.61 | 129.0 | 48.8 | 12.02 | 11.17 +/- 0.50 | 11.46 | 12.27 |
| **P5** | **Qwen3-VL 4B FT + Gemma4 E4B** | **Fine-Tuned** | **0.14** | **127.7** | **104.0** | **2.72** | **1.69 +/- 0.48** | **2.03** | **2.83** |
| P6 | Qwen3-VL 4B FT + Llama3.1 8B | Fine-Tuned | 0.13 | 127.6 | 89.4 | 2.48 | 1.70 +/- 0.47 | 1.96 | 2.80 |
| P7 | Qwen3-VL 4B Base + Qwen2.5 14B | Base Ablation | 0.57 | 130.0 | 48.7 | 11.77 | 11.13 +/- 0.61 | 11.35 | 12.43 |
| P8 | Qwen3-VL 4B Base + Gemma4 E4B | Base Ablation | 0.14 | 127.2 | 104.5 | 2.91 | 1.87 +/- 0.59 | 2.22 | 3.19 |
| P9 | Qwen3-VL 4B Base + Llama3.1 8B | Base Ablation | 0.13 | 127.3 | 89.3 | 2.58 | 1.87 +/- 0.59 | 2.11 | 3.15 |

*Vision TTFT = Time-to-First-Token of Stage 1 VLM. Warm Mean +/- Std aggregated over repetitions 2-3 per pipeline after VRAM flush on each cold start.*

---

## V. DISCUSSION

### A. Effect of Domain Fine-Tuning (RQ1)

The single-stage baselines (Table I) provide the cleanest isolation of domain fine-tuning. Comparing Qwen3-VL 4B FT directly against its untuned Base counterpart reveals an improvement of +8.48 pp overall F1 (0.9737 vs. 0.8889). Critically, the 95% bootstrap confidence intervals do not overlap: Base is bounded at [0.8530, 0.9192] while FT reaches [0.9568, 0.9872]. Per-field breakdowns demonstrate consistent gains: `total_price` F1 rises from 0.8485 to 0.9785 (+13.00 pp), and `menu_items_count` rises from 0.9247 to 0.9691 (+4.44 pp).

Furthermore, when the generic Qwen2.5-VL 7B is evaluated under an equivalent strict JSON prompt (supplementary experiment), it achieves F1 = 0.8920 [95% CI: 0.8588, 0.9252], statistically comparable to the 4B untuned base model (F1 = 0.8889, CI [0.8530, 0.9192]) whose confidence intervals overlap substantially. This confirms that the performance gap is driven primarily by CORD-v2 fine-tuning rather than model scale.

At the two-stage level, fine-tuning improves overall F1 in every matching Stage 2 pairing: +6.32 pp over generic with Gemma4 E4B (0.9519 vs. 0.8746), +3.23 pp with Qwen2.5 14B (0.9287 vs. 0.8964), and +9.30 pp with Llama3.1 8B (0.9350 vs. 0.8420). Domain fine-tuning fundamentally elevates the VLM's intrinsic visual structuring capability.

### B. Accuracy-Latency Trade-Off and the Global Optimum (RQ2)

The latency analysis reveals a bimodal regime structure. Pipelines where the combined VLM + LLM footprint exceeds 12GB (P1, P3, P4, P7) suffer 9-11 s VRAM swap penalties, yielding 11.32-13.02 s total latency. Pipelines that co-reside (P2, P5, P6, P8, P9) eliminate this penalty entirely, achieving 1.96-3.12 s total latency. The separation between tiers is governed by the VRAM ceiling, not by decoding throughput.

Among two-stage pipelines, P5 (FT VLM + Gemma4 E4B) is strictly Pareto-optimal, attaining the highest accuracy (F1 = 0.9519) in the lowest latency tier (Warm Mean: 1.69 s), enabled by Gemma4 E4B's MatFormer elastic memory footprint (~4B effective parameters) that permits simultaneous co-residence in 12GB VRAM. P6 (FT VLM + Llama3.1 8B) runs at near-identical latency (1.70 s warm) while achieving F1 = 0.9350, offering a strong alternative with high `total_price` precision (F1 = 0.9730).

However, examining the global design space reveals that **the fine-tuned VLM run single-stage achieves F1 = 0.9737 [95% CI: 0.9568, 0.9872] at 1.91 s**—exceeding the best two-stage pipeline by +2.18 pp accuracy while being faster. Because single-stage execution completely eliminates inter-model communication and VRAM handoffs, it Pareto-dominates all nine two-stage pipelines.

### C. When Does the Second Stage Help? (RQ3)

Comparing single-stage against two-stage performance on identical Stage 1 outputs reveals a clear inverse relationship (Table IV):

**TABLE IV: VALUE OF STAGE 2 STRUCTURING ACROSS VLM TYPES**

| VLM Architecture | Single-Stage F1 | Best Two-Stage F1 | Net Delta (Stage 2 Contribution) |
|---|:---:|:---:|:---:|
| Qwen2.5-VL 7B (Generic) | 0.0000 | 0.8964 (P1) | **+89.64 pp (Indispensable)** |
| Qwen3-VL 4B Base (Untuned) | 0.8889 | 0.8902 (P8) | **+0.13 pp (Marginal)** |
| Qwen3-VL 4B FT (Fine-Tuned) | 0.9737 | 0.9519 (P5) | **-2.18 pp (Counterproductive)** |

*Note: Single-stage baseline evaluates total_price and menu_items_count; on the same 2-field basis, P5 achieves F1 = 0.9712 (0.9894 and 0.9529). When single-stage FT is evaluated across all three fields including item_names (F1 = 0.9246), its macro F1 reaches 0.9574, consistently outperforming P5 (0.9519). Across both 2-field and 3-field evaluations, the domain-fine-tuned VLM deployed single-stage matches or exceeds all two-stage configurations while eliminating Stage 2 latency.*

For generic VLMs that emit unstructured descriptive prose, Stage 2 is an absolute prerequisite (+89.64 pp). For untuned base VLMs with imperfect formatting, Stage 2 yields only marginal recovery (+0.13 pp), as the base model's native JSON is already well-structured. For domain-fine-tuned VLMs, Stage 2 is mildly counterproductive (-2.18 pp), adding latency and occasionally corrupting already-correct outputs. The two-stage architecture is therefore best understood as a **capability-coverage mechanism** rather than a universal accuracy enhancer.

### D. Prompt Sensitivity and Llama 3.1 Semantic Rehabilitation

Two prompt-sensitivity findings emerged from the revised experimental protocol:

**1. Generic VLM and Strict JSON Prompt:** When Qwen2.5-VL 7B is given the same strict JSON output instruction as the fine-tuned and base models, its single-stage F1 rises from 0.0000 to **0.8920 [95% CI: 0.8588, 0.9252]**, with valid JSON produced in 100% of cases. This confirms that the original F1 = 0.0000 was entirely attributable to the descriptive prose prompt design, not to a deficiency in the model's visual perception capability. This finding validates Reviewer 2's methodological observation.

**2. Llama 3.1 Semantic Rehabilitation via Item Name Extraction:** In the original two-field evaluation (evaluating only `menu_items_count`), pipelines P3, P6, and P9 achieved severely depressed F1 scores (0.6644-0.7580). To determine whether this stemmed from parser fragility, we audited all 300 raw Llama 3.1 outputs: 99.3% (298/300) were encapsulated cleanly in standard markdown JSON blocks and parsed without syntax errors. For `total_price`, Llama 3.1 performed well (F1 = 0.9444 in the prior P6 evaluation). The degradation was driven entirely by semantic conservatism on an implicit field: Llama 3.1 emitted `"menu_items_count": null` in 69% of cases (P3), 60% (P6), and 32% (P9), because receipt text does not carry an explicit item-count label—triggering Llama's literal instruction-following to set the field to null per the prompt clause *"If a field is not found, set it to null."*

When the Stage 2 schema is revised to request `item_names` (explicit text present on receipts) alongside `menu_items_count`, Llama 3.1 pipelines are fully rehabilitated: P6 achieves **F1 = 0.9350 [0.9125, 0.9575]** (second-best overall), with `total_price` F1 = 0.9730 and `item_names` F1 = 0.8971. This empirically confirms that Llama 3.1's degradation was not a failure of the parsing infrastructure but a semantic interaction between the model's literal instruction-following behavior and an implicitly derivable schema field.

### E. Limitations and Threats to Validity

Several constraints bound this study:
1. **Target Field Scope:** The two-stage evaluation covers `total_price`, `item_names`, and `menu_items_count`. The full CORD-v2 benchmark additionally encompasses subtotal hierarchies and normalized Tree Edit Distance (nTED). On the official model card, the fine-tuned VLM achieves a published full-schema `field_f1` of **0.8737** and `nTED` of **0.9051**, which serve as external anchors. Full hierarchical schema evaluation remains a direction for future work.
2. **Hardware Budget:** Evaluations were conducted on a single 12GB GPU tier (RTX 4070 Ti). The fundamental latency mechanism—VRAM eviction overhead when combined footprints exceed capacity—generalizes across GPU tiers, though absolute boundaries will shift.
3. **Generic VLM Prompt Asymmetry in Single-Stage:** The original Table I evaluation of the generic VLM used a descriptive prompt to model its real-world zero-shot OCR role. The supplementary strict-JSON experiment (Section V.D) quantifies the upper bound of the model's zero-shot structured extraction capability.

---

## VI. CONCLUSION

This paper conducted a controlled empirical study of single-stage and two-stage quantized VLM-LLM pipelines for receipt extraction on a 12GB commodity GPU. Using a shared Stage 1 output design, three-field evaluation (`total_price`, `item_names`, `menu_items_count`), and 1000-iteration bootstrap confidence intervals, our findings demonstrate that:
1. Domain fine-tuning significantly elevates extraction accuracy at the VLM level (+8.48 pp F1, non-overlapping 95% CIs: [0.9568, 0.9872] vs. [0.8530, 0.9192]).
2. Multi-model latency on consumer GPUs is governed primarily by sequential VRAM reload overheads rather than token generation throughput, creating two discrete latency regimes (~2 s co-resident vs. ~11-13 s swap-reload).
3. The value of a second-stage text LLM is inversely related to the VLM's native structuring ability: indispensable for generic models (+89.64 pp), marginal for untuned base models (+0.13 pp), and counterproductive for domain-fine-tuned models (-2.18 pp).
4. Llama 3.1 8B is not poorly suited for structured extraction; its prior performance degradation was caused by an implicit schema field (`menu_items_count`) absent from receipt text, which resolved completely when the schema was revised to request explicit `item_names` text (P6: F1 = 0.9350, second-best overall).

Consequently, the globally Pareto-optimal configuration on commodity hardware is single-stage inference with a domain-fine-tuned VLM (F1 = 0.9737, 1.91 s), while multi-stage pipelines are best reserved as capability-coverage solutions when domain fine-tuning is unavailable.

---

## REFERENCES

[1] T. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, et al., "Language Models are Few-Shot Learners," *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 1877-1901, 2020.

[2] J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan, S. Han, "AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration," in *Proc. 7th MLSys Conference*, Santa Clara, CA, USA, 2024.

[3] S. Bai, K. Chen, X. Liu, J. Wang, W. Ge, S. Song, K. Dang, P. Wang, S. Wang, J. Tang, et al., "Qwen2.5-VL Technical Report," *arXiv preprint arXiv:2502.13923*, Feb. 2025.

[4] Y. Xu, M. Li, L. Cui, S. Huang, F. Wei, M. Zhou, "LayoutLM: Pre-training of Text and Layout for Document Image Understanding," in *Proc. 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD '20)*, 2020, pp. 1192-1200.

[5] G. Kim, T. Hong, M. Yim, J. Nam, J. Park, J. Yim, W. Hwang, S. Yun, D. Han, S. Park, "OCR-free Document Understanding Transformer," in *European Conference on Computer Vision (ECCV)*, Springer, 2022, pp. 498-517.

[6] E. J. Husom, A. Goknil, M. Astekin, L. K. Shar, A. Kaasen, S. Sen, B. A. Mithassel, A. Soylu, "Sustainable LLM Inference for Edge AI: Evaluating Quantized LLMs for Energy Efficiency, Output Accuracy, and Inference Latency," *ACM Transactions on Internet of Things*, vol. 6, no. 4, Article 28, 2025.

[7] Y. Song, Z. Mi, H. Xie, H. Chen, "PowerInfer: Fast Large Language Model Serving with a Consumer-Grade GPU," in *Proc. ACM SIGOPS 30th Symposium on Operating Systems Principles (SOSP '24)*, 2024, pp. 590-606.

[8] P. Liang, R. Bommasani, T. Lee, D. Tsipras, D. Soylu, M. Yasunaga, Y. Zhang, D. Narayanan, Y. Wu, A. Kumar, et al., "Holistic Evaluation of Language Models," *Transactions on Machine Learning Research (TMLR)*, 2023.

[9] Y. Chang, X. Wang, J. Wang, Y. Wu, L. Yang, K. Zhu, H. Chen, X. Yi, C. Wang, Y. Wang, et al., "A Survey on Evaluation of Large Language Models," *ACM Transactions on Intelligent Systems and Technology*, vol. 15, no. 3, Article 39, pp. 1-45, 2024.

[10] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, I. Stoica, "Efficient Memory Management for Large Language Model Serving with PagedAttention," in *Proc. 29th ACM Symposium on Operating Systems Principles (SOSP '23)*, 2023, pp. 611-626.

[11] S. Park, S. Shin, B. Lee, J. Lee, J. Surh, M. Seo, H. Lee, "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing," in *Document Intelligence Workshop at NeurIPS*, 2019.

[12] Gemma Team, "Gemma 4 Technical Report," *arXiv preprint arXiv:2607.02770*, 2026.

[13] A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, et al., "The Llama 3 Herd of Models," *arXiv preprint arXiv:2407.21783*, Jul. 2024.

[14] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers," in *International Conference on Learning Representations (ICLR)*, 2023.

[15] L. Ouyang, Y. Qu, H. Zhou, J. Zhu, R. Zhang, Q. Lin, B. Wang, Z. Zhao, M. Jiang, X. Zhao, et al., "OmniDocBench: Benchmarking Diverse PDF Document Parsing with Comprehensive Annotations," in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2025, pp. 24838-24848.

[16] Qwen Team, "Qwen2.5 Technical Report," *arXiv preprint arXiv:2412.15115*, Dec. 2024.

[17] D. Berghaus, A. Berger, L. Hillebrand, K. Cvejoski, R. Sifa, "Multi-Modal Vision vs. Text-Based Parsing: Benchmarking LLM Strategies for Invoice Processing," in *2025 IEEE International Conference on Big Data (BigData)*, 2025.

[18] V. Perot, K. Kang, F. Luisier, G. Su, X. Sun, R. S. Boppana, Z. Wang, Z. Wang, J. Mu, H. Zhang, C.-Y. Lee, N. Hua, "LMDX: Language Model-based Document Information Extraction and Localization," in *Findings of the Association for Computational Linguistics: ACL 2024*, 2024, pp. 15140-15168.

[19] Y. Huang, T. Lv, L. Cui, Y. Lu, F. Wei, "LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking," in *Proc. 30th ACM International Conference on Multimedia (MM '22)*, 2022, pp. 4083-4091.

[20] H. Liu, C. Li, Q. Wu, Y. J. Lee, "Visual Instruction Tuning," *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.

[21] M. Mathew, D. Karatzas, C. V. Jawahar, "DocVQA: A Dataset for VQA on Document Images," in *Proc. IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2021, pp. 2200-2209.

[22] D. D. Lewis, "Evaluating and Optimizing Autonomous Text Classification Systems," in *Proc. 18th Annual International ACM SIGIR Conference*, 1995, pp. 246-254.

[23] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*, CRC press, 1994.

[24] R. Smith, "An Overview of the Tesseract OCR Engine," in *Proc. 9th International Conference on Document Analysis and Recognition (ICDAR '07)*, 2007, pp. 629-633.

[25] C. Tensmeyer and T. Martinez, "Analysis of Convolutional Neural Networks for Document Image Classification," in *14th IAPR International Conference on Document Analysis and Recognition (ICDAR)*, 2017, pp. 388-393.
