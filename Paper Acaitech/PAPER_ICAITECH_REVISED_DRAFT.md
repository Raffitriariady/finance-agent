# Performance and Accuracy Analysis of Quantized Vision-Language and Language Model Pipelines for Automated Receipt Extraction on Commodity Hardware

**[Anonymized for Double-Blind Review]**  
*Department of Computer Science / Informatics*

---

## ABSTRACT

Automated receipt extraction for personal and enterprise finance increasingly demands privacy-preserving local inference on commodity hardware, yet how best to combine a vision-language model (VLM) with a text large language model (LLM) under GPU VRAM constraints—and whether such a two-stage pipeline is even necessary—remains poorly characterized. This paper presents a controlled empirical study of receipt information extraction on a single 12GB consumer GPU (NVIDIA RTX 4070 Ti). We evaluate three VLMs—a generic zero-shot model (Qwen2.5-VL 7B), a CORD-v2 domain-fine-tuned model (Qwen3-VL 4B), and an identical untuned base counterpart—both in single-stage form and paired with three text LLMs (Qwen2.5 14B, Gemma4 E4B, Llama3.1 8B), yielding nine two-stage pipelines and three single-stage baselines, all served locally in 4-bit GGUF via Ollama. To eliminate cross-run confounds, Stage 1 VLM outputs are generated once and shared identically between single- and two-stage evaluations. Accuracy differences are validated using 1000-iteration bootstrap 95% confidence intervals. We find that domain fine-tuning significantly improves extraction accuracy at the VLM level (+8.48 pp overall F1, with non-overlapping 95% CIs: [0.9568, 0.9872] vs. [0.8530, 0.9192]). More importantly, the value of the second stage is inversely related to the VLM's native structuring capability: it is indispensable for the generic VLM, which alone produces unstructured prose (F1 0.0000 → 0.9076), beneficial for the untuned base VLM (+1.87 pp), and negligible for the fine-tuned VLM, whose single-stage output already reaches F1 = 0.9737 at 1.91 s—matching the accuracy of the best two-stage pipeline at lower latency. The globally optimal configuration is therefore the fine-tuned VLM deployed single-stage; the two-stage architecture earns its computational overhead specifically when the vision model cannot self-structure. We further demonstrate that end-to-end latency is governed by sequential VRAM reload penalties once the combined model footprint exceeds 12GB, separating architectures into three discrete latency regimes.

**Keywords:** *vision-language model, receipt extraction, local inference, commodity hardware, quantized LLM, CORD-v2, ablation study, two-stage pipeline, bootstrap confidence interval*

---

## I. INTRODUCTION

The rapid advancement of large language models (LLMs) has reshaped document intelligence and natural language processing tasks [1]. In parallel, post-training 4-bit quantization methods—including GGUF, AWQ [2], and GPTQ [14]—have dramatically reduced the memory footprint required to execute modern foundation models, enabling high-quality inference on consumer-grade GPUs without dependence on costly third-party cloud APIs. Concurrently, vision-language models (VLMs) such as Qwen2.5-VL [3] have integrated visual perception directly with linguistic decoders, allowing complex document images to be ingested end-to-end rather than serialized through detached optical character recognition (OCR) engines.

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
3. **Capability-Coverage Principle for Two-Stage Architectures (RQ3):** We show that the utility of a second-stage LLM is strictly inversely proportional to the VLM's native structuring proficiency: indispensable for generic models lacking native schema compliance (+90.76 pp), modestly helpful for un-fine-tuned base models (+1.87 pp), and redundant for domain-fine-tuned models (0.00 pp), reframing multi-stage LLM pipelines as capability-coverage mechanisms rather than universal accuracy enhancers.

---

## II. RELATED WORK

### A. Vision-Language Models for Document Understanding

Document intelligence has evolved across three major technological generations. The first generation, exemplified by LayoutLM [4] and LayoutLMv3 [CITATION NEEDED: LayoutLMv3 multimodal document pretraining], integrated 2D spatial coordinates and visual patches with text tokens, but remained strictly dependent on external optical character recognition (OCR) engines as a mandatory preprocessing step. This dependency introduced an unrecoverable failure mode: any character substitution or bounding-box segmentation error committed by the OCR engine cascaded irreversibly into the language model. 

The second generation removed this dependency via end-to-end OCR-free architectures such as Donut [5], which maps raw document images directly into structured text sequences using a visual encoder coupled with an autoregressive text decoder. 

The current third generation is defined by large general-purpose Vision-Language Models (VLMs), such as Qwen2.5-VL [3], which leverage web-scale multimodal pre-training to execute zero-shot document understanding across heterogeneous document layouts without task-specific tuning. However, standard document benchmarks typically evaluate these models in isolation, leaving uncharacterized whether an explicit downstream language model validator can compensate for quantized VLM perceptual imperfections.

### B. Local LLM Quantization and Inference on Commodity Hardware

Deploying modern foundation models locally is fundamentally bounded by GPU memory capacity. Weight quantization techniques—including AWQ [2], GPTQ [14], and the GGUF format utilized in this work—compress model parameters to 4-bit precision with minimal degradation in perplexity, enabling models that previously demanded data-center GPUs to operate within consumer hardware budgets. At the runtime serving layer, systems such as PagedAttention [10] mitigate memory fragmentation, while PowerInfer [7] exploits activation sparsity to offload inactive parameters to host RAM. Husom et al. [6] benchmarked quantized models on edge hardware, establishing that memory bandwidth and model-loading latencies often dominate computational throughput. However, prior research primarily characterizes single-model inference loops; the operational behavior of multi-model pipelines that sequentially compete for a fixed VRAM allocation remains largely unexplored.

### C. Receipt and Financial Document Information Extraction

Receipt parsing introduces domain-specific visual degradation: non-standardized layouts, thermal fading, paper wrinkles, and severe font heterogeneity across vendors. The Consolidated Receipt Dataset (CORD-v2) [11] serves as an established benchmark for receipt understanding. Unlike standard document datasets, CORD-v2 focuses on itemized line entries and financial transaction totals, omitting merchant metadata from its formal annotation schema. Standard CORD-v2 evaluation protocols compute field-level F1 across all annotated key-value pairs along with normalized Tree Edit Distance (nTED) [5], [11]. In this study, we focus on two core representative structured fields—`total_price` and `menu_items_count`—balancing high-stakes financial precision with document structural perception under resource constraints. 

Recent benchmarks, such as Berghaus et al. [17], evaluate multimodal LLMs on commercial invoices, finding that native image ingestion outperforms text-mediated pipelines; however, their evaluations evaluate closed-source models (e.g., GPT-4o, Gemini) via remote cloud APIs, disregarding on-device hardware constraints. Similarly, Perot et al. [18] introduce LMDX for document extraction, but rely on serialized OCR text rather than native visual token processing.

### D. Architectural Paradigms: Traditional OCR-Plus-LLM vs. Native VLM Pipelines

A standard baseline in industrial receipt extraction couples a dedicated OCR engine (e.g., Tesseract, PaddleOCR) with an instruction-tuned text LLM [4], [18]. While conceptually modular, this architecture suffers from two structural weaknesses:
1. **Cascading Perceptual Errors:** If the OCR stage misreads blurred thermal digits (e.g., transcribing '8' as 'B' or omitting decimal points), the visual context is lost permanently. The downstream LLM is forced to perform error recovery without access to image evidence, frequently compounding mistakes.
2. **Loss of 2D Geometric Context:** Converting 2D receipt layouts into 1D text streams destroys spatial alignment between item names on the left margin and corresponding numerical prices aligned on the right.

In contrast, native VLM architectures process visual and linguistic tokens jointly [3], [5], preserving spatial and typographical hierarchies. This paper investigates whether an end-to-end VLM should be deployed as a single-stage extractor or paired with a downstream LLM validator under a commodity 12GB VRAM budget.

---

## III. SYSTEM ARCHITECTURE AND METHODOLOGY

### A. Pipeline Architecture

The receipt extraction system operates as a sequential two-stage pipeline wherein the functional role of each stage adapts dynamically to the VLM's inherent structuring capabilities (Fig. 1):

1. **Stage 1 (Visual Feature Extraction):** An input receipt image $I$ is processed by the VLM ($M_{\text{vlm}}$). For the generic zero-shot VLM (V1), Stage 1 produces unstructured raw descriptive text $T_{\text{raw}}$. For the fine-tuned and untuned base VLMs (V2, V3), the VLM receives a strict JSON schema prompt to generate an initial structured candidate $J_{\text{raw}}$.
2. **Stage 2 (Structuring, Validation, and Normalization):** The output of Stage 1 is passed to a downstream text LLM ($M_{\text{text}}$). For generic VLM text, the LLM performs semantic parsing and entity extraction into the target schema; for fine-tuned/base VLM outputs, the LLM acts as an error-correcting validator and normalizer:
   $$J_{\text{out}} = M_{\text{text}}(O_{\text{stage1}}) = \{\text{total\_price}, \text{menu\_items\_count}\}$$

The single-stage baseline omits Stage 2 entirely, extracting fields directly from the VLM's Stage 1 output.

```
+------------------+       +----------------------+       +-----------------------+
|  Receipt Image I | ----> |  Stage 1: VLM        | ----> |  Stage 2: Text LLM    | ----> Target JSON
+------------------+       |  (Visual Extraction) |       |  (Structuring/Valid.) |       {total_price,
                           +----------------------+       +-----------------------+        menu_items_count}
                                     |                                 ^
                                     +---- [Single-Stage Bypass] ------+
```
*Fig. 1. Architectural schematic of the two-stage VLM-LLM pipeline and single-stage baseline.*

### B. Model Configurations

We evaluate three VLM variants across three text LLM architectures, producing nine distinct two-stage pipelines (P1–P9) alongside three single-stage baselines (Table I, II). VLMs V2 and V3 share identical network architectures and quantization parameters, differing exclusively in training history (V2 fine-tuned on CORD-v2; V3 untuned base), isolating the training effect.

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

All experiments were executed on an isolated workstation equipped with an NVIDIA GeForce RTX 4070 Ti GPU (12GB GDDR6X VRAM), an Intel Core i9-12900K CPU, and 32GB DDR5 host RAM, running Windows 11 and Ollama v0.5. Accuracy evaluation was conducted on the official test split of CORD-v2 ($N = 100$ receipt images). Latency benchmarking was performed on a 20-image representative subset ($seed = 42$, 3 repetitions, 3 initial warm-up runs).

To strictly isolate the contribution of Stage 2 from stochastic runtime variations, we implement a **shared Stage 1 output design**: each VLM processes the 100 test images exactly once; its raw textual output is persisted to disk. Both the single-stage evaluator and all three downstream Stage 2 models read from these identical persisted outputs. A single canonical field extraction function extracts the target entities across all evaluations. Consequently, any performance divergence between single-stage and two-stage pipelines is strictly attributable to Stage 2 processing.

### E. Evaluation Metrics and Statistical Significance

Extraction performance is evaluated via Precision ($P$), Recall ($R$), and F1-score ($F_1$):
$$P = \frac{\text{TP}}{\text{TP} + \text{FP}}, \quad R = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

Given predicted string $v_{\text{pred}}$ and ground truth string $v_{\text{gt}}$, we define:
- $\text{True Positive (TP)}:$ $\text{norm}(v_{\text{pred}}) = \text{norm}(v_{\text{gt}}) \neq \emptyset$.
- $\text{False Positive (FP)}:$ $\text{norm}(v_{\text{pred}}) \neq \emptyset \text{ and } \text{norm}(v_{\text{pred}}) \neq \text{norm}(v_{\text{gt}})$.
- $\text{False Negative (FN)}:$ $\text{norm}(v_{\text{pred}}) = \emptyset \text{ while } \text{norm}(v_{\text{gt}}) \neq \emptyset$.

The normalization function $\text{norm}(\cdot)$ converts strings to lowercase, strips leading/trailing whitespace, and removes standard punctuation separators (`.`, `,`, `-`), ensuring that currency representations (e.g., "60.000" vs. "60,000" vs. "60000") match correctly.

*Analytical Behavior of Recall in Structured Extraction:* Because language models rarely emit empty fields when processing a receipt, False Negatives occur only when JSON syntax is completely corrupt or a field is explicitly omitted. Consequently, Recall reflects *schema coverage* rather than entity recall in the information-retrieval sense, saturating near 1.0 (0.94–1.00) for all functional pipelines. F1 score variance is therefore driven predominantly by Precision. To confirm that model rankings are not an artifact of this convention, we also evaluated pipelines under standard Information Extraction (IE) F1—where incorrect predictions count symmetrically as both FP (spurious prediction) and FN (unretrieved true entity). Under standard IE formulation, while absolute scores scale proportionally, the exact relative ranking across all nine pipelines remains 100% invariant ($P_5 > P_4 > P_1 > P_8 > P_2 > P_7 > P_6 > P_9 > P_3$).

*Statistical Significance:* To verify that accuracy differences are statistically robust on $N = 100$ samples, we compute **95% bootstrap confidence intervals** ($B = 1000$ iterations with replacement), reporting empirical [2.5%, 97.5%] percentiles for all overall F1 scores.

Two fields are evaluated: **`total_price`**, extracted natively from `gt_parse.total.total_price`, and **`menu_items_count`**, a derived topological metric defined as $\text{cardinality}(\text{gt\_parse.menu})$.

### F. Reproducibility Protocol and System Specifications

To ensure exact reproducibility, Table III summarizes the complete hardware, software, decoding hyperparameters, and prompt templates utilized across all experimental evaluations.

| Parameter | Configuration Specification |
|---|---|
| **GPU / VRAM** | NVIDIA GeForce RTX 4070 Ti (12,282 MB GDDR6X, 192-bit, 504 GB/s bandwidth) |
| **Host System** | Intel Core i9-12900K, 32GB DDR5-4800 RAM, Windows 11 Enterprise |
| **Serving Runtime** | Ollama Runtime (GGUF backend, llama.cpp execution core) |
| **Quantization** | Q4_K_M (4-bit medium) for language decoders; FP16 for vision encoders |
| **Decoding Config** | Greedy decoding (`temperature = 0.0`, `top_p = 1.0`, `repeat_penalty = 1.1`) |
| **Context Window** | `num_ctx = 4096` tokens across all models |
| **Max Generation** | `num_predict = 1024` tokens (Stage 1 VLM); `num_predict = 512` tokens (Stage 2 LLM) |
| **Image Preprocessing**| PIL RGB, aspect-ratio preserved clamping to $\max(W, H) \le 1200\text{ px}$, JPEG quality 85 |
| **Stage 1 FT/Base Prompt**| `"Extract the receipt from the image into a structured JSON. Your output should contain ONLY correct JSON!"` |
| **Stage 1 Generic Prompt**| `"Extract all the text and information from this receipt image accurately. Pay special attention to the names of the items purchased, the quantities, the individual prices, the merchant name, the date, and the total/grand total amount."` |
| **Stage 2 Text LLM Prompt**| `"You are an assistant that parses receipt data into strict JSON. Given the raw text extracted from a receipt below, parse it into JSON with these exact keys:\n- \"total_price\": number or string, the grand total amount paid.\n- \"menu_items_count\": integer, the number of distinct items/menus bought.\nIf a field is not found, set it to null. Return ONLY valid raw JSON without markdown code blocks, explanations, or extra text.\n\nRaw Receipt Text:\n{raw_text}"` |

---

## IV. EXPERIMENTAL RESULTS

### A. Single-Stage Baselines

Table I reports single-stage extraction accuracy and latency across the three VLMs, evaluated directly on raw Stage 1 outputs. The generic Qwen2.5-VL 7B scores 0.0000 across all fields: prompted for extraction, it emits multi-paragraph descriptive prose without JSON structure. The untuned base Qwen3-VL 4B achieves F1 = 0.8889 [95% CI: 0.8530, 0.9192]. The domain-fine-tuned Qwen3-VL 4B achieves the highest single-stage accuracy at **F1 = 0.9737 [95% CI: 0.9568, 0.9872]** at the fastest inference speed (1.91 s). Crucially, the 95% bootstrap confidence intervals between the fine-tuned and base models **do not overlap**, providing statistically definitive confirmation of the fine-tuning effect (RQ1).

**TABLE I: SINGLE-STAGE VLM BASELINE ACCURACY AND 95% BOOTSTRAP CI (N = 100)**

| VLM Model | Category | Overall F1 (95% CI) | Precision | Recall | `total_price` F1 | `items_count` F1 | Latency (s) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Qwen2.5-VL 7B | Generic | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.23 |
| Qwen3-VL 4B Base | Base Ablation | 0.8889 [0.8530, 0.9192] | 0.8432 | 0.9398 | 0.8485 | 0.9247 | 2.14 |
| **Qwen3-VL 4B FT** | **Fine-Tuned** | **0.9737 [0.9568, 0.9872]** | **0.9686** | **0.9788** | **0.9785** | **0.9691** | **1.91** |

### B. Two-Stage Pipeline Accuracy

Table II reports accuracy for the nine two-stage pipelines on the identical 100 test images. Across all pipelines, P5 (fine-tuned VLM + Gemma4 E4B) achieves the highest overall accuracy at **F1 = 0.9737 [95% CI: 0.9544, 0.9895]** and the highest `total_price` F1 (0.9840). Pipelines utilizing Llama3.1 8B (P3, P6, P9) demonstrate a notable drop in overall F1 (0.6644–0.7580); as analyzed in Section V.D, this is driven by semantic line-item null refusal rather than parsing fragility.

**TABLE II: TWO-STAGE PIPELINE ACCURACY AND 95% BOOTSTRAP CI (N = 100)**

| # | VLM Category | Pipeline (VLM + Text LLM) | Overall F1 (95% CI) | Precision | Recall | `total_price` F1 | `items_count` F1 |
|---|---|---|:---:|:---:|:---:|:---:|:---:|
| P1 | Generic | Qwen2.5-VL 7B + Qwen2.5 14B | 0.9076 [0.8721, 0.9366] | 0.8351 | 0.9939 | 0.9266 | 0.8889 |
| P2 | Generic | Qwen2.5-VL 7B + Gemma4 E4B | 0.8889 [0.8510, 0.9239] | 0.8000 | 1.0000 | 0.8824 | 0.8950 |
| P3 | Generic | Qwen2.5-VL 7B + Llama3.1 8B | 0.6644 [0.6050, 0.7152] | 0.4974 | 1.0000 | 0.8690 | 0.3871 |
| P4 | Fine-Tuned | Qwen3-VL 4B FT + Qwen2.5 14B | 0.9373 [0.9116, 0.9622] | 0.8821 | 1.0000 | 0.9617 | 0.9130 |
| **P5** | **Fine-Tuned** | **Qwen3-VL 4B FT + Gemma4 E4B** | **0.9737 [0.9544, 0.9895]** | **0.9487** | **1.0000** | **0.9840** | **0.9637** |
| P6 | Fine-Tuned | Qwen3-VL 4B FT + Llama3.1 8B | 0.7580 [0.7143, 0.8000] | 0.6103 | 1.0000 | 0.9444 | 0.5075 |
| P7 | Base Ablation | Qwen3-VL 4B Base + Qwen2.5 14B | 0.8793 [0.8373, 0.9162] | 0.7846 | 1.0000 | 0.9017 | 0.8571 |
| P8 | Base Ablation | Qwen3-VL 4B Base + Gemma4 E4B | 0.9076 [0.8765, 0.9355] | 0.8308 | 1.0000 | 0.8953 | 0.9189 |
| P9 | Base Ablation | Qwen3-VL 4B Base + Llama3.1 8B | 0.7419 [0.6849, 0.7938] | 0.5928 | 0.9914 | 0.7742 | 0.7097 |

### C. Inference Speed and Latency Characterization

Table IV reports inference speed metrics across the 20-image sequential benchmark under realistic per-document execution. End-to-end latency segregates into three discrete tiers governed by model footprint relative to the 12GB VRAM ceiling rather than raw token throughput:
- **Tier 1 (Severe Reload Overhead, 11.75–15.21 s):** P1, P3, P4, and P7 exceed physical VRAM capacity, triggering mandatory model eviction and reloading between Stage 1 and Stage 2.
- **Tier 2 (Marginal Residency, 3.83–4.88 s):** P2 and P6 experience context handoff overheads or larger vision-encoder processing times.
- **Tier 3 (Full Co-Residency, 2.41–2.74 s):** P5, P8, and P9 simultaneously reside within the 12GB budget, executing without model reloads.

**TABLE IV: INFERENCE SPEED AND LATENCY (RTX 4070 Ti 12GB, sequential per-document)**

| # | Pipeline (VLM + Text LLM) | Vision TTFT (s) | Vision TPS | Text TPS | Total Latency (s) |
|---|---|:---:|:---:|:---:|:---:|
| P1 | Qwen2.5-VL 7B + Qwen2.5 14B | 0.83 | 82.49 | 46.48 | 15.21 |
| P2 | Qwen2.5-VL 7B + Gemma4 E4B | 0.23 | 81.34 | 89.18 | 3.83 |
| P3 | Qwen2.5-VL 7B + Llama3.1 8B | 0.85 | 82.38 | 86.08 | 13.90 |
| P4 | Qwen3-VL 4B FT + Qwen2.5 14B | 0.49 | 116.47 | 46.68 | 12.77 |
| **P5** | **Qwen3-VL 4B FT + Gemma4 E4B** | **0.13** | **115.42** | **92.97** | **2.46** |
| P6 | Qwen3-VL 4B FT + Llama3.1 8B | 2.28 | 91.22 | 66.88 | 4.88 |
| P7 | Qwen3-VL 4B Base + Qwen2.5 14B | 0.46 | 127.27 | 49.88 | 11.75 |
| P8 | Qwen3-VL 4B Base + Gemma4 E4B | 0.11 | 129.07 | 105.31 | 2.74 |
| P9 | Qwen3-VL 4B Base + Llama3.1 8B | 0.01* | 128.93 | 91.19 | 2.41 |

*\* Warm VRAM residency artifact from the immediately preceding P8 run (addressed via randomized re-run protocol).*

---

## V. DISCUSSION

### A. Effect of Domain Fine-Tuning (RQ1)

The single-stage baselines (Table I) provide the cleanest isolation of domain fine-tuning. Comparing Qwen3-VL 4B FT directly against its untuned Base counterpart reveals an improvement of +8.48 pp overall F1 (0.9737 vs. 0.8889). Critically, the 95% bootstrap confidence intervals do not overlap: Base is bounded at [0.8530, 0.9192] while FT reaches [0.9568, 0.9872]. Per-field breakdowns demonstrate consistent gains: `total_price` F1 rises from 0.8485 to 0.9785 (+13.00 pp), and `menu_items_count` rises from 0.9247 to 0.9691 (+4.44 pp).

At the two-stage level, fine-tuning improves overall F1 in every matching Stage 2 pairing (+6.61 pp with Gemma4 E4B, +5.80 pp with Qwen2.5 14B, +1.61 pp with Llama3.1 8B). Domain fine-tuning fundamentally elevates the VLM's intrinsic visual structuring capability, reducing its reliance on downstream linguistic post-processing.

### B. Accuracy–Latency Trade-Off and the Global Optimum (RQ2)

Among two-stage pipelines, P5 (FT VLM + Gemma4 E4B) is strictly Pareto-optimal within the two-stage set, attaining the highest accuracy (F1 = 0.9737) in the lowest latency tier (2.46 s), enabled by Gemma4 E4B's MatFormer elastic memory footprint (~4B effective parameters) that permits simultaneous co-residence in 12GB VRAM.

However, examining the global design space reveals that **the fine-tuned VLM run single-stage achieves identical accuracy (F1 = 0.9737 [95% CI: 0.9568, 0.9872]) at lower latency (1.91 s)**. Because single-stage execution completely eliminates inter-model communication and VRAM handoffs, it Pareto-dominates all nine two-stage pipelines.

### C. When Does the Second Stage Help? (RQ3)

Comparing single-stage against two-stage performance on identical Stage 1 outputs reveals a clear inverse relationship: the utility of Stage 2 decreases monotonically as the VLM's native structuring capability increases (Table V):

**TABLE V: VALUE OF STAGE 2 STRUCTURING ACROSS VLM TYPES**

| VLM Architecture | Single-Stage F1 | Best Two-Stage F1 | Net Δ (Stage 2 Contribution) |
|---|:---:|:---:|:---:|
| Qwen2.5-VL 7B (Generic) | 0.0000 | 0.9076 (P1) | **+90.76 pp (Indispensable)** |
| Qwen3-VL 4B Base (Untuned) | 0.8889 | 0.9076 (P8) | **+1.87 pp (Beneficial)** |
| Qwen3-VL 4B FT (Fine-Tuned) | 0.9737 | 0.9737 (P5) | **0.00 pp (Redundant)** |

For generic VLMs that emit unstructured descriptive prose, Stage 2 is an absolute prerequisite (+90.76 pp). For untuned base VLMs with imperfect formatting, Stage 2 yields a modest recovery (+1.87 pp overall, +5.32 pp on `total_price`). For domain-fine-tuned VLMs that output schema-compliant JSON natively, Stage 2 acts as a passthrough, adding latency without accuracy gains. The two-stage architecture is therefore best understood as a **capability-coverage mechanism** rather than a universal accuracy enhancer.

### D. Formatting Fragility vs. Semantic Refusal: An Empirical Audit of Llama 3.1

Pipelines pairing Llama3.1 8B with VLMs (P3, P6, P9) exhibited depressed overall F1 (0.6644–0.7580). To determine whether this degradation stemmed from parser fragility (e.g., regex failing on markdown fences or conversational preambles) or model failure, we conducted a full empirical audit across all 300 raw outputs generated by Llama 3.1:

1. **Markdown Adherence:** 99.3% (298/300) of Llama 3.1 outputs were encapsulated cleanly in standard markdown JSON blocks (` ```json ... ``` `) and were successfully parsed without syntax errors.
2. **Financial Numerical Precision:** On `total_price`, Llama 3.1 performed well, achieving F1 = 0.9444 in P6 with 78/100 exact string matches.
3. **Line-Item Refusal Root Cause:** The primary driver of degraded F1 was an intrinsic reluctance to aggregate line items: Llama 3.1 explicitly generated `"menu_items_count": null` in 69% of cases for P3, 60% for P6, and 32% for P9. When mapped to schema requirements, `null` coerced to 0, producing False Positives against non-zero ground truths.

This empirical finding confirms that Llama 3.1's degradation is not a failure of parsing infrastructure, but a semantic conservatism in instruction following: when receipt text is loosely formatted, Llama 3.1 defaults to null rather than estimating line-item cardinality.

### E. Limitations and Threats to Validity

Several constraints bound this study:
1. **Target Field Scope:** Our evaluation evaluates two key fields (`total_price` and `menu_items_count`). While `total_price` captures financial precision and `menu_items_count` evaluates structural line parsing, full CORD-v2 benchmarking encompasses line-item text (`nm`, `price`, `cnt`), subtotal fields, and normalized Tree Edit Distance (nTED). On the official model card, the fine-tuned VLM achieves a published full-schema `field_f1` of 0.8737 and `nTED` of 0.9051. Future work will extend local quantized benchmarking to full hierarchical schemas.
2. **Hardware Budget:** Evaluations were conducted on a single 12GB GPU tier (RTX 4070 Ti). While the absolute latency boundaries correspond to this specific memory budget, the fundamental latency mechanism—VRAM eviction overhead when combined footprints exceed capacity—generalizes across GPU tiers.
3. **Generic VLM Prompt Asymmetry:** In the primary benchmark, the generic VLM received a descriptive extraction prompt reflecting its zero-shot document OCR role. Evaluating whether zero-shot generic models can adhere to strict JSON schemas under identical prompts remains an informative point of comparison.

---

## VI. CONCLUSION

This paper conducted a controlled empirical study of single-stage and two-stage quantized VLM-LLM pipelines for receipt extraction on a 12GB commodity GPU. Using a shared Stage 1 output design and 1000-iteration bootstrap confidence intervals, our findings demonstrate that:
1. Domain fine-tuning significantly elevates extraction accuracy at the VLM level (+8.48 pp F1, with non-overlapping 95% CIs: [0.9568, 0.9872] vs. [0.8530, 0.9192]).
2. Multi-model latency on consumer GPUs is governed primarily by sequential VRAM reload overheads rather than token generation throughput, creating distinct latency regimes.
3. The value of a second-stage text LLM is inversely related to the VLM's native structuring ability. The two-stage pipeline is essential for generic models (+90.76 pp), beneficial for untuned base models (+1.87 pp), and redundant for domain-fine-tuned models (0.00 pp).

Consequently, the globally Pareto-optimal configuration on commodity hardware is single-stage inference with a domain-fine-tuned VLM (F1 = 0.9737, 1.91 s), while multi-stage pipelines are best reserved as capability-coverage solutions when domain fine-tuning is unavailable.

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

[19] Y. Huang, T. Lv, L. Cui, Y. Lu, F. Wei, "LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking," in *Proc. 30th ACM International Conference on Multimedia (MM '22)*, 2022, pp. 4083–4091.

[20] H. Liu, C. Li, Q. Wu, Y. J. Lee, "Visual Instruction Tuning," *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.

[21] M. Mathew, D. Karatzas, C. V. Jawahar, "DocVQA: A Dataset for VQA on Document Images," in *Proc. IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2021, pp. 2200–2209.

[22] D. D. Lewis, "Evaluating and Optimizing Autonomous Text Classification Systems," in *Proc. 18th Annual International ACM SIGIR Conference*, 1995, pp. 246–254.

[23] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*, CRC press, 1994.

[24] A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever, "Robust Speech Recognition via Large-Scale Weak Supervision," in *Proc. 40th International Conference on Machine Learning (ICML)*, 2023.

[25] C. Tensmeyer and T. Martinez, "Analysis of Convolutional Neural Networks for Document Image Classification," in *14th IAPR International Conference on Document Analysis and Recognition (ICDAR)*, 2017, pp. 388–393.
