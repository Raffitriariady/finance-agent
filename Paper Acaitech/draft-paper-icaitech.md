# Performance and Accuracy Analysis of Quantized Vision-Language and Language Model Pipelines for Automated Receipt Extraction on Commodity Hardware

**Muhammad Raffi Tri Ariady**  
*Department of Informatics, Faculty of Computer Science, Universitas Sriwijaya, Palembang, Indonesia*  

---

## ABSTRACT

The availability of 4-bit quantized open-weight large language models (LLMs) in GGUF format has made high-quality local inference feasible on consumer-grade GPUs without cloud API dependency. However, limited research has evaluated multi-model pipelines combining vision-language models (VLMs) and text language models for structured document understanding tasks on commodity hardware. This paper presents a performance and accuracy analysis of a two-stage VLM-LLM pipeline for automated receipt information extraction, including an ablation study to isolate the effect of domain fine-tuning. In the first stage, a VLM processes receipt images to extract raw textual content; in the second stage, a text LLM structures the output into a machine-readable JSON format. We evaluate three VLM variants—a generic zero-shot model (Qwen2.5-VL 7B), a domain-fine-tuned model (Qwen3-VL 4B trained on CORD-v2), and its untuned base counterpart (Qwen3-VL 4B base, used as ablation baseline)—each paired with three text LLMs from distinct model families (Qwen2.5 14B, Gemma4 E4B, and Llama3.1 8B), resulting in nine pipeline configurations evaluated on an NVIDIA RTX 4070 Ti GPU (12GB VRAM). Using the CORD-v2 benchmark dataset, we measure inference speed (time to first token, tokens per second, total latency) and extraction accuracy (precision, recall, F1-score). Our ablation study demonstrates that fine-tuning on CORD-v2 improves `total_price` extraction F1 by up to +8.87 percentage points over the untuned base model of identical architecture. The optimal Pareto-balanced pipeline pairs the fine-tuned VLM with Gemma4 E4B, achieving an overall F1 of 0.9256 and end-to-end latency of 2.46 seconds per receipt.

**Keywords:** *vision-language model, receipt extraction, local inference, commodity hardware, quantized LLM, CORD-v2, document understanding, ablation study*

---

## I. INTRODUCTION

The rapid advancement of large language models (LLMs) has transformed numerous natural language processing tasks, from text generation to complex reasoning [1]. The development of efficient quantization techniques—including 4-bit formats such as GGUF (used by llama.cpp-based runtimes) and AWQ [2]—has substantially reduced the memory requirements of large models, enabling high-quality inference on consumer-grade graphics processing units (GPUs) without reliance on cloud-based API services. Concurrently, the emergence of vision-language models (VLMs) such as Qwen2.5-VL [3] has extended LLM capabilities to multimodal inputs, allowing direct processing of document images alongside text prompts.

Document understanding—the automated extraction of structured information from document images—represents a particularly compelling application for these models. Traditional approaches rely on multi-step pipelines involving optical character recognition (OCR) engines followed by rule-based or template-matching post-processing [4]. While effective for standardized documents, these approaches struggle with the diverse layouts, varying print quality, and informal formatting commonly found in real-world receipts. Recent OCR-free approaches, exemplified by the Document Understanding Transformer (Donut) [5], have demonstrated that end-to-end transformer architectures can directly map document images to structured outputs without explicit OCR stages.

Despite these advances, a critical gap remains in the literature. While several studies have benchmarked LLM inference performance on edge devices and commodity hardware [6][7], and others have evaluated VLMs for document understanding tasks [8], few have investigated the combined performance characteristics of *multi-model pipelines* where a VLM and a text LLM operate in sequence on consumer-grade hardware. This is particularly relevant for financial document processing, where data sensitivity necessitates local inference without cloud API dependencies, and where both extraction accuracy and processing speed are critical for practical deployment [9].

In this paper, we address this gap by evaluating a two-stage VLM-LLM pipeline for automated receipt information extraction on a single NVIDIA RTX 4070 Ti GPU. We compare three VLM variants—a generic zero-shot model, a domain-fine-tuned model, and its untuned base model (for ablation)—each paired with three text LLMs from different model families. All models are served locally using quantized GGUF formats via Ollama, without any cloud API involvement.

Our contributions are fourfold:
1. We provide empirical measurements of inference speed (Vision TTFT, decoding TPS, total latency) for **nine VLM-LLM pipeline configurations** across three distinct LLM families on a single consumer GPU (12GB VRAM).
2. We quantify the accuracy trade-off between a generic zero-shot VLM and a domain-fine-tuned VLM for receipt extraction using the CORD-v2 benchmark dataset [11], reporting precision, recall, and per-field F1-scores.
3. We conduct an **ablation study** using the untuned base model of identical architecture to the fine-tuned VLM, isolating the isolated quantitative effect of CORD-v2 domain fine-tuning on extraction accuracy.
4. We identify the Pareto-optimal pipeline (`Qwen3-VL 4B FT` + `Gemma4 E4B`) achieving overall F1 = 0.9256 and real-time execution (< 2.5 seconds per receipt) without GPU memory reload overhead.

---

## II. RELATED WORK

### A. Vision-Language Models for Document Understanding
Document Image Understanding (DIU) has evolved from traditional pipelines relying on standalone OCR engines combined with rule-based heuristics [4] to deep multimodal architectures. LayoutLM [4] pioneered the integration of text, visual features, and spatial bounding boxes in pre-trained models. However, LayoutLM requires external OCR preprocessing, inheriting errors from OCR engines. Donut [5] introduced an OCR-free end-to-end transformer architecture, directly generating structured text from visual tokens. More recently, generic vision-language models such as Qwen2.5-VL [3] have set state-of-the-art benchmarks across diverse visual document tasks. In this work, we evaluate whether zero-shot generic VLMs or specialized domain-fine-tuned VLMs provide better input representation for secondary structuring models.

### B. Local LLM Quantization and Inference on Commodity Hardware
Serving LLMs locally on consumer-grade hardware is constrained by GPU VRAM capacity. Post-training quantization techniques, notably 4-bit Activation-aware Weight Quantization (AWQ) [2] and GGUF format served via llama.cpp/Ollama, compress 7B–14B parameter models to fit within 4GB–9GB VRAM allocations. PowerInfer [7] demonstrates optimized activation-aware model partitioning for consumer-grade GPU inference. Husom et al. [6] benchmarked multi-model local inference on edge devices, establishing that pipeline latency is heavily governed by memory bandwidth and sequential model loading overhead. Our study builds upon this foundation by quantifying sequential model reload penalties in a two-stage VLM-LLM architecture on a consumer GPU.

### C. Receipt Information Extraction Benchmarks
Receipt information extraction presents unique challenges due to thermal paper degradation, non-standardized layouts, and diverse fonts. The Consolidated Receipt Dataset (CORD-v2) [11] serves as a primary benchmark for post-OCR parsing evaluation. CORD-v2's annotation schema does not capture merchant identity as a structured field; ground truth is limited to itemized menu entries and financial totals. The standard CORD-v2 evaluation protocol uses field-level F1 (computed across all annotated fields) and normalized Tree Edit Distance (nTED) [CITATION NEEDED: cite CORD original paper or Donut paper for nTED definition]. Due to scope constraints, our evaluation focuses on two representative structured fields (`total_price` and `menu_items_count`) as a targeted subset; the single-stage baseline for the fine-tuned VLM reports field_f1 = 0.8737 on the same test split [CITATION NEEDED: cite ratlinghitman/qwen3vl-4b model card or equivalent source], providing an external reference point for our pipeline results.

---

## III. SYSTEM ARCHITECTURE AND METHODOLOGY

### A. Pipeline Architecture
The proposed system employs a two-stage sequential architecture:
1. **Stage 1 (Visual Text Extraction):** A visual receipt image $I$ is passed to the VLM ($M_{vlm}$). The VLM decodes the image and outputs a raw text string $T_{raw} = M_{vlm}(I)$ containing all recognizable textual tokens.
2. **Stage 2 (JSON Structuring & Categorization):** $T_{raw}$ is formatted into a strict prompt and passed to the text LLM ($M_{text}$). $M_{text}$ parses the raw text into a validated JSON schema:
   $$J_{out} = M_{text}(T_{raw}) = \{\text{"total\_price": } S_{price}, \text{"menu\_items\_count": } N_{items}\}$$

```
  [Receipt Image] ──► [Stage 1: VLM] ──► (Raw Text) ──► [Stage 2: Text LLM] ──► [JSON Output]
```

### B. Pipeline Configurations
We evaluate **nine pipeline configurations** formed by combining 3 VLM variants and 3 Text LLM families. The three VLM variants include a base model and its fine-tuned counterpart of identical architecture, enabling a controlled ablation study:

| Pipeline ID | Stage 1 VLM Model | Stage 2 Text LLM Model | VLM Category |
|---|---|---|---|
| **P1** | Qwen2.5-VL 7B (Generic Zero-Shot) | Qwen2.5 14B | Generic |
| **P2** | Qwen2.5-VL 7B (Generic Zero-Shot) | Gemma4 E4B | Generic |
| **P3** | Qwen2.5-VL 7B (Generic Zero-Shot) | Llama 3.1 8B | Generic |
| **P4** | Qwen3-VL 4B (CORD-v2 Fine-Tuned) | Qwen2.5 14B | Fine-Tuned |
| **P5** | Qwen3-VL 4B (CORD-v2 Fine-Tuned) | Gemma4 E4B | Fine-Tuned |
| **P6** | Qwen3-VL 4B (CORD-v2 Fine-Tuned) | Llama 3.1 8B | Fine-Tuned |
| **P7** | Qwen3-VL 4B (Base, No Fine-Tuning) | Qwen2.5 14B | Base (Ablation) |
| **P8** | Qwen3-VL 4B (Base, No Fine-Tuning) | Gemma4 E4B | Base (Ablation) |
| **P9** | Qwen3-VL 4B (Base, No Fine-Tuning) | Llama 3.1 8B | Base (Ablation) |

### C. Model Specifications and Quantization
All models are served in GGUF quantized format via Ollama on a single local GPU:
- **Qwen2.5-VL 7B** (V1): 7B-parameter generic VLM, served in 4-bit GGUF quantization. [CITATION NEEDED: Qwen2.5-VL technical report ref [3]]
- **Qwen3-VL 4B Fine-Tuned** (V2): 4B-parameter VLM fine-tuned on CORD-v2 receipt data. The language decoder is quantized to 4-bit (Q4_K_M) while the vision encoder remains at f16 precision, consistent with the published model configuration.
- **Qwen3-VL 4B Base** (V3): Untuned base model of identical architecture to V2, downloaded from the official `Qwen/Qwen3-VL-4B-Instruct-GGUF` repository, using the same quantization levels (language Q4_K_M, vision f16) to ensure a fair ablation comparison where only the training data differs.
- **Gemma4 E4B**: A model with 8B raw parameters utilizing a MatFormer elastic architecture [CITATION NEEDED: Gemma 3n/4 technical report for E4B architecture description], achieving a memory footprint equivalent to approximately 4B effective parameters via per-layer embedding caching and parameter skipping. This efficient design enables both VLM and Gemma4 E4B to reside simultaneously in 12GB VRAM.
- **Qwen2.5 14B**: [CITATION NEEDED: Qwen2.5 technical report ref [17]]
- **Llama 3.1 8B**: [CITATION NEEDED: Llama 3 herd paper ref [13]]

For fine-tuned and base ablation VLMs (V2, V3), the prompt used in Stage 1 follows the model card specification: *"Extract the receipt from the image into a structured JSON. Your output should contain ONLY correct JSON!"* — ensuring consistency with the published baseline evaluation. For the generic VLM (V1), a descriptive extraction prompt is used as its output is unstructured text processed by Stage 2.

### D. Experimental Setup and Hardware
All evaluations were executed on a dedicated commodity GPU workstation:
- **GPU:** NVIDIA GeForce RTX 4070 Ti (12GB GDDR6X VRAM, 7680 CUDA cores)
- **CPU & RAM:** Intel Core i9-12900K, 32GB DDR5 RAM
- **Serving Runtime:** Ollama local serving engine (GGUF quantization)
- **Dataset:** CORD-v2 test split ($N = 100$ receipt images for accuracy evaluation; $N = 20$ random subset with seed=42, 3x repetitions and 3x automated warmup passes for speed evaluation).

### E. Evaluation Metrics
Extraction accuracy is measured using normalized Precision ($P$), Recall ($R$), and F1-score ($F_1$) calculated per field and overall:
$$P = \frac{TP}{TP + FP}, \quad R = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$
where a True Positive ($TP$) is defined as an exact string match after alphanumeric normalization between predicted and ground truth values. A False Negative ($FN$) is recorded only when the predicted field is entirely absent or empty; models that produce an incorrect non-empty value are counted as False Positive ($FP$). Consequently, Recall predominantly reflects whether models produce any output for a field, while Precision is the primary differentiator of extraction quality.

Two fields are evaluated:
- **`total_price`**: Grand total transaction amount, extracted natively from `gt_parse.total.total_price` in CORD-v2.
- **`menu_items_count`**: A *derived* metric computed as the cardinality of the `menu` array in the ground truth annotation (`len(gt_parse.menu)`), as CORD-v2 does not natively provide this as a discrete field.

Inference speed is measured via:
- **Vision TTFT ($s$):** Time to First Token during visual encoding (approximated from Ollama's `prompt_eval_duration`).
- **Decoding Throughput (tok/s):** Tokens Per Second during output generation.
- **Total Latency ($s$):** End-to-end wall-clock time for both stages combined ($t_{VLM} + t_{LLM}$).

---

## IV. EXPERIMENTAL RESULTS

### A. Extraction Accuracy Analysis

Table I summarizes the extraction accuracy across all nine evaluated pipelines on 100 CORD-v2 test receipt images. Pipelines are grouped by VLM category.

**TABLE I: ACCURACY BENCHMARK ON CORD-v2 DATASET (N = 100)**

| # | VLM Category | Pipeline (VLM + Text LLM) | Overall F1 | Overall Prec | Overall Rec | `total_price` F1 | `items_count` F1 |
|---|---|---|---|---|---|---|---|
| P1 | Generic (7B) | `Qwen2.5-VL 7B` + `Qwen2.5 14B` | 0.9106 | 0.8402 | 0.9939 | 0.9266 | **0.8950** |
| P2 | Generic (7B) | `Qwen2.5-VL 7B` + `Gemma4 E4B` | 0.8889 | 0.8000 | 1.0000 | 0.8889 | 0.8889 |
| P3 | Generic (7B) | `Qwen2.5-VL 7B` + `Llama3.1 8B` | 0.6598 | 0.4923 | 1.0000 | 0.8554 | 0.4000 |
| P4 | Fine-Tuned (4B FT) | `Qwen3-VL 4B FT` + `Qwen2.5 14B` | 0.8920 | 0.8051 | 1.0000 | 0.9674 | 0.8095 |
| **P5** | **Fine-Tuned (4B FT)** | **`Qwen3-VL 4B FT` + `Gemma4 E4B`** | **0.9256** | **0.8615** | **1.0000** | **0.9840** | 0.8636 |
| P6 | Fine-Tuned (4B FT) | `Qwen3-VL 4B FT` + `Llama3.1 8B` | 0.6598 | 0.4948 | 0.9897 | 0.8889 | 0.3333 |
| P7 | Base Ablation (4B) | `Qwen3-VL 4B Base` + `Qwen2.5 14B` | 0.8793 | 0.7846 | 1.0000 | 0.9017 | 0.8571 |
| P8 | Base Ablation (4B) | `Qwen3-VL 4B Base` + `Gemma4 E4B` | 0.9076 | 0.8308 | 1.0000 | 0.8953 | **0.9189** |
| P9 | Base Ablation (4B) | `Qwen3-VL 4B Base` + `Llama3.1 8B` | 0.7419 | 0.5928 | 0.9914 | 0.7742 | 0.7097 |

Pipeline P5 achieved the highest overall F1 = **0.9256**, driven by near-perfect grand total extraction (`total_price` F1 = **0.9840**).

### B. Inference Speed and Throughput Analysis

Table II presents latency and throughput metrics from the 20-image speed benchmark (3x repetitions, 3x automated CUDA warmup).

**TABLE II: INFERENCE SPEED AND THROUGHPUT BENCHMARK (NVIDIA RTX 4070 Ti 12GB)**

| # | VLM Category | Pipeline (VLM + Text LLM) | Vision TTFT (s) | Vision TPS (tok/s) | Text TPS (tok/s) | Total Latency (s) |
|---|---|---|---|---|---|---|
| P1 | Generic (7B) | `Qwen2.5-VL 7B` + `Qwen2.5 14B` | 0.83 | 82.49 | 46.48 | 15.21 |
| P2 | Generic (7B) | `Qwen2.5-VL 7B` + `Gemma4 E4B` | 0.23 | 81.34 | 89.18 | 3.83 |
| P3 | Generic (7B) | `Qwen2.5-VL 7B` + `Llama3.1 8B` | 0.85 | 82.38 | 86.08 | 13.90 |
| P4 | Fine-Tuned (4B FT) | `Qwen3-VL 4B FT` + `Qwen2.5 14B` | 0.49 | 116.47 | 46.68 | 12.77 |
| **P5** | **Fine-Tuned (4B FT)** | **`Qwen3-VL 4B FT` + `Gemma4 E4B`** | **0.13** | 115.42 | **92.97** | **2.46** |
| P6 | Fine-Tuned (4B FT) | `Qwen3-VL 4B FT` + `Llama3.1 8B` | 2.28 | 91.22 | 66.88 | 4.88 |
| P7 | Base Ablation (4B) | `Qwen3-VL 4B Base` + `Qwen2.5 14B` | 0.46 | 127.27 | 49.88 | 11.75 |
| P8 | Base Ablation (4B) | `Qwen3-VL 4B Base` + `Gemma4 E4B` | 0.11 | **129.07** | **105.31** | 2.74 |
| P9 | Base Ablation (4B) | `Qwen3-VL 4B Base` + `Llama3.1 8B` | 0.01 | 128.93 | 91.19 | 2.41 |

---

## V. DISCUSSION

### A. Sequential Model Reload Overhead and Pareto Optimality
The empirical results highlight a major performance disparity in total latency. Pipelines pairing Stage 1 and Stage 2 models whose combined VRAM footprint exceeds the 12GB GPU capacity (P1, P3, P4, P7) incurred total latencies between **11.75s and 15.21s**. Under Ollama's single-model VRAM residency policy, loading a new model requires unloading the previous one from VRAM, performing sequential model reload to and from system RAM between Stage 1 and Stage 2. This reload overhead dominates end-to-end latency.

Conversely, Pipeline P5 (`Qwen3-VL 4B FT` + `Gemma4 E4B`) and P8/P9 fit within the 12GB VRAM budget simultaneously, eliminating reload penalties. P5 executes in **2.46 seconds per receipt**—a **6.18× speedup** over P1 while simultaneously achieving higher overall F1 accuracy (0.9256 vs 0.9106).

### B. Model Scaling vs. Domain Fine-Tuning
When paired with Qwen2.5 14B (P1 vs P4), the generic zero-shot 7B VLM slightly outperforms the fine-tuned 4B VLM (F1 0.9106 vs 0.8920), consistent with the model scaling hypothesis that larger zero-shot capacity can compensate for domain specificity. However, when paired with the lightweight Gemma4 E4B (P2 vs P5), the fine-tuned VLM substantially outperforms the generic model (F1 0.9256 vs 0.8889), particularly on `total_price` extraction (F1 0.9840 vs 0.8889). Domain fine-tuning appears to produce more structured, consistent OCR outputs that enable lightweight text models to parse financial fields with higher precision.

### C. Ablation Study: Isolating the Effect of Fine-Tuning
Pipelines P7–P9 employ the same base model architecture and quantization as P4–P6, differing only in the absence of CORD-v2 fine-tuning. This controlled comparison isolates the pure training effect:

- **`total_price` F1 improvement from fine-tuning** (paired by LLM):
  - With Qwen2.5 14B: 0.9674 (FT) vs 0.9017 (Base) → **+6.57 pp**
  - With Gemma4 E4B: 0.9840 (FT) vs 0.8953 (Base) → **+8.87 pp**
  - With Llama3.1 8B: 0.8889 (FT) vs 0.7742 (Base) → **+11.47 pp**

- **`menu_items_count` F1 — fine-tuning shows a regression**:
  - With Gemma4 E4B: 0.8636 (FT) vs **0.9189** (Base) → **−5.53 pp**

These results indicate that CORD-v2 fine-tuning strongly specializes the VLM toward financial total extraction but may reduce generalization for item count enumeration. The base model (P8 + Gemma4 E4B) achieves the highest `menu_items_count` F1 of **0.9189** across all nine pipelines, suggesting a precision-recall trade-off induced by domain fine-tuning on a dataset with rich total annotations.

### D. Formatting Fragility in Conversational LLMs
Pipelines utilizing Llama 3.1 8B (P3, P6, P9) all exhibit severe precision drops (0.4923–0.5928), resulting in lower overall F1 scores. Qualitative inspection reveals that Llama 3.1 8B frequently prepends conversational introductory phrases (e.g., *"Here is the extracted receipt data in JSON format:"*) before the JSON block, causing exact-match failures on discrete integer fields such as `menu_items_count` (F1 range: 0.33–0.71 across all Llama configurations). Notably, P9 (Base + Llama) achieves a higher overall F1 (0.7419) than P3 and P6, as the base model's unstructured OCR output may be simpler for Llama to parse compared to the more complex structured outputs of the fine-tuned VLM. This finding underscores the importance of strict instruction-following capabilities in Stage 2 models.

---

## VI. CONCLUSION AND FUTURE WORK

This paper presented an empirical evaluation of two-stage VLM-LLM pipelines for automated receipt extraction on a commodity 12GB GPU, including a controlled ablation study isolating the effect of CORD-v2 domain fine-tuning. Key findings are:

1. **Pipeline P5 (`Qwen3-VL 4B FT` + `Gemma4 E4B`) represents the optimal Pareto deployment**, delivering **F1 = 0.9256** and **2.46s end-to-end latency** by fitting within 12GB VRAM and avoiding sequential model reload overhead.
2. **Domain fine-tuning on CORD-v2 provides significant and measurable benefit for `total_price` extraction** (+6.57 to +11.47 percentage points F1 over the identical untuned base architecture), confirming that the accuracy improvement is attributable to training rather than architectural differences.
3. **Fine-tuning introduces a trade-off**: `menu_items_count` F1 decreases by −5.53 pp compared to the base model when paired with Gemma4 E4B, suggesting the fine-tuning dataset emphasizes financial totals at the cost of item count generalization.
4. **Lightweight, efficient LLMs (Gemma4 E4B) are strongly preferable** for Stage 2 in VRAM-constrained deployments, both for latency and for instruction-following quality compared to Llama 3.1 8B.

Future work will explore implementing the full CORD-v2 field_f1 evaluation protocol across all annotated fields, and investigate single-stage end-to-end multimodal fine-tuning approaches to further consolidate the two-stage pipeline.

---

## REFERENCES

[1] T. Brown et al., "Language Models are Few-Shot Learners," *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 1877–1901, 2020.  
[2] J. Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration," in *Proceedings of the 7th MLSys Conference*, Santa Clara, CA, USA, 2024.  
[3] J. Bai et al., "Qwen2.5-VL Technical Report," *arXiv preprint arXiv:2502.13923*, Feb. 2025.  
[4] X. Huang et al., "LayoutLM: Pre-training of Text and Layout for Document Image Understanding," in *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2020, pp. 1192–1200.  
[5] G. Kim, T. Hong, M. Yim et al., "OCR-free Document Understanding Transformer," in *European Conference on Computer Vision (ECCV)*, Springer, 2022, pp. 498–517.  
[6] E. J. Husom et al., "Sustainable LLM Inference for Edge AI: Multi-Model Evaluation on Commodity Hardware," *ACM Transactions on Internet of Things*, vol. 6, no. 1, pp. 1–24, 2025.  
[7] Y. Song et al., "PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU," in *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 2023, pp. 1–16.  
[8] P. Liang et al., "Holistic Evaluation of Language Models," *Transactions on Machine Learning Research (TMLR)*, 2023.  
[9] Y. Chang et al., "A Survey on Evaluation of Large Language Models," *ACM Transactions on Intelligent Systems and Technology*, vol. 15, no. 3, pp. 1–39, 2024.  
[10] W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," in *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 2023, pp. 611–626.  
[11] S. Park, S. Shin, B. Lee et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing," in *NeurIPS Workshop on Document Intelligence*, 2019.  
[12] Gemma Team, "Gemma 3 Technical Report," *arXiv preprint arXiv:2503.19786*, Mar. 2025.  
[13] Meta AI, "The Llama 3 Herd of Models," *arXiv preprint arXiv:2407.21783*, Jul. 2024.  
[14] T. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs," *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, pp. 10088–10115, 2023.  
[15] Z. Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers," in *International Conference on Learning Representations (ICLR)*, 2023.  
[16] J. Liu et al., "OmniDocBench: Benchmarking Diverse PDF Document Parsing with Comprehensive Annotations," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2025.  
[17] Qwen Team, "Qwen2.5 Technical Report," *arXiv preprint arXiv:2412.15115*, Dec. 2024.  
