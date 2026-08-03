# Performance and Accuracy Analysis of Quantized Vision-Language and Language Model Pipelines for Automated Receipt Extraction on Commodity Hardware

**Muhammad Raffi Tri Ariady**  
*Department of Informatics, Faculty of Computer Science, Universitas Sriwijaya, Palembang, Indonesia*  

---

## ABSTRACT

The availability of 4-bit quantized open-weight large language models (LLMs) in GGUF format has made high-quality local inference feasible on consumer-grade GPUs without cloud API dependency. However, limited research has evaluated multi-model pipelines combining vision-language models (VLMs) and text language models for structured document understanding tasks on commodity hardware. This paper presents a performance and accuracy analysis of a two-stage VLM-LLM pipeline for automated receipt information extraction. In the first stage, a VLM processes receipt images to extract raw textual content; in the second stage, a text LLM categorizes and structures the output into a machine-readable JSON format. We evaluate two VLM variants—a generic zero-shot model (Qwen2.5-VL 7B) and a domain-fine-tuned model (Qwen3-VL 4B trained on CORD-v2)—each paired with three text LLMs from distinct model families (Qwen2.5 14B, Gemma 4B, and Llama3.1 8B), resulting in six pipeline configurations evaluated on an NVIDIA RTX 4070 Ti GPU (12GB VRAM). Using the CORD-v2 benchmark dataset of Indonesian receipt images, we measure inference speed (time to first token, tokens per second, total latency) and extraction accuracy (precision, recall, F1-score). Our results reveal that pairing a domain-fine-tuned 4B VLM with a lightweight 4B LLM (Gemma) achieves the optimal Pareto-balance, attaining the highest overall accuracy (F1 = 0.9256) and the fastest end-to-end throughput (2.46 seconds per receipt) by avoiding GPU VRAM swapping overhead.

**Keywords:** *vision-language model, receipt extraction, local inference, commodity hardware, quantized LLM, CORD-v2, document understanding*

---

## I. INTRODUCTION

The rapid advancement of large language models (LLMs) has transformed numerous natural language processing tasks, from text generation to complex reasoning [1]. The development of efficient quantization techniques—including 4-bit formats such as GGUF (used by llama.cpp-based runtimes) and AWQ [2]—has substantially reduced the memory requirements of large models, enabling high-quality inference on consumer-grade graphics processing units (GPUs) without reliance on cloud-based API services. Concurrently, the emergence of vision-language models (VLMs) such as Qwen2.5-VL [3] has extended LLM capabilities to multimodal inputs, allowing direct processing of document images alongside text prompts.

Document understanding—the automated extraction of structured information from document images—represents a particularly compelling application for these models. Traditional approaches rely on multi-step pipelines involving optical character recognition (OCR) engines followed by rule-based or template-matching post-processing [4]. While effective for standardized documents, these approaches struggle with the diverse layouts, varying print quality, and informal formatting commonly found in real-world receipts. Recent OCR-free approaches, exemplified by the Document Understanding Transformer (Donut) [5], have demonstrated that end-to-end transformer architectures can directly map document images to structured outputs without explicit OCR stages.

Despite these advances, a critical gap remains in the literature. While several studies have benchmarked LLM inference performance on edge devices and commodity hardware [6][7], and others have evaluated VLMs for document understanding tasks [8], few have investigated the combined performance characteristics of *multi-model pipelines* where a VLM and a text LLM operate in sequence on consumer-grade hardware. This is particularly relevant for financial document processing, where data sensitivity necessitates local inference without cloud API dependencies, and where both extraction accuracy and processing speed are critical for practical deployment [9].

In this paper, we address this gap by evaluating a two-stage VLM-LLM pipeline for automated receipt information extraction on a single NVIDIA RTX 4070 Ti GPU. Our pipeline employs a vision-language model in the first stage to extract raw textual content from receipt images, followed by a text language model in the second stage that categorizes and structures the extracted data into a standardized JSON format. We compare two VLM variants—a generic zero-shot model and a domain-fine-tuned model trained on receipt data—paired with three text LLMs from different model families. All models are served locally using quantized GGUF formats via Ollama, without any cloud API involvement.

Our contributions are threefold:
1. We provide empirical measurements of inference speed (Vision TTFT, decoding TPS, total latency) for **six VLM-LLM pipeline configurations** across three distinct LLM families on a single consumer GPU (12GB VRAM).
2. We quantify the accuracy trade-off between a generic zero-shot VLM and a domain-fine-tuned VLM for receipt extraction using the CORD-v2 benchmark dataset [11], reporting precision, recall, and per-field F1-scores.
3. We identify the Pareto-optimal pipeline configuration (`Qwen3-VL 4B FT` + `Gemma 4B`) that satisfies both high accuracy (F1 = 0.9256) and real-time execution (< 2.5 seconds per receipt) thresholds without GPU memory swapping.

---

## II. RELATED WORK

### A. Vision-Language Models for Document Understanding
Document Image Understanding (DIU) has evolved from traditional pipelines relying on standalone OCR engines combined with rule-based heuristics [4] to deep multimodal architectures. LayoutLM [4] pioneered the integration of text, visual features, and spatial bounding boxes in pre-trained models. However, LayoutLM requires external OCR preprocessing, inheriting errors from OCR engines. Donut [5] introduced an OCR-free end-to-end transformer architecture, directly generating structured text from visual tokens. More recently, generic vision-language models such as Qwen2.5-VL [3] have set state-of-the-art benchmarks across diverse visual document tasks. In this work, we evaluate whether zero-shot generic VLMs or specialized domain-fine-tuned VLMs provide better input representation for secondary structuring models.

### B. Local LLM Quantization and Inference on Commodity Hardware
Serving LLMs locally on consumer-grade hardware is constrained by GPU VRAM capacity. Post-training quantization techniques, notably 4-bit Activation-aware Weight Quantization (AWQ) [2] and GGUF format served via llama.cpp/Ollama [7], compress 7B–14B parameter models to fit within 4GB–9GB VRAM allocations. PowerInfer [7] and vLLM [10] demonstrate optimized PagedAttention memory management for high-throughput serving. Husom et al. [6] benchmarked multi-model local inference on edge devices, establishing that pipeline latency is heavily governed by memory bandwidth and model swapping overhead. Our study builds upon this foundation by quantifying VRAM swapping penalties in a sequential two-stage VLM-LLM architecture on a consumer GPU.

### C. Receipt Information Extraction Benchmarks
Receipt information extraction presents unique challenges due to thermal paper degradation, non-standardized layouts, and diverse fonts. The Consolidated Receipt Dataset (CORD-v2) [11] serves as a standard benchmark for post-OCR parsing evaluation. Standard evaluation protocols on CORD-v2 evaluate itemized menu lists and total financial transactions. Following established benchmarks, our evaluation isolates structured financial fields (`total_price` and `menu_items_count`) to rigorously test model extraction fidelity.

---

## III. SYSTEM ARCHITECTURE AND METHODOLOGY

### A. Pipeline Architecture
The proposed system employs a two-stage sequential architecture:
1. **Stage 1 (Visual Text Extraction):** A visual receipt image $I$ is passed to the VLM ($M_{vlm}$). The VLM decodes the image and outputs an un-structured raw text string $T_{raw} = M_{vlm}(I)$ containing all recognizable textual tokens.
2. **Stage 2 (JSON Structuring & Categorization):** $T_{raw}$ is formatted into a strict prompt and passed to the text LLM ($M_{text}$). $M_{text}$ parses the raw text into a validated JSON schema:
   $$J_{out} = M_{text}(T_{raw}) = \{\text{"total\_price": } S_{price}, \text{"menu\_items\_count": } N_{items}\}$$

```
  [Receipt Image] ──► [Stage 1: VLM] ──► (Raw Text) ──► [Stage 2: Text LLM] ──► [JSON Output]
```

### B. Pipeline Configurations
We evaluate **six distinct pipeline configurations** formed by combining 2 VLM variants and 3 Text LLM families:

| Pipeline ID | Stage 1 VLM Model | Stage 2 Text LLM Model | Model Family Combination |
|---|---|---|---|
| **P1** | Qwen2.5-VL 7B (Generic Zero-Shot) | Qwen2.5 14B | Alibaba + Alibaba (High Capacity) |
| **P2** | Qwen2.5-VL 7B (Generic Zero-Shot) | Gemma 4B | Alibaba + Google (Hybrid Fast) |
| **P3** | Qwen2.5-VL 7B (Generic Zero-Shot) | Llama 3.1 8B | Alibaba + Meta (Hybrid Medium) |
| **P4** | Qwen3-VL 4B (CORD-v2 Fine-Tuned) | Qwen2.5 14B | Domain FT + Alibaba |
| **P5** | Qwen3-VL 4B (CORD-v2 Fine-Tuned) | Gemma 4B | Domain FT + Google (Lightweight) |
| **P6** | Qwen3-VL 4B (CORD-v2 Fine-Tuned) | Llama 3.1 8B | Domain FT + Meta |

### C. Experimental Setup and Hardware
All evaluations were executed on a dedicated commodity GPU workstation:
- **GPU:** NVIDIA GeForce RTX 4070 Ti (12GB GDDR6X VRAM, 7680 CUDA cores)
- **CPU & RAM:** Intel Core i9-12900K, 32GB DDR5 RAM
- **Serving Runtime:** Ollama local serving engine (GGUF 4-bit quantization)
- **Dataset:** CORD-v2 test split ($N = 100$ receipt images for accuracy evaluation; $N = 20$ subset with 3x repetitions and 3x automated warmup passes for speed evaluation).

### D. Evaluation Metrics
Extraction accuracy is measured using normalized Precision ($P$), Recall ($R$), and F1-score ($F_1$) calculated per field and overall:
$$P = \frac{TP}{TP + FP}, \quad R = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$
where exact string match after alphanumeric normalization defines a True Positive ($TP$).

Inference speed is measured via:
- **Vision TTFT ($s$):** Time to First Token during visual encoding.
- **Decoding Throughput (tok/s):** Tokens Per Second generated during output decoding.
- **Total Latency ($s$):** End-to-end execution time for both stages combined ($t_{VLM} + t_{LLM}$).

---

## IV. EXPERIMENTAL RESULTS

### A. Extraction Accuracy Analysis

Table I summarizes the extraction accuracy across all six evaluated pipelines on the 100 test receipt images from CORD-v2.

**TABLE I: ACCURACY BENCHMARK ON CORD-v2 DATASET (N = 100)**

| # | Pipeline (VLM + Text LLM) | Overall F1 | Overall Prec | Overall Rec | Total Price F1 | Items Count F1 |
|---|---------------------------|------------|--------------|-------------|----------------|----------------|
| P1 | `Qwen2.5-VL 7B` + `Qwen2.5 14B` | 0.9106 | 0.8402 | 0.9939 | 0.9266 | **0.8950** |
| P2 | `Qwen2.5-VL 7B` + `Gemma 4B` | 0.8889 | 0.8000 | 1.0000 | 0.8889 | 0.8889 |
| P3 | `Qwen2.5-VL 7B` + `Llama3.1 8B` | 0.6598 | 0.4923 | 1.0000 | 0.8554 | 0.4000 |
| P4 | `Qwen3-VL 4B FT` + `Qwen2.5 14B` | 0.8920 | 0.8051 | 1.0000 | 0.9674 | 0.8095 |
| **P5** | **`Qwen3-VL 4B FT` + `Gemma 4B`** | **0.9256** | **0.8615** | **1.0000** | **0.9840** | 0.8636 |
| P6 | `Qwen3-VL 4B FT` + `Llama3.1 8B` | 0.6598 | 0.4948 | 0.9897 | 0.8889 | 0.3333 |

Pipeline P5 (`Qwen3-VL 4B FT` + `Gemma 4B`) achieved the highest overall accuracy with **F1 = 0.9256**, driven by a near-perfect extraction rate on financial transaction grand totals (**`total_price` F1 = 0.9840**).

### B. Inference Speed and Throughput Analysis

Table II presents the latency and throughput metrics recorded across the 20-image speed test subset (3x repetitions with automated 3x CUDA warmup).

**TABLE II: INFERENCE SPEED AND THROUGHPUT BENCHMARK (NVIDIA RTX 4070 Ti 12GB)**

| # | Pipeline (VLM + Text LLM) | Vision TTFT (s) | Vision TPS (tok/s) | Text LLM TPS (tok/s) | Total Latency (s) |
|---|---------------------------|-----------------|--------------------|----------------------|-------------------|
| P1 | `Qwen2.5-VL 7B` + `Qwen2.5 14B` | 0.83 | 82.49 | 46.48 | 15.21 |
| P2 | `Qwen2.5-VL 7B` + `Gemma 4B` | 0.23 | 81.34 | 89.18 | 3.83 |
| P3 | `Qwen2.5-VL 7B` + `Llama3.1 8B` | 0.85 | 82.38 | 86.08 | 13.90 |
| P4 | `Qwen3-VL 4B FT` + `Qwen2.5 14B` | 0.49 | **116.47** | 46.68 | 12.77 |
| **P5** | **`Qwen3-VL 4B FT` + `Gemma 4B`** | **0.13** | 115.42 | **92.97** | **2.46** |
| P6 | `Qwen3-VL 4B FT` + `Llama3.1 8B` | 2.28 | 91.22 | 66.88 | 4.88 |

---

## V. DISCUSSION

### A. VRAM Swapping vs. Zero-Swapping Pareto Optimality
The empirical results highlight a major performance disparity in total latency: pipelines pairing Stage 2 models of 14B parameter size (P1, P4) or 8B parameter size with large VLM footprints (P3) incurred total latencies between **12.77s and 15.21s**. On a 12GB VRAM GPU, the combined memory footprint of a 7B/4B VLM and a 14B LLM exceeds VRAM capacity, forcing Ollama to perform GPU VRAM swapping to System RAM between Stage 1 and Stage 2.

Conversely, Pipeline P5 (`Qwen3-VL 4B FT` + `Gemma 4B`) fits entirely within the 12GB VRAM budget. This eliminates memory swapping penalties, executing end-to-end extraction in **2.46 seconds per receipt**—a **6.18x speedup** over Pipeline P1 while simultaneously improving overall F1 accuracy from 0.9106 to 0.9256.

### B. Model Scaling vs. Domain Fine-Tuning
When paired with the high-capacity Qwen2.5 14B model (P1 vs P4), the generic zero-shot Qwen2.5-VL 7B achieved slightly higher F1 accuracy (0.9106 vs 0.8920) than the fine-tuned 4B VLM, supporting the Model Scaling hypothesis. However, when paired with the lightweight Gemma 4B model (P2 vs P5), the domain-fine-tuned VLM (P5) outperformed the generic model (P5 F1 = 0.9256 vs P2 F1 = 0.8889), achieving a `total_price` F1 of **0.9840**. Domain fine-tuning of smaller VLMs produces highly standardized OCR text strings that enable lightweight text LLMs to parse structured fields with maximum precision.

### C. Formatting Fragility in Conversational LLMs
Pipelines utilizing Llama 3.1 8B (P3, P6) suffered a severe drop in overall precision (0.4923 - 0.4948), resulting in low F1-scores (0.6598). Qualitative analysis reveals that Llama 3.1 8B frequently prepends conversational conversational introductory phrases (e.g., *"Here is the extracted receipt data in JSON format:"*) prior to generating JSON blocks. This breaks exact string matching on discrete integer fields such as `menu_items_count` (F1 = 0.33 - 0.40), underscoring the importance of strict instruction-following capabilities in Stage 2 models.

---

## VI. CONCLUSION AND FUTURE WORK

This paper presented an empirical evaluation of two-stage VLM-LLM pipelines for automated receipt extraction on a commodity 12GB GPU. Our findings demonstrate that pipeline performance on consumer hardware is governed by VRAM capacity constraints:
1. **Pipeline P5 (`Qwen3-VL 4B FT` + `Gemma 4B`) represents the optimal Pareto deployment**, delivering **0.9256 F1 accuracy** and **2.46s end-to-end latency** without VRAM swapping.
2. Fine-tuning a smaller 4B VLM on domain data (CORD-v2) yields higher decoding throughput (115.4 tok/s vs 82.5 tok/s) and provides cleaner inputs for lightweight text models.

Future work will explore single-stage end-to-end multimodal fine-tuning and speculative decoding to further accelerate real-time financial document processing on edge devices.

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
