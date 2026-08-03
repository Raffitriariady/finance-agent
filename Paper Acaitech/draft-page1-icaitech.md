# 📄 Draft Halaman Pertama Paper ICAITech 2026

**Format:** IEEE Conference Paper (Bahasa Inggris)
**Penulis:** Muhammad Raffi Tri Ariady
**Afiliasi:** Faculty of Computer Science, Universitas Sriwijaya, Palembang, Indonesia
**Target Submission:** ICAITech 2026 — Deadline 12 Agustus 2026

---

## Opsi Judul Paper

> [!TIP]
> Dosen bilang judul bisa berganti. Berikut 5 opsi dari yang paling deskriptif sampai yang paling ringkas.

| # | Opsi Judul | Karakter |
|---|-----------|----------|
| **A** | Performance and Accuracy Analysis of Quantized Vision-Language and Language Models for Automated Receipt-Based Expense Recording on Commodity Hardware | Paling lengkap/deskriptif, menangkap semua variabel |
| **B** | Evaluating Vision-Language Model Pipelines for Receipt Information Extraction on Consumer-Grade GPUs | Lebih ringkas, fokus pada pipeline VLM dan hardware |
| **C** | Benchmarking Quantized VLM Pipelines for Automated Receipt Parsing on Commodity Hardware | Pendek, tegas, langsung ke inti |
| **D** | A Two-Stage VLM-LLM Pipeline for Receipt Data Extraction: Performance and Accuracy Analysis on Consumer Hardware | Menonjolkan arsitektur 2-tahap |
| **E** | Local LLM Inference for Financial Document Understanding: A Benchmark Study on Consumer GPUs | Sudut pandang "local inference", lebih umum |

---

## Isi Halaman Pertama (Draft)

Halaman pertama paper IEEE conference biasanya terdiri dari:
1. **Judul**
2. **Nama penulis & afiliasi**
3. **Abstract** (~150-200 kata)
4. **Keywords** (4-6 kata kunci)
5. **Awal bagian I. Introduction** (sisa halaman)

---

### ABSTRACT (Draft)

> The availability of 4-bit quantized open-weight large language models (LLMs) in GGUF and AWQ formats has made high-quality local inference feasible on consumer-grade GPUs without cloud API dependency. However, limited research has evaluated multi-model pipelines combining vision-language models (VLMs) and text language models for structured document understanding tasks on commodity hardware. This paper presents a performance and accuracy analysis of a two-stage VLM-LLM pipeline for automated receipt information extraction. In the first stage, a VLM processes receipt images to extract raw textual content; in the second stage, a text LLM categorizes and structures the output into a machine-readable JSON format. We evaluate two VLM variants—a generic zero-shot model (Qwen2.5-VL 7B) and a domain-fine-tuned model (Qwen3-VL 4B trained on CORD-v2)—each paired with three text LLMs from distinct model families (Qwen2.5 14B-Instruct, Gemma3 4B, and Llama3.1 8B), resulting in six pipeline configurations evaluated on an NVIDIA RTX 4070 Ti GPU. Using the CORD-v2 benchmark dataset of Indonesian receipt images, we measure inference speed (tokens per second, time to first token, total latency), resource utilization (VRAM, RAM), and extraction accuracy (precision, recall, F1-score). Our results provide empirical evidence of the speed-accuracy trade-off across pipeline configurations and offer practical deployment guidelines for local LLM-based document processing on consumer hardware.

**Keywords:** *vision-language model, receipt extraction, local inference, commodity hardware, quantized LLM, CORD-v2, document understanding*

---

### I. INTRODUCTION (Draft)

The rapid advancement of large language models (LLMs) has transformed numerous natural language processing tasks, from text generation to complex reasoning [1]. The development of efficient quantization techniques—including 4-bit formats such as GGUF (used by llama.cpp-based runtimes) and AWQ [2]—has substantially reduced the memory requirements of large models, enabling high-quality inference on consumer-grade graphics processing units (GPUs) without reliance on cloud-based API services. Concurrently, the emergence of vision-language models (VLMs) such as Qwen2.5-VL [3] has extended LLM capabilities to multimodal inputs, allowing direct processing of document images alongside text prompts.

Document understanding—the automated extraction of structured information from document images—represents a particularly compelling application for these models. Traditional approaches rely on multi-step pipelines involving optical character recognition (OCR) engines followed by rule-based or template-matching post-processing [4]. While effective for standardized documents, these approaches struggle with the diverse layouts, varying print quality, and informal formatting commonly found in real-world receipts. Recent OCR-free approaches, exemplified by the Document Understanding Transformer (Donut) [5], have demonstrated that end-to-end transformer architectures can directly map document images to structured outputs without explicit OCR stages.

Despite these advances, a critical gap remains in the literature. While several studies have benchmarked LLM inference performance on edge devices and commodity hardware [6][7], and others have evaluated VLMs for document understanding tasks [8], few have investigated the combined performance characteristics of *multi-model pipelines* where a VLM and a text LLM operate in sequence on consumer-grade hardware. This is particularly relevant for financial document processing, where data sensitivity necessitates local inference without cloud API dependencies, and where both extraction accuracy and processing speed are critical for practical deployment [9].

In this paper, we address this gap by evaluating a two-stage VLM-LLM pipeline for automated receipt information extraction on a single NVIDIA RTX 4070 Ti GPU. Our pipeline employs a vision-language model in the first stage to extract raw textual content from receipt images, followed by a text language model in the second stage that categorizes and structures the extracted data into a standardized JSON format. We compare two VLM variants—a generic model and a domain-fine-tuned model trained on receipt data—paired with two text LLMs from different model families. All models are served locally using quantized formats via the vLLM inference engine [10], without any cloud API involvement.

Our contributions are threefold:

1. We provide empirical measurements of inference speed (TPS, TTFT, total latency) and resource utilization (VRAM, RAM) for **six VLM-LLM pipeline configurations** across three distinct LLM families on a consumer GPU.
2. We quantify the accuracy trade-off between a generic zero-shot VLM and a domain-fine-tuned VLM for receipt extraction using the CORD-v2 benchmark dataset [11], reporting precision, recall, and F1-scores per field.
3. We offer practical deployment guidelines identifying the minimum pipeline configuration that satisfies both accuracy (F1 ≥ 0.85) and latency (< 10 seconds per receipt) thresholds for real-world local deployment.

*(Halaman 1 berakhir di sekitar sini — dilanjutkan dengan Section II. Related Work di halaman 2)*

---

## Daftar Referensi Lengkap (Dikumpulkan untuk Paper)

Berikut adalah **referensi yang sudah dikumpulkan dan diverifikasi**, dikelompokkan berdasarkan fungsinya dalam paper:

### Referensi Inti (Wajib Dikutip)

| # | Referensi | Venue | Fungsi dalam Paper |
|---|-----------|-------|-------------------|
| [1] | T. Brown et al., "Language Models are Few-Shot Learners," *NeurIPS*, 2020. | NeurIPS 2020 | Latar belakang kemampuan LLM |
| [2] | J. Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration," *MLSys*, 2024. | MLSys 2024 | Justifikasi kuantisasi 4-bit AWQ pada consumer hardware |
| [3] | J. Bai et al., "Qwen2.5-VL Technical Report," *arXiv:2502.13923*, 2025. | arXiv 2025 | Rujukan model VLM yang dipakai (Qwen2.5-VL 7B) |
| [4] | X. Huang et al., "LayoutLM: Pre-training of Text and Layout for Document Image Understanding," *KDD*, 2020. | KDD 2020 | Baseline pendekatan OCR tradisional + layout |
| [5] | G. Kim, T. Hong, M. Yim et al., "OCR-free Document Understanding Transformer (Donut)," *ECCV*, 2022. | ECCV 2022 | Pendekatan OCR-free + CORD dataset |
| [6] | E. J. Husom et al., "Sustainable LLM Inference for Edge AI: Multi-Model Evaluation on Commodity Hardware," *ACM Trans. Internet of Things*, 2025. | ACM ToIoT 2025 | Blueprint metodologi paling dekat |
| [7] | Y. Song et al., "PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU," *SOSP*, 2023. | SOSP 2023 | Konteks inferensi di GPU konsumer |
| [8] | P. Liang et al., "Holistic Evaluation of Language Models (HELM)," *TMLR*, 2023. | TMLR 2023 | Justifikasi evaluasi gabungan speed + kualitas |
| [9] | Y. Chang et al., "A Survey on Evaluation of Large Language Models," *ACM Trans. Intell. Syst. Technol.*, vol. 15, no. 3, 2024. | ACM TIST 2024 | Peta besar metode evaluasi LLM |
| [10] | W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," *SOSP*, 2023. | SOSP 2023 | Justifikasi vLLM dan definisi metrik TPS/TTFT |
| [11] | S. Park, S. Shin, B. Lee et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing," *Workshop on Document Intelligence at NeurIPS*, 2019. | NeurIPS Workshop 2019 | Dataset benchmark CORD-v2 yang dipakai |

### Referensi Tambahan (Opsional — untuk memperkuat Related Work)

| # | Referensi | Venue | Fungsi |
|---|-----------|-------|--------|
| [12] | A. Gemma Team, "Gemma 3 Technical Report," *arXiv:2503.19786*, 2025. | arXiv 2025 | Rujukan model Gemma3 4B yang dipakai |
| [13] | AI Meta, "The Llama 3 Herd of Models," *arXiv:2407.21783*, 2024. | arXiv 2024 | Rujukan model Llama3.1:8B yang dipakai |
| [14] | T. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs," *NeurIPS*, vol. 36, pp. 10088–10115, 2023. | NeurIPS 2023 | Konteks sejarah kuantisasi model (related work) |
| [15] | Z. Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers," *ICLR*, 2023. | ICLR 2023 | Teknik kuantisasi 4-bit alternatif (related work) |
| [16] | J. Liu et al., "OmniDocBench: Benchmarking Diverse PDF Document Parsing with Comprehensive Annotations," *CVPR*, 2025. | CVPR 2025 | Benchmark document parsing skala besar |
| [17] | Qwen Team, "Qwen2.5 Technical Report," *arXiv:2412.15115*, 2024. | arXiv 2024 | Rujukan model Qwen2.5 14B-Instruct yang dipakai |

---

## Catatan Penulisan & Hasil Eksperimen Resmi

> [!IMPORTANT]
> **Tabel Hasil Eksperimen Resmi (NVIDIA RTX 4070 Ti 12GB - CORD-v2 Dataset, 100 Test Images):**
> 
> ### Tabel 1: Perbandingan Akurasi (Overall & Per-Field)
> | # | Pipeline | Overall F1 | Overall Prec | Overall Rec | Total Price F1 | Items Count F1 |
> |---|----------|------------|--------------|-------------|----------------|----------------|
> | P1 | `Qwen2.5-VL 7B` + `Qwen2.5 14B` | 0.9106 | 0.8402 | 0.9939 | 0.9266 | **0.8950** |
> | P2 | `Qwen2.5-VL 7B` + `Gemma 4B` | 0.8889 | 0.8000 | 1.0000 | 0.8889 | 0.8889 |
> | P3 | `Qwen2.5-VL 7B` + `Llama3.1 8B` | 0.6598 | 0.4923 | 1.0000 | 0.8554 | 0.4000 |
> | P4 | `Qwen3-VL 4B FT` + `Qwen2.5 14B` | 0.8920 | 0.8051 | 1.0000 | 0.9674 | 0.8095 |
> | **P5** | **`Qwen3-VL 4B FT` + `Gemma 4B`** | **0.9256** | **0.8615** | **1.0000** | **0.9840** | 0.8636 |
> | P6 | `Qwen3-VL 4B FT` + `Llama3.1 8B` | 0.6598 | 0.4948 | 0.9897 | 0.8889 | 0.3333 |
> 
> ### Tabel 2: Perbandingan Kecepatan & Throughput
> | # | Pipeline | Vision TTFT | Vision TPS | Text LLM TPS | Total Latency |
> |---|----------|-------------|------------|--------------|---------------|
> | P1 | `Qwen2.5-VL 7B` + `Qwen2.5 14B` | 0.83s | 82.49 tok/s | 46.48 tok/s | 15.21s |
> | P2 | `Qwen2.5-VL 7B` + `Gemma 4B` | 0.23s | 81.34 tok/s | 89.18 tok/s | 3.83s |
> | P3 | `Qwen2.5-VL 7B` + `Llama3.1 8B` | 0.85s | 82.38 tok/s | 86.08 tok/s | 13.90s |
> | P4 | `Qwen3-VL 4B FT` + `Qwen2.5 14B` | 0.49s | **116.47 tok/s** | 46.68 tok/s | 12.77s |
> | **P5** | **`Qwen3-VL 4B FT` + `Gemma 4B`** | **0.13s** | 115.42 tok/s | **92.97 tok/s** | **2.46s** |
> | P6 | `Qwen3-VL 4B FT` + `Llama3.1 8B` | 2.28s | 91.22 tok/s | 66.88 tok/s | 4.88s |

> [!TIP]
> **Key Insight untuk Bab V (Discussion):** 
> 1. Pipeline P5 (`Qwen3-VL 4B FT` + `Gemma 4B`) mencapai **F1 = 98.40%** khusus untuk `total_price` (Grand Total), membuktikan keunggulan fine-tuning VLM 4B pada ekstraksi data finansial spesifik.
> 2. VLM 4B FT memproses decoding gambar 40% lebih cepat (115.4 tok/s vs 82.5 tok/s) dibanding VLM 7B Zero-shot.
> 3. Llama3.1 8B mengalami penurunan Precision tajam pada `menu_items_count` (0.25 - 0.20) karena memproduksi teks penjelasan *conversational* sebelum angka JSON.
