# 🖼️ Arsitektur Sistem & Metodologi Pipeline VLM-LLM
**Paper ICAITech 2026 Presentation Slide**  
*Penulis: Muhammad Raffi Tri Ariady (Universitas Sriwijaya)*

---

## 🎨 1. Diagram Visual Arsitektur Pipeline (Gambar High-Res)

![Diagram Arsitektur System Pipeline VLM-LLM](file:///C:/Users/raffi/.gemini/antigravity-ide/brain/c8eb5a1f-3a76-4dcf-972d-ab66b2d12798/vlm_llm_pipeline_architecture_1785758776949.png)

---

## 📊 2. Diagram Alir Mermaid (Untuk Overleaf / Paper / Slide)

```mermaid
flowchart TD
    %% Styling
    classDef input fill:#1f2937,stroke:#3b82f6,stroke-width:2px,color:#fff
    classDef vlm fill:#1e1b4b,stroke:#6366f1,stroke-width:2px,color:#fff
    classDef textllm fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#fff
    classDef output fill:#4c1d95,stroke:#a855f7,stroke-width:2px,color:#fff
    classDef eval fill:#312e81,stroke:#ec4899,stroke-width:2px,color:#fff

    subgraph DATASET["📁 Dataset Input"]
        CORD["Resi CORD-v2 Test Set\n(Image 1200px)"]:::input
    end

    subgraph STAGE1["👁️ TAHAP 1: Visual Extraction"]
        VLM_CHOICE{"Pilihan VLM Model (3 Variants)"}:::vlm
        VLM_A["Qwen2.5-VL 7B\n(Generic Zero-Shot)"]:::vlm
        VLM_B["Qwen3-VL 4B FT\n(Fine-Tuned CORD-v2)"]:::vlm
        VLM_C["Qwen3-VL 4B Base\n(Ablation Baseline - Untuned)"]:::vlm
        STAGE1_OUT["Hasil Ekstraksi Tahap 1\n(Raw Text / JSON Attempt)"]:::vlm
    end

    subgraph STAGE2["📝 TAHAP 2: Structuring & Validation"]
        LLM_CHOICE{"Pilihan Text LLM (3 Families)"}:::textllm
        LLM_QWEN["Qwen2.5 14B\n(Alibaba)"]:::textllm
        LLM_GEMMA["Gemma4 E4B\n(Google MatFormer)"]:::textllm
        LLM_LLAMA["Llama 3.1 8B\n(Meta)"]:::textllm
        JSON_OUT["Validated JSON Output\n{'total_price', 'menu_items_count'}"]:::output
    end

    subgraph HARDWARE["⚡ HW & Serving Infrastructure (NVIDIA RTX 4070 Ti 12GB)"]
        OLLAMA["Ollama Local Serving Engine (GGUF 4-Bit / f16 Vision)"]:::eval
    end

    subgraph METRICS["📈 Benchmark Evaluation Engine (9 Pipelines)"]
        ACC["Metrik Akurasi:\nPrecision, Recall, F1-Score"]:::eval
        SPEED["Metrik Kecepatan:\nVision TTFT, Decoding TPS, Total Latency"]:::eval
        ABLATION["Ablation Analysis:\nFT vs Base Delta (+8.87 pp total_price)"]:::eval
    end

    %% Connections
    CORD --> VLM_CHOICE
    VLM_CHOICE --> VLM_A
    VLM_CHOICE --> VLM_B
    VLM_CHOICE --> VLM_C
    VLM_A --> STAGE1_OUT
    VLM_B --> STAGE1_OUT
    VLM_C --> STAGE1_OUT
    STAGE1_OUT --> LLM_CHOICE
    LLM_CHOICE --> LLM_QWEN
    LLM_CHOICE --> LLM_GEMMA
    LLM_CHOICE --> LLM_LLAMA
    LLM_QWEN --> JSON_OUT
    LLM_GEMMA --> JSON_OUT
    LLM_LLAMA --> JSON_OUT

    JSON_OUT --> ACC
    STAGE1_OUT --> SPEED
    ACC --> ABLATION
    OLLAMA -.-> STAGE1
    OLLAMA -.-> STAGE2
```

---

## 🎙️ 3. Poin Bicara (Talking Points) untuk Presentasi Dosen

Saat mempresentasikan slide ini ke dosen/tim, kamu bisa menyampaikan 5 poin utama berdasarkan hasil 9 pipeline & ablation study:

1. **Arsitektur Pipeline 2-Tahap (Two-Stage Pipeline):**
   - **Tahap 1 (Vision):** Mengekstrak visual resi menjadi teks mentah (VLM generic) atau draf JSON awal (VLM fine-tuned / base).
   - **Tahap 2 (Text LLM):** Melakukan validasi, pengkategorian, dan normalisasi skema JSON tanpa bergantung pada cloud API.

2. **Perluasan Eksperimen menjadi 9 Pipeline (3 VLM × 3 LLM):**
   - **VLM:** Generik 7B (Qwen2.5-VL), Fine-Tuned 4B (Qwen3-VL CORD-v2), dan Untuned Base 4B (Qwen3-VL Base).
   - **Text LLM:** Qwen2.5 14B (Alibaba), Gemma4 E4B (Google MatFormer architecture), dan Llama 3.1 8B (Meta).

3. **Studi Ablation Terkontrol (Ablation Study):**
   - Mengisolasi efek murni dari fine-tuning pada arsitektur & kuantisasi yang identik.
   - **Hasil:** Fine-tuning terbukti meningkatkan akurasi `total_price` secara signifikan (hingga **+8.87% F1**), namun menghasilkan sedikit penurunan (**-5.53% F1**) pada `menu_items_count` karena fokus dataset CORD-v2 pada total transaksi.

4. **Infrastruktur Inferensi Lokal & Analisis Latency (3 Tiers):**
   - Seluruh model berjalan lokal via **Ollama (GGUF 4-bit / f16 vision)** pada **NVIDIA RTX 4070 Ti 12GB VRAM**.
   - Latensi terbagi menjadi 3 Tier: **Tier 1 (>11s)** akibat full model reload overhead, **Tier 2 (3-5s)** akibat partial context switching, dan **Tier 3 (<3s)** zero reload overhead.

5. **Pareto-Optimal Best Pipeline (Pipeline P5):**
   - Kombinasi **`Qwen3-VL 4B FT` + `Gemma4 E4B`** menjadi pilihan Pareto-Optimal terbaik dengan **Overall F1 = 92.56%** (dengan `total_price` F1 **98.40%**) dan latensi super cepat **2.46 detik / resi** karena kedua model muat bersamaan di VRAM 12GB.
