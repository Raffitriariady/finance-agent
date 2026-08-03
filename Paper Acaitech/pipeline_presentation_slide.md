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

    subgraph STAGE1["👁️ TAHAP 1: Visual Text Extraction"]
        VLM_CHOICE{"Pilihan VLM Model"}:::vlm
        VLM_A["Qwen2.5-VL 7B\n(Generic Zero-Shot)"]:::vlm
        VLM_B["Qwen3-VL 4B GGUF\n(Fine-Tuned CORD-v2)"]:::vlm
        RAW_TEXT["Teks Mentah Hasil OCR\n(Unstructured String)"]:::vlm
    end

    subgraph STAGE2["📝 TAHAP 2: JSON Structuring & Categorization"]
        LLM_CHOICE{"Pilihan Text LLM"}:::textllm
        LLM_QWEN["Qwen2.5 14B\n(Alibaba)"]:::textllm
        LLM_GEMMA["Gemma 4B\n(Google)"]:::textllm
        LLM_LLAMA["Llama 3.1 8B\n(Meta)"]:::textllm
        JSON_OUT["JSON Terstruktur\n{'total_price', 'menu_items_count'}"]:::output
    end

    subgraph HARDWARE["⚡ HW & Serving Infrastructure (NVIDIA RTX 4070 Ti 12GB)"]
        OLLAMA["Ollama Local Serving Engine (GGUF 4-Bit)"]:::eval
    end

    subgraph METRICS["📈 Benchmark Evaluation Engine"]
        ACC["Metrik Akurasi:\nPrecision, Recall, F1-Score"]:::eval
        SPEED["Metrik Kecepatan:\nVision TTFT, Decoding TPS, Total Latency"]:::eval
    end

    %% Connections
    CORD --> VLM_CHOICE
    VLM_CHOICE --> VLM_A
    VLM_CHOICE --> VLM_B
    VLM_A --> RAW_TEXT
    VLM_B --> RAW_TEXT
    RAW_TEXT --> LLM_CHOICE
    LLM_CHOICE --> LLM_QWEN
    LLM_CHOICE --> LLM_GEMMA
    LLM_CHOICE --> LLM_LLAMA
    LLM_QWEN --> JSON_OUT
    LLM_GEMMA --> JSON_OUT
    LLM_LLAMA --> JSON_OUT

    JSON_OUT --> ACC
    RAW_TEXT --> SPEED
    OLLAMA -.-> STAGE1
    OLLAMA -.-> STAGE2
```

---

## 🎙️ 3. Poin Bicara (Talking Points) untuk Presentasi Dosen

Saat mempresentasikan diagram di atas ke dosen/tim, kamu bisa menyampaikan 4 poin ringkas ini:

1. **Pendekatan Pipeline 2-Tahap (Two-Stage Pipeline):**
   - **Tahap 1 (Vision):** Fokus penuh membaca piksel visual resi menjadi teks mentah (*OCR visual decoding*).
   - **Tahap 2 (Text):** Fokus penuh menstrukturkan teks mentah menjadi skema JSON finansial yang valid tanpa kesalahan sintaks.

2. **Diversitas 6 Kombinasi Pipeline (2 VLM × 3 LLM):**
   - **VLM:** Membandingkan VLM Generik 7B (Zero-shot) vs VLM Fine-tuned 4B (CORD-v2).
   - **Text LLM:** Membandingkan 3 keluarga model terkemuka (Alibaba Qwen 14B, Google Gemma 4B, Meta Llama 8B).

3. **Infrastruktur Inferensi Lokal:**
   - Seluruh model berjalan 100% lokal via engine **Ollama (Kuantisasi GGUF 4-bit)** di **NVIDIA RTX 4070 Ti 12GB VRAM** tanpa tergantung cloud API.

4. **Temuan Kunci (Best Pipeline P5):**
   - Kombinasi **`Qwen3-VL 4B FT` + `Gemma 4B`** berhasil meraih **F1-Score Akurasi 92.56%** (dengan akurasi nominal `total_price` **98.40%**) dan **Latensi Tercepat 2.46 detik / resi** karena muat 100% di VRAM tanpa *GPU memory swapping*.
