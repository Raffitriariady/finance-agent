# Revisi Paper ICAITech — Introduction, Related Work, Restrukturisasi Prosa, Referensi Final

Semua bagian di bawah sudah siap copy-paste ke draft final. Nomor sitasi sudah disesuaikan mengikuti penghapusan referensi QLoRA [14] dan penambahan 2 referensi baru. **Baca dulu bagian "Peta Perubahan Nomor Sitasi" di paling bawah** sebelum menempel — ada 2 titik di bagian lain draft (di luar Introduction & Related Work) yang perlu disesuaikan manual.

---

## I. INTRODUCTION (revisi)

The rapid advancement of large language models (LLMs) has reshaped natural language processing tasks [1], and 4-bit quantization formats—including GGUF, AWQ [2], and GPTQ [14]—have substantially reduced the memory footprint required to run them, enabling high-quality inference on consumer-grade GPUs without dependence on cloud APIs. In parallel, vision-language models (VLMs) such as Qwen2.5-VL [3] have extended this capability to multimodal inputs, allowing document images to be processed directly rather than through a separate OCR step.

Automated financial document processing—specifically, structured information extraction from receipts—stands to benefit substantially from this shift, but also exposes its practical limits. Financial documents are sensitive by nature: routing raw transaction images or extracted totals through a third-party API is frequently unacceptable for personal finance tools or enterprise expense systems operating under data-privacy constraints, which makes local, on-device inference a requirement rather than a preference. Local deployment, however, introduces a distinct engineering problem. A VLM and a text LLM may each fit comfortably within a consumer GPU's VRAM individually, yet together exceed its capacity once combined into a pipeline—forcing sequential model loading and unloading that can dominate end-to-end latency far more than either model's raw decoding speed. Under this constraint, the practical question is not only *which* models to use, but *how* to combine them, and this combinatorial design space remains largely uncharacterized.

Prior work has addressed pieces of this problem in isolation rather than as a whole. Document understanding research has progressed from OCR-dependent architectures [4] to OCR-free transformers such as Donut [5], and further to general-purpose VLMs capable of zero-shot document extraction [3]. Separately, systems research on local LLM serving has quantified reload and memory-bandwidth overheads for individual models on constrained hardware [6], [7]. What remains largely unexamined is the intersection of these two threads: the accuracy and latency behavior of a *two-stage* pipeline—a VLM performing visual extraction followed by a text LLM performing structuring and validation—operating end-to-end within a single consumer GPU's VRAM budget. Recent invoice-extraction benchmarks that do evaluate multimodal LLMs on financial documents test large closed-source models in a single zero-shot pass without an explicit validation stage [17], leaving open whether a compact, locally-served two-stage architecture is competitive, and—more fundamentally—whether the added second stage is actually justified by measurable accuracy gains over a single-stage fine-tuned VLM.

This study addresses that gap directly by asking three questions: how much of a two-stage pipeline's accuracy is attributable specifically to domain fine-tuning of the VLM, isolated from architecture or Stage 2 choice (RQ1); which VLM-LLM combination offers the best accuracy-latency trade-off once VRAM constraints are taken into account (RQ2); and whether the two-stage design measurably outperforms the single-stage fine-tuned VLM it builds on (RQ3). Formally:

- **RQ1:** To what extent does domain fine-tuning on CORD-v2 improve receipt extraction accuracy compared to an identical untuned base model on commodity hardware?
- **RQ2:** Which VLM-LLM pipeline configuration achieves the optimal trade-off between extraction accuracy and inference speed on a VRAM-constrained 12GB consumer GPU?
- **RQ3:** To what extent does the two-stage VLM-LLM pipeline outperform the single-stage fine-tuned VLM baseline in structured receipt field extraction on the CORD-v2 benchmark?

We answer these questions through a controlled empirical study of nine VLM-LLM pipeline configurations, built from three VLM variants—a generic zero-shot model, a CORD-v2 domain-fine-tuned model, and an untuned base counterpart sharing the fine-tuned model's exact architecture—each paired with three text LLMs drawn from different model families, all evaluated on a single 12GB consumer GPU. Two design choices distinguish this study from prior benchmarks. First, the base-versus-fine-tuned pairing functions as a controlled ablation that isolates the training effect from architecture, directly answering RQ1. Second, every pipeline is evaluated for both extraction accuracy and end-to-end latency—including model reload overhead—rather than accuracy in isolation, since under a fixed VRAM budget the two are inseparable in practice.

Our contributions are threefold. First, we provide an empirical accuracy-latency characterization of nine two-stage VLM-LLM pipelines under a shared 12GB VRAM budget, identifying which configurations achieve favorable trade-offs and the mechanism behind them (RQ2). Second, we present a controlled ablation quantifying the accuracy effect of CORD-v2 fine-tuning independent of architecture, revealing a consistent trade-off between financial-total accuracy and item-count generalization (RQ1). Third, we compare the two-stage pipeline directly against the published single-stage fine-tuned VLM baseline, establishing the conditions under which the added structuring stage is justified (RQ3).

---

## II. RELATED WORK (revisi & diperluas)

### A. Vision-Language Models for Document Understanding

Document image understanding has evolved through three broad generations. Early approaches such as LayoutLM [4] combined text, visual features, and spatial layout, but remained dependent on an external OCR engine as a preprocessing step—inheriting any recognition errors the OCR stage introduced and adding a second point of failure before extraction even began. Donut [5] removed this dependency by mapping document images directly to structured text output in a single end-to-end transformer, demonstrating that OCR-free extraction could match or exceed OCR-dependent pipelines while simplifying the overall system. The current generation, exemplified by general-purpose VLMs such as Qwen2.5-VL [3], extends this OCR-free capability with broader visual and instruction-following competence, achieving strong zero-shot performance across diverse document types without task-specific training.

None of these three generations, however, incorporates an explicit downstream validation step. LayoutLM and Donut are typically evaluated as standalone extractors, and general-purpose VLMs like Qwen2.5-VL are usually assessed on their raw zero-shot output. This leaves open a practical question directly relevant to deployment: whether passing a VLM's output through a second, lighter-weight text model for structuring and validation—rather than trusting the VLM's raw output directly—improves reliability enough to justify the added latency. This study treats that question empirically rather than assuming either answer, evaluating both a generic zero-shot VLM and a domain-fine-tuned VLM as Stage 1 components feeding into a common Stage 2 structuring model.

### B. Local LLM Quantization and Inference on Commodity Hardware

Serving LLMs locally is fundamentally constrained by GPU VRAM capacity, and a substantial body of work addresses this at the level of a single model. Post-training quantization methods—AWQ [2], GPTQ [14], and the GGUF format used throughout this study—compress model weights to 4-bit precision with limited accuracy loss, allowing models that would otherwise require data-center GPUs to run on consumer hardware. At the serving-engine level, memory management techniques such as PagedAttention [10] reduce memory fragmentation during generation, while architectures such as PowerInfer [7] exploit activation sparsity to accelerate inference on consumer-grade GPUs by offloading "cold" neurons to CPU memory. Husom et al. [6] benchmarked quantized LLMs on edge hardware directly, establishing that inference latency on constrained devices is governed as much by memory bandwidth and model-loading overhead as by raw compute throughput.

This body of work, however, characterizes the deployment behavior of a *single* model at a time. None of it addresses what happens when two models—a VLM and a text LLM—must share a single GPU's VRAM budget sequentially, as is required for any two-stage document-extraction pipeline running locally. The reload overhead that Husom et al. [6] observe within a single model's inference loop becomes, in a two-stage setting, a question of whether the *combined* footprint of both models fits in VRAM simultaneously—a qualitatively different constraint with its own latency profile, which this study characterizes directly (Section V.A).

### C. Receipt and Financial Document Information Extraction

Receipt extraction presents challenges distinct from general document understanding: thermal-paper degradation, non-standardized layouts, and highly variable fonts across merchants. The Consolidated Receipt Dataset (CORD-v2) [11] has become a primary benchmark for post-OCR and, more recently, VLM-based receipt parsing; its annotation schema does not capture merchant identity as a structured field, and ground truth is limited to itemized menu entries and financial totals. The standard CORD-v2 evaluation protocol uses field-level F1 across all annotated fields together with normalized Tree Edit Distance (nTED) [5], [11]; due to scope constraints, this study evaluates two representative structured fields (`total_price` and `menu_items_count`) as a targeted subset rather than the full field set. As an external reference point, the fine-tuned VLM used in this study reports a single-stage field_f1 of 0.8737 on the same CORD-v2 test split in its published model card—the baseline against which RQ3 is evaluated.

Beyond CORD-v2 itself, recent work has begun evaluating multimodal LLMs on financial documents more broadly. Berghaus et al. [17] benchmark eight multimodal LLMs from three closed-source and open-source model families on invoice processing, comparing direct image-based extraction against a markdown-mediated parsing strategy, and find that native image processing generally outperforms structured intermediate representations. This benchmark, however, evaluates each model in a single zero-shot pass and does not test whether a second, dedicated structuring stage improves on that direct output—nor does it consider the VRAM constraints of consumer hardware, since the evaluated models (GPT-5, Gemini 2.5) are accessed via API. In a related but distinct direction, Perot et al. [18] propose LMDX, a text-LLM-based framework for document information extraction and localization that structures OCR-derived text rather than operating on the image directly. Neither line of work evaluates a controlled comparison between a single-stage VLM and a two-stage VLM+LLM pipeline under a shared, fixed hardware budget with an isolated fine-tuning ablation—the specific combination this study provides.

---

## Restrukturisasi Prosa — Discussion Section

### V. A. Sequential Model Reload Overhead and Latency Tiers (revisi)

*(Ganti versi bullet list dengan paragraf ini — tabel Table II tidak berubah)*

The latency results reveal three distinct performance tiers, governed less by any individual model's raw speed than by whether the combined Stage 1 and Stage 2 footprint fits within the GPU's 12GB VRAM budget. In **Tier 1**—comprising P1, P3, P4, and P7—the combined footprint exceeds capacity, so Ollama's single-model residency policy forces a full unload-reload cycle between stages, incurring a 9–13 second penalty that dominates end-to-end latency regardless of either model's individual decoding speed. **Tier 2**, comprising P2 and P6, nominally fits within VRAM but still carries a measurable 3–5 second overhead: P6 shows a Vision TTFT of 2.28s—five times higher than P5 despite sharing the identical VLM—suggesting intermittent context switching or partial VRAM contention during the handoff between models, while P2's 3.83s latency instead reflects the larger 7B VLM's inherently slower decode throughput rather than a reload penalty. Only in **Tier 3**—P5, P8, and P9, each pairing a compact 4B VLM with a lightweight LLM—do both models co-reside in VRAM simultaneously, eliminating the reload penalty outright. The effect is substantial: P5 completes in 2.46 seconds, a 6.18× speedup over P1, while simultaneously achieving higher accuracy (F1 0.9256 vs. 0.9106)—evidence that, under a fixed VRAM budget, model footprint compatibility can matter as much as raw model capability when selecting a deployment configuration.

### V. C. Ablation Study: Isolating the Effect of Fine-Tuning (revisi)

*(Ganti dua bullet cluster di bagian awal dengan dua paragraf ini; paragraf interpretasi setelahnya — "The regression is consistent across all three LLM pairings..." — bisa dipertahankan seperti aslinya karena sudah berbentuk prosa)*

Pipelines P7–P9 share identical base architecture and quantization with P4–P6, differing only in the absence of CORD-v2 fine-tuning, which isolates the pure training effect from architectural differences. On `total_price`, fine-tuning produces a consistent and substantial improvement across every Stage 2 pairing: F1 rises from 0.9017 to 0.9674 (+6.57 pp) with Qwen2.5 14B, from 0.8953 to 0.9840 (+8.87 pp) with Gemma4 E4B, and from 0.7742 to 0.8889 (+11.47 pp) with Llama3.1 8B—the size of the gain scaling inversely with the Stage 2 model's own capacity, consistent with a weaker text LLM benefiting more from receiving cleaner, better-structured Stage 1 output.

The same fine-tuning, however, produces the opposite effect on `menu_items_count`. F1 falls from 0.8571 to 0.8095 (−4.76 pp) with Qwen2.5 14B, from 0.9189 to 0.8636 (−5.53 pp) with Gemma4 E4B, and—most severely—from 0.7097 to 0.3333 (−37.64 pp) with Llama3.1 8B.

*(lanjutkan dengan paragraf asli: "The regression is consistent across all three LLM pairings, confirming it is a property of the VLM rather than Stage 2 model choice...")*

### V. D. Justification for the Two-Stage Architecture (revisi opsional)

*(Versi prosa, kalau mau mengurangi numbered-list; opsional — versi asli juga masih layak dipakai kalau kamu lebih suka bentuk 3 poin eksplisit)*

A natural question arises: if the fine-tuned VLM already outputs structured JSON in a single stage—achieving field_f1 = 0.8737 as reported in its model card—why is a second stage needed at all? Our results provide three converging justifications. Most directly, pipeline P5 achieves a `total_price` F1 of 0.9840, substantially exceeding the single-stage baseline; Stage 2 evidently recovers errors in the VLM's raw JSON output through additional validation and normalization rather than merely passing it through unchanged. The two-stage design also offers modular flexibility that a single-stage system cannot: Stage 2 LLMs can be swapped to adapt to different output schemas or deployment constraints without retraining the VLM. Finally, a second stage is not merely beneficial but necessary for non-fine-tuned VLMs (V1, V3), which produce unstructured text rather than JSON—meaning the two-stage architecture is what allows a single pipeline design to support both generic and fine-tuned VLMs interchangeably.

---

## REFERENSI FINAL (siap tempel, nomor sudah final)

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

*(Referensi [18] LMDX bersifat opsional — bisa dihapus kalau kamu ingin daftar referensi lebih ringkas; [17] Berghaus disarankan tetap dipertahankan karena langsung menjawab kritik novelty dari dospem 1.)*

---

## Peta Perubahan Nomor Sitasi (WAJIB dicek manual di bagian draft yang TIDAK direvisi di file ini)

Bagian Introduction dan Related Work di atas SUDAH pakai nomor baru. Tapi ada 1 titik lagi di **Section III (Methodology)**, bagian C, yang masih pakai nomor lama dan perlu kamu ganti manual:

| Lokasi di draft asli | Teks asli | Ganti jadi |
|---|---|---|
| III.C, Model Specifications | `Qwen2.5 14B [17]` | `Qwen2.5 14B [16]` |

Semua sitasi lain di luar Introduction & Related Work (III.A, III.B, III.D, III.E, IV, V.B, V.E, VI) sudah dicek dan **tidak menyitir nomor 14, 15, 16, atau 17 versi lama** — jadi tidak perlu diubah.

**Ringkasan pemetaan nomor lama → baru:**
| Lama | Baru | Keterangan |
|---|---|---|
| [1]–[13] | tidak berubah | — |
| [14] QLoRA | **dihapus total** | Dettmers et al. — sudah dihapus sesuai keputusanmu |
| [15] GPTQ | → **[14]** | — |
| [16] OmniDocBench | → **[15]** | — |
| [17] Qwen2.5 Technical Report | → **[16]** | — |
| *(baru)* | **[17]** | Berghaus et al. 2025 |
| *(baru, opsional)* | **[18]** | Perot et al. LMDX 2024 |

---

## Belum disentuh di file ini (kalau mau dilanjutkan sesi berikutnya)
- Abstract — tidak direvisi (tidak ditandai bermasalah)
- III. Methodology — hanya perlu 1 perubahan nomor sitasi di atas, teks lain tidak diubah
- IV. Experimental Results (Table I, II, dan teks A/B) — tidak diubah, sudah dalam bentuk tabel + prosa yang wajar
- VI. Conclusion — masih bentuk numbered list; ini konvensional untuk conclusion IEEE, tapi bisa direvisi ke prosa juga kalau kamu mau lebih konsisten dengan bagian lain
