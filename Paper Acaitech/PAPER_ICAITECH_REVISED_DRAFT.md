# Performance and Accuracy Analysis of Quantized Vision-Language and Language Model Pipelines for Automated Receipt Extraction on Commodity Hardware

**[Anonymized for Double-Blind Review]**  
*Department of Computer Science / Informatics*

---

## ABSTRACT

Automated receipt extraction increasingly demands privacy-preserving local inference, yet the accuracy contribution of placing a text large language model (LLM) after a vision-language model (VLM) remains unclear. We present a controlled evaluation of three quantized VLMs on the 100-receipt CORD-v2 test split: generic Qwen2.5-VL 7B, Qwen3-VL 4B fine-tuned on CORD-v2, and its untuned base checkpoint. Each is evaluated directly and with three Stage-2 text LLMs, yielding three single-stage baselines and nine two-stage pipelines served through Ollama on one NVIDIA GeForce RTX 4070 Ti (12GB). All VLMs receive the same strict-JSON Stage-1 prompt, and each single/two-stage comparison reuses identical persisted Stage-1 outputs. Accuracy is measured over `total_price`, `item_names`, and `menu_items_count` using standard information-extraction accounting, where a wrong non-empty scalar prediction contributes both one false positive and one false negative. Overall F1 is the macro-average of the three field-level scores, and uncertainty is estimated with 1000-iteration paired receipt-level bootstrap confidence intervals. The fine-tuned VLM obtains F1 = 0.9284 and improves over its architectural base by 10.16 percentage points (paired 95% CI for the difference: [6.21, 15.11] pp). Generic and base VLMs are statistically indistinguishable under the matched prompt (0.8253 vs. 0.8267; delta CI: [-4.13, 3.61] pp). Stage 2 produces no significant overall gain for the generic or base VLM and significantly reduces accuracy for the fine-tuned VLM: its best two-stage pairing reaches 0.8395, a decrease of 8.89 pp [5.85, 12.32]. Robust JSON extraction further separates formatting from semantics: all Llama-based outputs contain parseable JSON, whereas Gemma4 truncates 19% of P5 responses at the fixed 512-token limit. Within these evaluated models, prompts, fields, dataset, hardware, and runtime, Stage 2 provides no accuracy improvement and can alter already-correct VLM outputs; the results do not establish superiority over conventional OCR or specialized document-understanding systems.

**Keywords:** *vision-language model, receipt extraction, local inference, commodity hardware, quantized LLM, CORD-v2, ablation study, two-stage pipeline, bootstrap confidence interval*

---

## I. INTRODUCTION

The rapid advancement of large language models (LLMs) has reshaped document intelligence and natural language processing tasks [1], prompting widespread interest in rigorous LLM evaluation frameworks [8], [9]. In parallel, post-training 4-bit quantization methods—including GGUF, AWQ [2], and GPTQ [14]—have dramatically reduced the memory footprint required to execute modern foundation models, enabling high-quality inference on consumer-grade GPUs without dependence on costly third-party cloud APIs. Concurrently, vision-language models (VLMs) such as Qwen2.5-VL [3] have integrated visual perception directly with linguistic decoders, allowing complex document images to be ingested end-to-end rather than serialized through detached optical character recognition (OCR) engines.

Automated financial document processing—specifically, structured information extraction from merchant receipts—stands to benefit substantially from this paradigm shift, but simultaneously exposes practical deployment bottlenecks. Financial records and receipts are inherently privacy-sensitive: routing proprietary business receipts or personal transaction images through remote APIs may conflict with organizational data-governance standards, privacy regulations, or user consent, making local, on-premise execution desirable or mandatory. However, local deployment introduces a distinct systems challenge under consumer hardware constraints. While a lightweight VLM and a text LLM may each fit within a 12GB GPU VRAM budget individually, their combined footprint can exceed available physical memory. The serving engine may then evict and reload models, adding latency beyond token generation. Under a fixed hardware ceiling, the primary engineering question is not merely *which* models to select, but *whether* multi-model pipeline architectures provide sufficient accuracy benefits to justify their potential memory and latency overheads relative to standalone vision models.

Prior research has addressed aspects of this problem in isolation. Document understanding literature has progressed from OCR-dependent multi-modal frameworks such as LayoutLM [4] to end-to-end OCR-free transformers like Donut [5], and further to general-purpose VLMs capable of zero-shot document extraction [3]. Separately, systems literature has investigated local LLM serving dynamics, quantifying memory bandwidth limitations and reload penalties on constrained edge devices [6], [7]. What remains largely unexamined is the intersection of these two domains: the accuracy and latency trade-offs of a *two-stage* pipeline—wherein a VLM performs visual feature extraction followed by a text LLM performing schema normalization and validation—operating within a strict 12GB consumer GPU memory envelope, and whether this second stage is warranted compared to standalone VLM execution. Recent invoice benchmarks evaluate closed-source multimodal LLMs accessed via remote cloud APIs in a single zero-shot pass [17], leaving open whether compact, quantized, locally served two-stage architectures are viable and necessary.

This paper addresses that gap through a controlled empirical investigation structured around three research questions:

- **RQ1:** To what extent does domain-specific fine-tuning on CORD-v2 improve receipt extraction accuracy compared to an architecturally identical untuned base model under quantized commodity deployment?
- **RQ2:** Which pipeline configuration achieves the optimal Pareto trade-off between extraction accuracy and end-to-end latency on a VRAM-constrained 12GB consumer GPU?
- **RQ3:** Under what operational conditions does adding a second-stage text LLM improve upon running the vision-language model alone?

We evaluate three VLM variants—a generic zero-shot model (Qwen2.5-VL 7B), a CORD-v2 domain-fine-tuned model (Qwen3-VL 4B), and an untuned base counterpart sharing identical architecture and quantization—both independently and paired with three text LLMs. All VLMs receive the same strict-JSON prompt. Their outputs are generated once, persisted, and reused by the direct parser and all three Stage-2 models, so each architectural comparison differs only by the presence of Stage 2. All configurations are scored on the same three fields with paired receipt-level bootstrap analysis.

Our findings yield three principal contributions:
1. **Controlled Fine-Tuning Ablation (RQ1):** The fine-tuned and base Qwen3-VL checkpoints are evaluated with identical prompts, fields, quantization, and paired receipt samples. Fine-tuning improves overall F1 by 10.16 pp, with a paired 95% CI excluding zero.
2. **Prompt- and Metric-Fair Architecture Comparison (RQ3):** The generic baseline no longer receives a disadvantaged prose prompt, and standard TP/FP/FN accounting is used throughout. Under this controlled setting, no Stage-2 pairing improves overall accuracy over its corresponding VLM.
3. **Separation of Format and Semantic Reliability:** Robust JSON payload extraction and explicit compliance diagnostics show whether an error arises from wrappers or truncation rather than field values. This reveals that Llama's markdown formatting does not cause its score, while P5's end-to-end result is materially affected by 19% length truncation.

---

## II. RELATED WORK

### A. Vision-Language Models for Document Understanding

Document-understanding systems span OCR-dependent and OCR-free designs. LayoutLM [4] and LayoutLMv3 [19], for example, combine OCR-derived text and coordinates with layout or visual features. This modularity makes recognized text and bounding boxes available for inspection or replacement, but recognition and localization errors also become part of the downstream model's input.

OCR-free architectures such as Donut [5] instead map document images directly into structured text sequences using a visual encoder and an autoregressive text decoder. They avoid a separately serialized OCR interface, although their outputs remain dependent on the learned visual representation and decoding process.

General-purpose VLMs, such as Qwen2.5-VL [3] and visual instruction-tuning architectures [20], extend direct image-to-text processing through broad multimodal pre-training and instruction following. Their flexibility motivates the present comparison between direct VLM extraction and VLM output passed to a downstream text model, but does not by itself imply an advantage over OCR-dependent or task-specific document systems.

### B. Local LLM Quantization and Inference on Commodity Hardware

Deploying modern foundation models locally is fundamentally bounded by GPU memory capacity. Weight quantization techniques—including AWQ [2], GPTQ [14], and the GGUF format utilized in this work—compress model parameters to 4-bit precision with minimal degradation in perplexity, enabling models that previously demanded data-center GPUs to operate within consumer hardware budgets. At the runtime serving layer, systems such as PagedAttention [10] mitigate memory fragmentation, while PowerInfer [7] exploits activation sparsity to offload inactive parameters to host RAM. Husom et al. [6] benchmarked quantized models on edge hardware, establishing that memory bandwidth and model-loading latencies often dominate computational throughput. However, prior research primarily characterizes single-model inference loops; the operational behavior of multi-model pipelines that sequentially compete for a fixed VRAM allocation remains largely unexplored.

### C. Receipt and Financial Document Information Extraction

Receipt parsing introduces domain-specific visual degradation: non-standardized layouts, thermal fading, paper wrinkles, and severe font heterogeneity across vendors. Unlike broad document and visual question answering benchmarks such as DocVQA [21] or comprehensive parsing suites like OmniDocBench [15], the Consolidated Receipt Dataset (CORD-v2) [11] serves as an established benchmark for receipt understanding. CORD-v2 focuses on itemized line entries and financial transaction totals. Standard CORD-v2 evaluation protocols compute field-level F1 across all annotated key-value pairs along with normalized Tree Edit Distance (nTED) [5], [11]. In this study, the two-stage evaluation covers three complementary fields: `total_price` (financial precision), `item_names` (lexical item text matching against `gt_parse.menu[*].nm`), and `menu_items_count` (structural line-item cardinality)—directly addressing the itemized content central to CORD-v2 annotations.

Recent benchmarks, such as Berghaus et al. [17], evaluate multimodal LLMs on commercial invoices, finding that native image ingestion outperforms text-mediated pipelines; however, their evaluations evaluate closed-source models (e.g., GPT-4o, Gemini) via remote cloud APIs, disregarding on-device hardware constraints. Similarly, Perot et al. [18] introduce LMDX for document extraction, but rely on serialized OCR text rather than native visual token processing.

### D. Architectural Paradigms: OCR-Based vs. Native VLM Pipelines

Conventional receipt systems commonly combine a dedicated OCR engine such as Tesseract [24] with rules, a schema parser, or a downstream language model, as represented by post-OCR receipt parsing and OCR-mediated document extraction [11], [18]. This decomposition offers practical advantages: OCR text can be audited independently, deterministic parsers can enforce stable business rules, and individual components can be replaced without retraining an end-to-end model. Its limitations depend on the interface supplied downstream. Plain one-dimensional text may omit useful spatial relationships, and recognition errors can propagate to a parser that no longer has access to the image; layout-aware systems partly address this by retaining bounding boxes and visual features [4], [19].

Native VLM and OCR-free architectures retain direct access to image evidence [3], [5] and can generate a requested schema without a separately exposed OCR stage. They may, however, require greater model capacity and provide less component-level traceability than a modular OCR-plus-parser system. The empirical scope of this paper is limited to single-stage VLM and two-stage VLM-LLM configurations. It does not include an OCR-plus-parser, OCR-plus-LLM, or specialized document-understanding baseline, so the study does not claim that the evaluated VLM pipelines outperform those alternatives.

---

## III. SYSTEM ARCHITECTURE AND METHODOLOGY

### A. Pipeline Architecture

The receipt extraction system operates as a sequential two-stage pipeline (Fig. 1):

1. **Stage 1 (Visual Extraction):** An input receipt image $I$ is processed by a VLM ($M_{\text{vlm}}$). All three VLMs receive the same strict-JSON instruction and produce an initial structured candidate $J_{\text{raw}}$. This matched prompt removes output-format asymmetry from the architecture comparison.
2. **Stage 2 (Structuring, Validation, and Normalization):** The persisted Stage-1 output is passed to a text LLM ($M_{\text{text}}$), which maps the candidate into the common evaluation schema:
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

We evaluate three VLM variants across three text LLM architectures, producing nine two-stage pipelines (P1-P9) alongside three single-stage baselines. VLMs V2 and V3 use the same Qwen3-VL 4B architecture, Q4_K_M language-model quantization, and FP16 vision projector; their controlled difference is the CORD-v2 adaptation applied to V2.

**TABLE I: MODEL CONFIGURATIONS**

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

All models are served in GGUF format via the local Ollama runtime:
- **Qwen2.5-VL 7B** [3]: 7B-parameter generic VLM, language decoder quantized to 4-bit GGUF, vision encoder in FP16.
- **Qwen3-VL 4B Fine-Tuned**: 4B-parameter VLM adapted from Qwen3-VL-4B-Instruct using language-tower LoRA (rank 16, alpha 32, dropout 0.05) on the CORD-v2 training split; the vision tower was frozen. The published checkpoint was selected by validation field F1 and converted to a Q4_K_M language model with an FP16 vision projector [25].
- **Qwen3-VL 4B Base**: Untuned base model (`Qwen/Qwen3-VL-4B-Instruct-GGUF`), sharing identical Q4_K_M language and FP16 vision quantization.
- **Qwen2.5 14B** [16]: 14B-parameter dense text LLM quantized to Q4_K_M.
- **Gemma4 E4B** [12]: an elastic-inference text model with approximately 4B effective parameters. Effective parameter count is not treated as a direct measurement of resident VRAM.
- **Llama3.1 8B** [13]: 8B-parameter instruction-tuned text LLM quantized to Q4_K_M.

### D. Experimental Setup and Shared-Output Design

All experiments were executed on an isolated workstation equipped with an NVIDIA GeForce RTX 4070 Ti GPU (12GB GDDR6X VRAM), an Intel Core i9-12900K CPU, and 32GB host RAM under Windows 11 and Ollama's GGUF backend. Accuracy evaluation uses the complete official CORD-v2 test split ($N = 100$). According to the fine-tuned checkpoint's model card [25], adaptation used 800 training receipts, checkpoint selection used the separate 100-receipt validation split, and the 100-receipt test split was evaluated only after selection. Thus the test images used here were excluded from training and model selection.

To isolate the contribution of Stage 2, each VLM processes the 100 test images once and its raw output is persisted. The single-stage evaluator and all three downstream models read the same file, verified by SHA-256 hashes recorded with the results. The generic, fine-tuned, and base files each contain exactly 100 unique image indices and no inference errors. Consequently, within each VLM family, any accuracy difference is attributable to Stage-2 transformation rather than a new vision pass.

### E. Evaluation Metrics and Statistical Significance

Extraction performance is evaluated via Precision ($P$), Recall ($R$), and F1-score ($F_1$):
$$P = \frac{\text{TP}}{\text{TP} + \text{FP}}, \quad R = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

For scalar fields, let $p=\text{norm}(v_{\text{pred}})$ and $g=\text{norm}(v_{\text{gt}})$. An exact non-empty match adds one TP. A wrong non-empty prediction adds one FP for the spurious value and one FN for the unretrieved reference value. A missing prediction with a non-empty reference adds one FN, while a prediction for an unannotated field adds one FP. This standard IE accounting prevents the recall saturation present in the original submission.

`total_price` is canonicalized numerically: currency characters and spaces are removed, Indonesian thousands separators and decimal suffixes are resolved, and equivalent values such as `60.000`, `60,000`, and `60000.00` map to the same decimal representation. `menu_items_count` is parsed as an integer and compared exactly against $|\text{gt\_parse.menu}|$. For `item_names`, strings undergo Unicode NFKC normalization, case folding, and removal of non-alphanumeric characters. Predicted and reference names are then matched exactly as multisets, preserving duplicate menu lines; substring matches receive no credit. Overall F1 is the equal-weight macro-average

$$F_{1,\mathrm{macro}}=\frac{F_{1,\mathrm{total}}+F_{1,\mathrm{names}}+F_{1,\mathrm{count}}}{3}.$$

The same deterministic field extractor is applied to every single- and two-stage response. It recognizes the target keys directly and recursively maps common receipt structures such as `total.total_price`, `menu[*].nm`, `items[*].description`, and explicit or list-derived item counts. The parser first attempts strict whole-response JSON decoding and then extracts the first parseable JSON object from wrappers such as markdown fences. Raw JSON compliance, parseable-payload rate, length truncation, and semantic field scores are reported separately. End-to-end F1 treats an unparseable response as missing predictions; a parseable-only score is reported only as a diagnostic and is not used to rank systems.

For uncertainty, receipt indices are resampled jointly with replacement for $B=1000$ iterations [23]. The same bootstrap samples are applied to paired configurations. We report percentile 95% CIs for each score and, for RQ1/RQ3, directly for paired F1 differences. A difference is treated as statistically supported when its paired interval excludes zero.

### F. Reproducibility Protocol and System Specifications

Table II summarizes the recorded hardware, decoding parameters, and prompts used by the corrected accuracy protocol.

**TABLE II: EXPERIMENTAL SYSTEM, DECODING PARAMETERS, AND PROMPTS**

| Parameter | Configuration Specification |
|---|---|
| **GPU / VRAM** | NVIDIA GeForce RTX 4070 Ti (12,282 MB GDDR6X, 192-bit, 504 GB/s bandwidth) |
| **Host System** | Intel Core i9-12900K, 32GB host RAM, Windows 11 |
| **Serving Runtime** | Ollama Runtime (GGUF backend, llama.cpp execution core) |
| **Quantization** | Q4_K_M (4-bit medium) for language decoders; FP16 for vision encoders |
| **Decoding Config** | Greedy decoding (`temperature = 0.0`); unspecified options use runtime defaults |
| **Context Window** | `num_ctx = 4096` tokens across all models |
| **Max Generation** | `num_predict = 1024` tokens (Stage 1 VLM); `num_predict = 512` tokens (Stage 2 LLM) |
| **Image Preprocessing**| PIL RGB, aspect-ratio preserved clamping to max(W,H) <= 1200 px, JPEG quality 85 |
| **Stage 1 Prompt (all VLMs)**| `"Extract the receipt from the image into a structured JSON. Your output should contain ONLY correct JSON!"` |
| **Stage 2 Prompt**| Verbatim template reproduced below |
| **Stage 2 Limits** | `temperature = 0.0`, `num_ctx = 4096`, `num_predict = 512` |
| **Provenance** | Protocol version, exact prompt, options, input/raw-output SHA-256 hashes, and bootstrap seed (`42`) stored with results |

The exact Stage-2 template, followed by the persisted Stage-1 output substituted for `{stage1_output}`, is:

```text
You are an assistant that parses receipt data into strict JSON.
Given the receipt data below, return one JSON object with exactly these keys:
- "total_price": number or string containing the grand total paid;
- "item_names": array of strings containing every purchased menu-line name;
- "menu_items_count": integer number of annotated menu lines. Count every listed line, including repeated names.
Use null for a missing scalar field and [] for missing item_names.
Return only the JSON object without markdown fences or explanation.

Receipt data:
{stage1_output}
```

---

## IV. EXPERIMENTAL RESULTS

### A. Single-Stage Baselines

Table III reports all single-stage models under the same strict-JSON prompt, parser, three-field target, and standard IE metric. The generic and base VLMs are nearly tied at 0.8253 and 0.8267. The fine-tuned VLM reaches 0.9284, with improvements on every field. Its paired difference from the base model is +0.1016 [95% CI: 0.0621, 0.1511], directly supporting RQ1.

**TABLE III: SINGLE-STAGE ACCURACY UNDER MATCHED PROMPTING (N = 100)**

| VLM Model | Overall F1 (95% CI) | Precision | Recall | `total_price` F1 | `item_names` F1 | `menu_items_count` F1 | Parseable JSON |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Qwen2.5-VL 7B Generic | 0.8253 [0.7760, 0.8683] | 0.8297 | 0.8219 | 0.9091 | 0.7360 | 0.8308 | 100% |
| Qwen3-VL 4B Base | 0.8267 [0.7782, 0.8699] | 0.8274 | 0.8278 | 0.8415 | 0.7786 | 0.8600 | 100% |
| **Qwen3-VL 4B FT** | **0.9284 [0.8999, 0.9531]** | **0.9307** | **0.9261** | **0.9681** | **0.8770** | **0.9400** | **100%** |

Although every generic response contains a parseable JSON payload, all are enclosed in markdown fences and therefore fail raw-only compliance. The robust payload extractor prevents this presentation difference from being counted as a semantic error.

### B. Two-Stage Pipeline Accuracy

Table IV reports the nine two-stage pipelines under the same three-field metric. P6 has the highest two-stage point estimate (0.8395), but remains below its own fine-tuned single-stage input. No two-stage pipeline exceeds the fine-tuned single-stage baseline.

**TABLE IV: TWO-STAGE ACCURACY AND FORMAT RELIABILITY (N = 100)**

| # | Pipeline (VLM + Text LLM) | Overall F1 (95% CI) | `total_price` | `item_names` | `menu_items_count` | Parseable JSON |
|---|---|:---:|:---:|:---:|:---:|:---:|
| P1 | Generic + Qwen2.5 14B | 0.8133 [0.7681, 0.8533] | 0.9691 | 0.7119 | 0.7590 | 100% |
| P2 | Generic + Gemma4 E4B | 0.8214 [0.7731, 0.8636] | 0.9381 | 0.6953 | 0.8308 | 99% |
| P3 | Generic + Llama3.1 8B | 0.7525 [0.7007, 0.8038] | 0.8410 | 0.6919 | 0.7245 | 100% |
| P4 | Fine-Tuned + Qwen2.5 14B | 0.8279 [0.7859, 0.8661] | 0.9538 | 0.8000 | 0.7300 | 100% |
| P5 | Fine-Tuned + Gemma4 E4B | 0.8211 [0.7624, 0.8748] | 0.8750 | 0.7596 | 0.8287 | 81% |
| **P6** | **Fine-Tuned + Llama3.1 8B** | **0.8395 [0.8001, 0.8762]** | **0.8923** | **0.8362** | **0.7900** | **100%** |
| P7 | Base + Qwen2.5 14B | 0.7768 [0.7244, 0.8248] | 0.8923 | 0.7246 | 0.7136 | 100% |
| P8 | Base + Gemma4 E4B | 0.8185 [0.7699, 0.8598] | 0.8557 | 0.7757 | 0.8241 | 99% |
| P9 | Base + Llama3.1 8B | 0.7365 [0.6802, 0.7881] | 0.6667 | 0.7528 | 0.7900 | 100% |

Raw-only JSON compliance is 100%, 99%, 23%, 100%, 81%, 0%, 100%, 99%, and 88% for P1-P9, respectively. P2 and P8 each have one length-capped response, while P5 has 19; the remaining pipelines have none.

### C. Controlled Latency Benchmark Status

The earlier latency run is not combined with Tables III-IV because it used a two-field Stage-2 prompt, labeled all requests in the first repetition as cold starts, and did not persist VRAM samples. Combining those timings with the corrected three-field accuracy results would recreate the workload asymmetry identified during revision. Table V is therefore reserved for a controlled rerun that uses the exact prompts in Table II, includes all three single-stage baselines, randomizes configuration and image order, and unloads models before each repetition. Only the first request after each verified unload is labeled cold; the remaining requests are steady-state observations. The protocol persists idle and stage-level peak VRAM measurements together with `ollama ps` residency snapshots. Until that run is complete, this draft makes no Pareto-optimality or measured co-residency claim.

**TABLE V: CONTROLLED THREE-FIELD LATENCY AND VRAM RESULTS [PENDING RERUN]**

---

## V. DISCUSSION

### A. Effect of Domain Fine-Tuning (RQ1)

The single-stage comparison in Table III provides the cleanest controlled estimate because the fine-tuned and base systems share architecture, quantization, prompt, parser, and test receipts. Fine-tuning raises macro-F1 from 0.8267 to 0.9284, a paired increase of **+10.16 pp [95% CI: +6.21, +15.11]**. Improvements occur for all fields: +12.66 pp for `total_price`, +9.84 pp for `item_names`, and +8.00 pp for `menu_items_count`; each paired field interval excludes zero.

The fine-tuned model also exceeds the larger generic model by +10.31 pp [95% CI: +5.96, +14.71]. By contrast, generic-minus-base is -0.14 pp [95% CI: -4.13, +3.61], so these data do not establish an overall difference between the two untuned models. The two-stage scores are not used as the primary fine-tuning estimate because downstream model-specific errors can mask upstream gains, as illustrated by P5's truncation failures.

### B. Accuracy-Latency Trade-Off (RQ2)

The corrected accuracy experiment identifies the fine-tuned single-stage model as the most accurate evaluated configuration (F1 = 0.9284). It does not yet establish the latency coordinate needed for an accuracy-latency frontier. The previous timing run used a different Stage-2 workload and lacked persisted memory-residency evidence; therefore its timings cannot be joined to the corrected F1 values. Claims of measured co-residency, swap penalties, a two-tier latency regime, and a globally Pareto-optimal configuration are withheld pending the controlled rerun specified in Section IV.C.

### C. When Does the Second Stage Help? (RQ3)

Because every downstream system consumes the exact same persisted Stage-1 output as its single-stage comparator, the paired differences in Table VI isolate the transformation introduced by Stage 2. None of the nine point estimates improves. Six intervals exclude zero in the negative direction; P1, P2, and P8 are statistically inconclusive but still have negative point estimates.

**TABLE VI: PAIRED STAGE-2 EFFECT ON MACRO-F1 (N = 100)**

| Pipeline | VLM Family | Stage 2 LLM | Stage 2 minus Single (pp) | Paired 95% CI (pp) |
|---|---|---|:---:|:---:|
| P1 | Generic | Qwen2.5 14B | -1.20 | [-3.77, +1.25] |
| P2 | Generic | Gemma4 E4B | -0.39 | [-2.76, +1.62] |
| P3 | Generic | Llama3.1 8B | **-7.28** | **[-10.70, -3.98]** |
| P4 | Fine-Tuned | Qwen2.5 14B | **-10.04** | **[-13.50, -6.60]** |
| P5 | Fine-Tuned | Gemma4 E4B | **-10.73** | **[-15.96, -5.97]** |
| P6 | Fine-Tuned | Llama3.1 8B | **-8.89** | **[-12.32, -5.85]** |
| P7 | Base | Qwen2.5 14B | **-4.99** | **[-8.63, -1.36]** |
| P8 | Base | Gemma4 E4B | -0.82 | [-3.63, +1.67] |
| P9 | Base | Llama3.1 8B | **-9.02** | **[-12.37, -5.74]** |

For the generic and base families, the best downstream variants (P2 and P8) are statistically indistinguishable from direct extraction, not better. For the fine-tuned family, even the best downstream variant P6 reduces F1 by 8.89 pp with an interval wholly below zero. Stage 2 can still provide modular schema conversion or policy enforcement in deployments that require it, but within the evaluated models, prompts, three-field schema, and CORD-v2 test set, it provides no evidence of improved extraction accuracy when Stage 1 already targets that schema.

### D. Format Reliability and Truncation

Syntax compliance and semantic accuracy are distinct. The generic VLM's 100 outputs all contain parseable JSON, but all wrap the object in markdown fences; robust payload extraction preserves their semantic evaluation while raw-only compliance remains 0%. Similarly, P6 has a 100% parseable-payload rate despite 0% raw-only compliance. A production API that requires a bare JSON object would need stricter constrained decoding or post-processing even when semantic scores are acceptable.

P5 exhibits the opposite failure mode. Nineteen of 100 responses reach the configured `num_predict = 512` limit: 15 yield no output and four end with incomplete JSON. These cases are counted as missing predictions in the primary end-to-end score, producing F1 = 0.8211. On the 81 parseable responses, conditional F1 is 0.9272, but excluding failures changes the target population and therefore cannot replace the end-to-end result. This gap shows why parseability, truncation, and conditional semantic quality must be reported alongside aggregate F1.

### E. Limitations and Threats to Validity

Several constraints bound this study:
1. **Dataset and Field Scope:** Accuracy is measured on 100 receipts from one benchmark and only three flat fields. The results do not establish performance on unseen receipt domains, full CORD hierarchies, or normalized Tree Edit Distance.
2. **Checkpoint Provenance:** Training/test separation and adaptation settings follow the public fine-tuned checkpoint's model card. The study did not reproduce checkpoint training from source, so undocumented training choices remain a threat to reproducibility.
3. **Generation Budget:** All Stage-2 models use a 512-token output cap. P5's 19 capped generations demonstrate that this setting can affect end-to-end reliability; larger caps or constrained decoding may change its result.
4. **Parser Dependence:** Payload extraction accepts JSON inside wrappers. We therefore report raw compliance separately, but deployment systems with stricter interfaces may observe a higher failure rate.
5. **Comparative Baseline Scope:** The experiment does not include a conventional OCR-plus-parser, OCR-plus-LLM, or specialized document-understanding baseline. The results therefore compare only the evaluated VLM-based configurations and do not establish superiority over those alternative paradigms.
6. **Systems Scope:** All experiments use one NVIDIA GeForce RTX 4070 Ti, one Windows/Ollama serving environment, and one set of quantized model builds. The controlled latency/VRAM rerun is pending; no claim about latency tiers, model co-residency, memory causality, Pareto optimality, or behavior on other hardware and runtimes should be inferred from the accuracy tables.
7. **Statistical Scope:** Paired bootstrap intervals quantify sampling uncertainty on this test set; they do not address distribution shift, model-version drift, or repeated-training variability.

---

## VI. CONCLUSION

This paper presents a corrected, controlled accuracy study of single-stage and two-stage quantized VLM-LLM pipelines for receipt extraction. All VLMs receive the same prompt, all systems are scored on the same three fields with standard IE errors, and Stage-2 effects use paired receipt-level bootstrap intervals over shared persisted inputs. The fine-tuned Qwen3-VL 4B is the strongest tested configuration at F1 = 0.9284 [0.8999, 0.9531], improving over its architecture-matched base by +10.16 pp [6.21, 15.11]. In contrast, no Stage-2 pipeline improves its corresponding single-stage point estimate; the best fine-tuned two-stage variant reduces F1 by 8.89 pp [5.85, 12.32], and P5 additionally exposes a 19% length-truncation failure rate. Within the evaluated CORD-v2 receipts, three-field schema, model builds, prompts, and Ollama environment, these findings support domain adaptation for direct structured extraction but provide no evidence of an accuracy benefit from downstream restructuring. They do not establish comparative performance against OCR-based or specialized document-understanding systems and should not be treated as a general deployment recommendation. RQ2 remains open until latency and VRAM are rerun under the same three-field workload, so this revision makes no global Pareto claim.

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

[25] ratlinghitman, "Qwen3-VL-4B Receipt Extraction (GGUF Q4_K_M)," Hugging Face model card, 2026. [Online]. Available: https://huggingface.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf. Accessed: Sep. 26, 2026.
