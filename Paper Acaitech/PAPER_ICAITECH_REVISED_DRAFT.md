# Performance and Accuracy Analysis of Quantized Vision-Language and Language Model Pipelines for Automated Receipt Extraction on Commodity Hardware

**[Anonymized for Double-Blind Review]**  
*Department of Computer Science / Informatics*

---

## ABSTRACT

We evaluate whether a second-stage text large language model (LLM) improves structured receipt extraction by a quantized vision-language model (VLM) on one RTX 4070 (12 GB) using Ollama. Three VLMs are tested alone and with three text LLMs on the 100-receipt CORD-v2 test split. Every VLM receives the same strict-JSON prompt, and paired systems reuse identical Stage-1 outputs. Standard information-extraction F1 is macro-averaged across `total_price`, `item_names`, and `menu_items_count`, with 1000 paired bootstrap resamples. The CORD-v2-adapted VLM reaches F1 = 0.9284, exceeding its architecture-matched base by 10.16 percentage points (paired 95% CI: [6.21, 15.11] pp). No second stage increases its corresponding single-stage point estimate; the best fine-tuned two-stage pairing reaches 0.8395. In the controlled 20-image, three-repetition latency test, the fine-tuned single-stage system also has the lowest observed post-cold mean (1.581 s) among the evaluated VLM configurations, compared with 2.241 s for its best-accuracy two-stage pairing. The result applies to these models, three fields, dataset, hardware, and runtime; OCR and specialized document-model baselines are being evaluated separately and are not yet included in this draft's conclusions.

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
1. **Architecture-Matched Adaptation Comparison (RQ1):** The fine-tuned and base Qwen3-VL checkpoints are evaluated with identical prompts, fields, quantization, and paired receipt samples. The improvement associated with CORD-v2 adaptation is 10.16 pp, with a paired 95% CI excluding zero; the public checkpoint's training was not reproduced.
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

P1-P3 pair the generic VLM with Qwen2.5 14B, Gemma4 E4B, and Llama3.1 8B, respectively; P4-P6 use the fine-tuned VLM with the same Stage-2 order; and P7-P9 use the untuned base. SS-G, SS-FT, and SS-B refer to the corresponding single-stage VLMs. This key identifies every row in Tables I-II without repeating model names in each row.

### C. Quantization and Model Specifications

The evaluated VLM and text-LLM models are served in GGUF format via the local Ollama runtime:
- **Qwen2.5-VL 7B** [3]: 7B-parameter generic VLM, language decoder quantized to 4-bit GGUF, vision encoder in FP16.
- **Qwen3-VL 4B Fine-Tuned**: 4B-parameter VLM adapted from Qwen3-VL-4B-Instruct using language-tower LoRA (rank 16, alpha 32, dropout 0.05) on the CORD-v2 training split; the vision tower was frozen. The published checkpoint was selected by validation field F1 and converted to a Q4_K_M language model with an FP16 vision projector [25].
- **Qwen3-VL 4B Base**: Untuned base model (`Qwen/Qwen3-VL-4B-Instruct-GGUF`), sharing identical Q4_K_M language and FP16 vision quantization.
- **Qwen2.5 14B** [16]: 14B-parameter dense text LLM quantized to Q4_K_M.
- **Gemma4 E4B** [12]: an elastic-inference text model with approximately 4B effective parameters. Effective parameter count is not treated as a direct measurement of resident VRAM.
- **Llama3.1 8B** [13]: 8B-parameter instruction-tuned text LLM quantized to Q4_K_M.

### D. Experimental Setup and Shared-Output Design

The evaluated workstation has an NVIDIA GeForce **RTX 4070** (12,282 MiB), Intel Core i9-12900K, 32 GB host RAM, and Windows 11; VLMs and text LLMs run through Ollama (0.34.2 recorded for the latency rerun). Accuracy uses all 100 official CORD-v2 test receipts. The public fine-tuned checkpoint's model card [25] reports adaptation on 800 training receipts and selection on 100 validation receipts before evaluating the test split; we did not reproduce its training and therefore describe the measured difference as associated with adaptation, not as an independently replicated training effect.

To isolate the contribution of Stage 2, each VLM processes the 100 test images once and its raw output is persisted. The single-stage evaluator and all three downstream models read the same file, verified by SHA-256 hashes recorded with the results. The generic, fine-tuned, and base files each contain exactly 100 unique image indices and no inference errors. Consequently, within each VLM family, any accuracy difference is attributable to Stage-2 transformation rather than a new vision pass.

Two reviewer-requested external baselines are **pending execution**: Tesseract OCR [24] followed by merchant-independent rules fixed using only the train/validation split, and the public Donut checkpoint specialized for CORD-v2 [5]. Both will process the same 100 test images, map their predictions to the three target fields, and use the same scorer; the published Donut full-schema score is not substituted for a measured three-field result. Donut's official training recipe separates train/validation/test, but the released checkpoint's model card does not independently document every training input. Their end-to-end latency will be measured separately on the same 20-image subset and workstation, with CPU OCR and a distinct Donut runtime identified explicitly. Until these runs finish, neither baseline is ranked against the VLM systems.

### E. Evaluation Metrics and Statistical Significance

Extraction performance is evaluated via standard Precision ($P$), Recall ($R$), and F1-score ($F_1$) conventions [22]:
$$P = \frac{\text{TP}}{\text{TP} + \text{FP}}, \quad R = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

For scalar fields, let $p=\text{norm}(v_{\text{pred}})$ and $g=\text{norm}(v_{\text{gt}})$. An exact non-empty match adds one TP. A wrong non-empty prediction adds one FP for the spurious value and one FN for the unretrieved reference value. A missing prediction with a non-empty reference adds one FN, while a prediction for an unannotated field adds one FP. This standard IE accounting prevents the recall saturation present in the original submission.

`total_price` is canonicalized numerically: currency characters and spaces are removed, Indonesian thousands separators and decimal suffixes are resolved, and equivalent values such as `60.000`, `60,000`, and `60000.00` map to the same decimal representation. `menu_items_count` is parsed as an integer and compared exactly against $|\text{gt\_parse.menu}|$. For `item_names`, strings undergo Unicode NFKC normalization, case folding, and removal of non-alphanumeric characters. Predicted and reference names are then matched exactly as multisets, preserving duplicate menu lines; substring matches receive no credit. Overall F1 is the equal-weight macro-average

$$F_{1,\mathrm{macro}}=\frac{F_{1,\mathrm{total}}+F_{1,\mathrm{names}}+F_{1,\mathrm{count}}}{3}.$$

The same deterministic field extractor is applied to every single- and two-stage response. It recognizes the target keys directly and recursively maps common receipt structures such as `total.total_price`, `menu[*].nm`, `items[*].description`, and explicit or list-derived item counts. The parser first attempts strict whole-response JSON decoding and then extracts the first parseable JSON object from wrappers such as markdown fences. Raw JSON compliance, parseable-payload rate, length truncation, and semantic field scores are reported separately. End-to-end F1 treats an unparseable response as missing predictions; a parseable-only score is reported only as a diagnostic and is not used to rank systems.

For uncertainty, receipt indices are resampled jointly with replacement for $B=1000$ iterations [23]. The same bootstrap samples are applied to paired configurations. We report percentile 95% CIs for each score and, for RQ1/RQ3, directly for paired F1 differences. A difference is treated as statistically supported when its paired interval excludes zero.

### F. Reproducibility Protocol and System Specifications

The corrected protocol applies the same image conversion (maximum dimension 1200 px, JPEG quality 85) and Stage-1 prompt to all VLMs: "Extract the receipt from the image into a structured JSON. Your output should contain ONLY correct JSON!" Ollama decoding uses `temperature=0.0`, `num_ctx=4096`, and `num_predict=1024` for Stage 1 or `512` for Stage 2; other options use runtime defaults. Language-model weights use GGUF quantization and VLM vision projectors remain FP16. Prompts, options, model identities, and raw-output hashes are retained with the experimental records.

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

### A. Matched Three-Field Accuracy

Table I scores 100 test receipts using the same parser and metric for every VLM configuration. The fine-tuned single-stage VLM has the highest point estimate (0.9284); P6 is the highest-scoring two-stage system (0.8395). The two requested external baseline rows remain unfilled until their independent runs are complete. Confidence intervals are receipt-level bootstrap intervals; the per-field columns are F1 scores, not separate full-schema CORD-v2 results.

**TABLE I: MATCHED RECEIPT EXTRACTION ACCURACY (N = 100)**

| System | Macro-F1 [95% CI] | `total_price` | `item_names` | `menu_items_count` |
|---|:---:|:---:|:---:|:---:|
| SS-G | 0.8253 [0.7760, 0.8683] | 0.9091 | 0.7360 | 0.8308 |
| **SS-FT** | **0.9284 [0.8999, 0.9531]** | **0.9681** | **0.8770** | **0.9400** |
| SS-B | 0.8267 [0.7782, 0.8699] | 0.8415 | 0.7786 | 0.8600 |
| P1 | 0.8133 [0.7681, 0.8533] | 0.9691 | 0.7119 | 0.7590 |
| P2 | 0.8214 [0.7731, 0.8636] | 0.9381 | 0.6953 | 0.8308 |
| P3 | 0.7525 [0.7007, 0.8038] | 0.8410 | 0.6919 | 0.7245 |
| P4 | 0.8279 [0.7859, 0.8661] | 0.9538 | 0.8000 | 0.7300 |
| P5 | 0.8211 [0.7624, 0.8748] | 0.8750 | 0.7596 | 0.8287 |
| P6 | 0.8395 [0.8001, 0.8762] | 0.8923 | 0.8362 | 0.7900 |
| P7 | 0.7768 [0.7244, 0.8248] | 0.8923 | 0.7246 | 0.7136 |
| P8 | 0.8185 [0.7699, 0.8598] | 0.8557 | 0.7757 | 0.8241 |
| P9 | 0.7365 [0.6802, 0.7881] | 0.6667 | 0.7528 | 0.7900 |
| Tesseract + rules | [PENDING BASELINE] | — | — | — |
| Donut-CORD-v2 | [PENDING BASELINE] | — | — | — |

### B. End-to-End Latency and GPU Memory

Table II uses the same 20 images (seed 42) in three repetitions per configuration on the RTX 4070. Each repetition starts after model unloading. The first request is cold; the other 19 are labeled **post-cold**, even if a model reload occurs on the second request. End-to-end timing runs from the Stage-1 call through the final Stage-2 response; sampled GPU memory is monitored outside the timed code path. The last two rows await separate runs, with CPU OCR and Donut's non-Ollama runtime clearly distinguished from the VLM systems.

**TABLE II: LATENCY AND SAMPLED GPU VRAM (20 IMAGES × 3 REPETITIONS)**

| System | Cold mean (s), n=3 | Post-cold mean (s), n=57 | Post-cold p95 (s) | Peak GPU VRAM (MiB) |
|---|:---:|:---:|:---:|:---:|
| SS-G | 6.162 | 2.410 | 3.881 | 7,107 |
| **SS-FT** | **5.230** | **1.581** | **2.457** | **4,853** |
| SS-B | 5.199 | 1.727 | 2.688 | 4,466 |
| P1 | 15.653 | 13.305 | 15.433 | 9,655 |
| P2 | 14.825 | 3.142 | 5.267 | 11,498 |
| P3 | 13.295 | 11.726 | 13.858 | 7,102 |
| P4 | 10.702 | 11.688 | 12.960 | 9,601 |
| P5 | 16.173 | 3.434 | 7.486 | 9,239 |
| P6 | 8.469 | 2.241 | 3.344 | 10,069 |
| P7 | 12.704 | 11.610 | 13.057 | 9,601 |
| P8 | 13.487 | 2.402 | 3.937 | 8,850 |
| P9 | 7.540 | 2.394 | 3.609 | 9,678 |
| Tesseract + rules (CPU) | [PENDING] | — | — | N/A |
| Donut-CORD-v2 (Transformers) | [PENDING] | — | — | — |

---

## V. DISCUSSION

### A. Effect of Domain Fine-Tuning (RQ1)

The architecture-matched single-stage comparison in Table I shows a **+10.16 pp [paired 95% CI: +6.21, +15.11]** macro-F1 difference associated with CORD-v2 adaptation (0.9284 vs. 0.8267). Gains occur on all three fields: +12.66 pp for `total_price`, +9.84 pp for `item_names`, and +8.00 pp for `menu_items_count`; each paired interval excludes zero. The public checkpoint's training was not reproduced.

The fine-tuned model also exceeds the larger generic model by +10.31 pp [95% CI: +5.96, +14.71]. By contrast, generic-minus-base is -0.14 pp [95% CI: -4.13, +3.61], so these data do not establish an overall difference between the two untuned models. The two-stage scores are not used as the primary fine-tuning estimate because downstream model-specific errors can mask upstream gains, as illustrated by P5's truncation failures.

### B. Accuracy-Latency Trade-Off (RQ2)

Among the **12 evaluated VLM configurations**, SS-FT has both the highest F1 (0.9284) and the lowest observed post-cold mean latency (1.581 s), making it the only non-dominated configuration on these two measured coordinates under the 12 GB GPU constraint. P6, its highest-accuracy two-stage pairing, reaches F1 = 0.8395 at 2.241 s: Stage 2 adds 0.660 s to the measured post-cold mean while lowering F1. SS-B has slightly lower cold mean than SS-FT (5.199 vs. 5.230 s), but with only three cold observations and substantial variation this is not evidence of a meaningful cold-start advantage. Peak VRAM is reported as a constraint, not as a third Pareto objective; if memory itself is optimized, SS-B has a lower measured peak (4,466 vs. 4,853 MiB).

The one-probe-per-configuration residency diagnostic and per-request Ollama load durations support repeated VLM/LLM reloading in P1, P3, P4, and P7 (both stages reload on all 57 post-cold requests). P6 and P9 show simultaneous residency in the diagnostic probe; P2, P5, and P8 reload the VLM once after each cold request, then show simultaneous residency. These are observations of this Ollama run, not proof of a general VRAM eviction policy or performance on another GPU. The pending OCR and Donut results are not included in the present Pareto comparison; recommendations across architectural paradigms require those measured baselines.

### C. When Does the Second Stage Help? (RQ3)

Because every downstream model consumes the same persisted Stage-1 output as its single-stage comparator, the paired differences isolate Stage 2. None of the nine point estimates improves. The intervals for P1 (−1.20 pp, [−3.77, +1.25]), P2 (−0.39 pp, [−2.76, +1.62]), and P8 (−0.82 pp, [−3.63, +1.67]) include zero; the other six intervals are wholly negative. Even P6, the best fine-tuned two-stage variant, reduces F1 by **8.89 pp [paired 95% CI: −12.32, −5.85]**. Stage 2 might serve other functions, but this test provides no evidence of an accuracy gain when Stage 1 already targets the required schema.

### D. Format Reliability and Truncation

Syntax compliance and semantic accuracy are distinct. The generic VLM's 100 outputs all contain parseable JSON, but all wrap the object in markdown fences; robust payload extraction preserves their semantic evaluation while raw-only compliance remains 0%. Similarly, P6 has a 100% parseable-payload rate despite 0% raw-only compliance. A production API that requires a bare JSON object would need stricter constrained decoding or post-processing even when semantic scores are acceptable.

P5 exhibits the opposite failure mode. Nineteen of 100 responses reach the configured `num_predict = 512` limit: 15 yield no output and four end with incomplete JSON. These cases are counted as missing predictions in the primary end-to-end score, producing F1 = 0.8211. On the 81 parseable responses, conditional F1 is 0.9272, but excluding failures changes the target population and therefore cannot replace the end-to-end result. This gap shows why parseability, truncation, and conditional semantic quality must be reported alongside aggregate F1.

### E. Limitations and Threats to Validity

Several constraints bound this study:
1. **Dataset and Field Scope:** Accuracy is measured on 100 receipts from one benchmark and only three flat fields. The results do not establish performance on unseen receipt domains, full CORD hierarchies, or normalized Tree Edit Distance.
2. **Checkpoint Provenance:** Training/test separation and adaptation settings follow the public fine-tuned checkpoint's model card. The study did not reproduce checkpoint training from source, so undocumented training choices remain a threat to reproducibility.
3. **Generation Budget:** All Stage-2 models use a 512-token output cap. P5's 19 capped generations demonstrate that this setting can affect end-to-end reliability; larger caps or constrained decoding may change its result.
4. **Parser Dependence:** Payload extraction accepts JSON inside wrappers. We therefore report raw compliance separately, but deployment systems with stricter interfaces may observe a higher failure rate.
5. **Comparative Baseline Scope:** OCR-plus-parser and Donut baseline experiments are pending. Results currently compare only the 12 tested VLM-based configurations; they cannot establish superiority over conventional OCR or specialized document systems. OCR-plus-LLM is also not tested.
6. **Systems Scope:** VLM latency/VRAM is measured on one NVIDIA GeForce RTX 4070, one Windows/Ollama serving environment, and one set of model builds. Sampled peak VRAM and one separate residency probe per configuration do not reveal all scheduler behavior or transfer to other GPUs and runtimes. CPU OCR and Donut will use different execution backends.
7. **Statistical Scope:** Paired bootstrap intervals quantify sampling uncertainty on this test set; they do not address distribution shift, model-version drift, or repeated-training variability.

---

## VI. CONCLUSION

With matched prompts, three-field scoring, and shared Stage-1 outputs, the fine-tuned single-stage VLM has the highest F1 (0.9284) and the lowest post-cold mean latency (1.581 s) of the 12 evaluated VLM configurations on the RTX 4070/Ollama setup. Its F1 exceeds the matched base by 10.16 pp [paired 95% CI: 6.21, 15.11], while no tested Stage 2 raises its corresponding single-stage point estimate. These observations answer RQ1-RQ3 within the studied three-field CORD-v2 setting, not as a general deployment recommendation. The planned OCR-plus-parser and specialized document-model results must be evaluated before claiming superiority or an overall accuracy–latency optimum across different architectural paradigms.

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
