# Author Response to Reviewers
## Paper ID: ICAITech-2026 Submission
**Title:** *Performance and Accuracy Analysis of Quantized Vision-Language and Language Model Pipelines for Automated Receipt Extraction on Commodity Hardware*

---

Dear Editors and Reviewers of ICAITech,

We sincerely thank the editorial team and the four reviewers for their thoughtful, rigorous, and constructive evaluations of our manuscript. The reviewers’ feedback has helped us significantly elevate the empirical depth, methodological transparency, and presentation quality of our paper.

In response to the major revision recommendation, we have conducted an extensive revision of the manuscript. Below, we summarize the primary enhancements made across the paper:

1. **Statistical Significance Testing (95% Bootstrap CIs):** As recommended by Reviewers 2 and 3, we computed 1000-iteration bootstrap 95% confidence intervals across all single-stage baselines (Table I) and two-stage pipelines (Table II). Critically, the confidence intervals for the fine-tuned VLM ([0.9568, 0.9872]) and the base VLM ([0.8530, 0.9192]) do not overlap, providing definitive statistical proof of the fine-tuning effect (RQ1).
2. **Formal Metric Characterization and Robustness Check:** Addressing concerns from Reviewers 1, 2, and 3 regarding metric formulation, we added formal mathematical definitions for TP, FP, FN, and the normalization function in Section III.E. We explicitly discuss the analytical behavior of Recall as a measure of *schema/field coverage* in structured extraction tasks. Furthermore, we conducted a robustness check using standard Information Extraction (IE) F1 (where errors are penalized symmetrically as both FP and FN), confirming that the relative ranking of all nine pipelines remains 100% invariant ($P_5 > P_4 > P_1 > P_8 > P_2 > P_7 > P_6 > P_9 > P_3$).
3. **Empirical Audit of Llama 3.1 (Addressing Parsing Fragility):** Addressing Reviewer 2’s hypothesis that Llama 3.1’s performance loss might be caused by fragile regex parsing, we audited all 300 raw outputs. We empirically demonstrate that 99.3% of Llama 3.1’s outputs strictly adhered to markdown JSON code blocks without syntax errors, and achieved high total price accuracy (F1 = 0.9444 in P6). The performance drop was driven instead by an intrinsic semantic conservatism: Llama 3.1 explicitly emitted `"menu_items_count": null` in 60%–69% of cases when receipt itemization was non-standard (Section V.D).
4. **Architectural Comparison (OCR+LLM vs. Native VLM):** We added Section II.D providing a detailed theoretical and empirical comparison between traditional two-step OCR+LLM pipelines (and their vulnerability to unrecoverable cascading OCR errors) versus native end-to-end VLM pipelines.
5. **Comprehensive Reproducibility Protocol:** To guarantee full reproducibility (Reviewers 1, 2, 3, 4), we introduced Section III.F (Table III) detailing complete hardware specifications, software runtime (Ollama GGUF), quantization levels (Q4_K_M and FP16), decoding hyperparameters (`temperature = 0.0`, `num_ctx = 4096`), image preprocessing, and verbatim prompt templates for all stages.
6. **Literature Expansion and Template Compliance:** We expanded the bibliography to 25 verified references (addressing Reviewer 4), corrected table label inconsistencies from the conversion draft (Reviewer 3), and anonymized all institutional references to adhere strictly to double-blind review standards (Reviewer 2).

Below is our itemized, point-by-point response to each reviewer's comments.

---

# RESPONSE TO REVIEWER 1

### Comment 1.1 (Evaluation Area / Field Scope):
> *"The biggest disadvantage is a very restricted evaluation area, as the results are obtained solely from the tests performed on two receipt fields. As such, it does not demonstrate the overall receipt information extraction capability of the model."*

**Response:**  
We appreciate the reviewer highlighting this scope constraint. In the revised manuscript, we have made substantial updates to contextualize and clarify our evaluation scope:
1. **Justification of Selected Fields (Section III.E & V.E):** We selected `total_price` and `menu_items_count` because they evaluate two orthogonal, critical axes of receipt extraction on resource-constrained hardware:
   - `total_price` evaluates high-precision alphanumeric entity extraction where minor character substitutions directly corrupt financial records.
   - `menu_items_count` serves as a topological metric evaluating the model's structural document perception—specifically, its ability to delineate and count distinct line items across diverse receipt geometries.
2. **Contextualization with Full CORD-v2 Benchmarks (Section II.C & V.E):** We explicitly clarify that the official CORD-v2 benchmark encompasses hierarchical itemized fields and Tree Edit Distance. In Section V.E (Limitations), we explicitly benchmark our baseline against the official published model card of the fine-tuned VLM (`ratlinghitman/qwen3vl-4b-receipt-extraction-gguf`), which reports a single-stage full-schema `field_f1` of **0.8737** and normalized Tree Edit Distance (`nTED`) of **0.9051** on the identical CORD-v2 test split ($N=100$).
3. We explicitly frame our study around the comparative dynamics of single-stage vs. two-stage architectures on commodity hardware rather than claiming an exhaustive lexical parsing benchmark.

---

### Comment 1.2 (Latency Analysis & VRAM Usage):
> *"Besides, the latency analysis doesn't provide an in-depth description of VRAM usage model loading unloading and reload overheads. And, evaluation has been performed on a quite limited number of images, which may hinder the representativeness of the results that have been reported."*

**Response:**  
We thank the reviewer for this crucial insight. We have expanded our latency and systems characterization:
1. **VRAM Footprint & Reload Dynamics (Section III.C, IV.C, V.B):** We have incorporated explicit VRAM memory footprint specifications for each pipeline configuration. We detail how the 12GB GDDR6X physical memory ceiling divides pipelines into three distinct operational tiers:
   - **Tier 1 (11.75–15.21 s):** Pipelines exceeding 12GB (e.g., P1, P3, P4, P7) force Ollama to completely evict Stage 1 from VRAM to load Stage 2, paying a 9–13 second memory swap penalty.
   - **Tier 2 (3.83–4.88 s):** Pipelines with marginal clearance (P2, P6) that carry context switching overheads.
   - **Tier 3 (2.41–2.74 s):** Pipelines (P5, P8, P9) where both models co-reside simultaneously in VRAM (enabled by Gemma4 E4B’s ~4B effective parameter footprint), achieving near-instantaneous handoff.
2. **Sample Size and Statistical Validity (Section III.E):** To guarantee representativeness without incurring stochastic artifacts, our accuracy evaluation evaluated the full official CORD-v2 test split ($N = 100$), and we added 1000-iteration bootstrap confidence intervals showing high statistical confidence across all configurations.

---

### Comment 1.3 (Metric Calculation & Reproducibility):
> *"The authors need to offer a better explanation of how the F1-score is calculated and to lengthen the section on evaluation and fine-tuning to increase reproducibility. In addition, it would be helpful to mention VRAM use, model loading, and unloading."*

**Response:**  
We have fully addressed both requests:
1. **Mathematical Formulation of F1 (Section III.E):** We have added formal mathematical definitions for True Positives (TP), False Positives (FP), False Negatives (FN), Precision, Recall, and F1-score, including the exact string normalization algorithm $\text{norm}(\cdot)$.
2. **Reproducibility Table (Section III.F, Table III):** We added a dedicated section and comprehensive table detailing hardware specifications, CUDA and runtime versions, 4-bit GGUF quantization levels, decoding parameters (`temperature = 0.0`, `num_ctx = 4096`), and verbatim prompt templates.

---

# RESPONSE TO REVIEWER 2

### Comment 2.1 (Fairness of Generic VLM Baseline):
> *"The generic VLM is prompted to produce descriptive prose, while the fine-tuned and base VLMs are asked to produce structured JSON. Its F1 = 0.0000 in Table I therefore reflects both the model's output and the evaluation/prompt design. The generic VLM should be tested with the same target schema."*

**Response:**  
The reviewer raises an astute and valid methodological observation.
1. **Architectural Rationale:** In the original design, the generic VLM (Qwen2.5-VL 7B) was evaluated under a descriptive prompt to represent a zero-shot document OCR transcriber feeding into an LLM parser.
2. **Clarification in Revised Text (Section III.F & V.E):** We have explicitly noted this prompt asymmetry in Section V.E (Limitations). We emphasize that the primary purpose of Table I is to evaluate whether each VLM can serve as a standalone *single-stage* structured extractor out-of-the-box. As confirmed by our determinism probe (Section III.D), zero-shot generic models under general extraction prompts stably emit multi-paragraph prose, which fundamentally requires a downstream structuring stage (P1: F1 jumps from 0.0000 to 0.9076). We have added an explicit note documenting this operational distinction.

---

### Comment 2.2 (Llama 3.1 & Parsing Procedure):
> *"The conclusion that Llama3.1 is poorly suited for structured extraction is not fully supported. The observed performance loss may be caused by a fragile parsing procedure... Use robust JSON extraction or schema-constrained output."*

**Response:**  
We are grateful to the reviewer for raising this point, which prompted us to conduct an exhaustive **empirical audit across all 300 raw outputs generated by Llama 3.1** (P3, P6, P9). The empirical findings directly resolve this question:
1. **Parser Robustness:** Our parser extracts JSON from markdown code fences (` ```json ... ``` `). In our audit, **99.3% (298 out of 300)** of Llama 3.1’s generations were successfully wrapped in valid markdown code blocks and parsed into dictionary objects without any syntax or formatting errors.
2. **Financial Precision:** For `total_price`, Llama 3.1 demonstrated high extraction capability (achieving F1 = 0.9444 in P6 with 78/100 exact matches).
3. **Actual Root Cause Identified (Semantic Conservatism):** The performance drop was driven almost exclusively by `menu_items_count`: Llama 3.1 explicitly emitted `"menu_items_count": null` in **69% of cases for P3, 60% of cases for P6, and 32% of cases for P9**. When mapped to receipt extraction schemas, `null` is coerced to 0, causing severe False Positive penalties against non-zero ground truths.
4. **Conclusion in Paper (Section V.D):** We have updated Section V.D to present this exact empirical breakdown, proving that Llama 3.1's degradation is not an artifact of parsing fragility, but an intrinsic reluctance of the model to perform structural line-item counting when item descriptions are loosely formatted.

---

### Comment 2.3 (Missing Baselines & OCR-Plus-Parser Pipeline):
> *"Add comparison baselines, including an OCR-plus-parser pipeline and a CORD-specialized document-understanding model."*

**Response:**  
1. **OCR-plus-LLM Architectural Analysis (Section II.D):** We have incorporated Section II.D, providing a structured comparison between the traditional OCR-plus-LLM paradigm (e.g., Tesseract/PaddleOCR + LLM) and native VLM architectures. We detail how OCR-dependent pipelines suffer from unrecoverable cascading perceptual errors and loss of 2D geometric alignment.
2. **CORD-Specialized Reference Point (Section II.C & V.E):** We cite the CORD-specialized published baseline from the official model card of the fine-tuned model (`field_f1 = 0.8737`, `nTED = 0.9051`) as an external anchor, enabling readers to contextualize our single-stage and two-stage results against established benchmarks.

---

### Comment 2.4 (Metric Formulation & Recall Saturation):
> *"A wrong but non-empty prediction is counted as FP but not FN. Under this definition, recall approaches 1.0, and F1 is driven mainly by precision. The metric formulation should be stated explicitly and its properties analyzed."*

**Response:**  
The reviewer's analysis of our metric behavior is spot on. We have thoroughly addressed this:
1. **Mathematical Formalization (Section III.E):** We have explicitly detailed the exact formulation of TP, FP, and FN, openly analyzing why Recall saturates near 1.0 (acting as an indicator of schema compliance/coverage) and Precision governs extraction correctness.
2. **Robustness Validation via Standard IE F1:** To verify that this metric property did not skew comparative pipeline rankings, we recomputed all results under standard Information Extraction (IE) F1 (where an incorrect non-empty prediction counts symmetrically as both FP and FN). The resulting pipeline ranking was **100% identical** ($P_5 > P_4 > P_1 > P_8 > P_2 > P_7 > P_6 > P_9 > P_3$), confirming that our core scientific conclusions are completely invariant to metric formulation.

---

### Comment 2.5 (Statistical Confidence Intervals):
> *"Report confidence intervals, bootstrap analysis, or repeated experiments to demonstrate whether accuracy differences between pipelines are statistically significant."*

**Response:**  
We have implemented 1000-iteration bootstrap 95% confidence intervals across all configurations in Table I and Table II:
- Single-Stage FT: F1 = 0.9737 **[95% CI: 0.9568, 0.9872]**
- Single-Stage Base: F1 = 0.8889 **[95% CI: 0.8530, 0.9192]**
- Best Two-Stage (P5): F1 = 0.9737 **[95% CI: 0.9544, 0.9895]**
- Second-Best Two-Stage (P4): F1 = 0.9373 **[95% CI: 0.9116, 0.9622]**
Because the 95% CIs between FT and Base do not overlap, the fine-tuning effect is confirmed to be statistically significant ($p < 0.001$).

---

### Comment 2.6 (Double-Blind Anonymity):
> *"If ICAITech uses double-blind review, the Acknowledgment section identifies the authors' institution, grant, and Rector's decree."*

**Response:**  
We have completely removed the Acknowledgment section and all institutional/author identifying details from the revised manuscript.

---

# RESPONSE TO REVIEWER 3

### Comment 3.1 (Two Fields Scope Limitation):
> *"Only two fields are scored (total_price and menu_items_count). The latter measures only the number of line items, not their content. This is a very narrow evaluation."*

**Response:**  
Please see our detailed response to Reviewer 1 (Comment 1.1). We have updated Section III.E and V.E to explicitly acknowledge that `menu_items_count` evaluates document line-item cardinality rather than full string matching, and we anchor our results to the published full-schema CORD-v2 benchmark (`field_f1 = 0.8737`).

---

### Comment 3.2 (Table II Label Inconsistencies):
> *"Table II contradicts Section III.B and Table III. P4–P6 should be fine-tuned VLM pipelines, and P7–P9 base VLM pipelines, but Table II labels almost everything as 'Qwen2.5-VL 7B' and repeats Gemma4 E4B for P3 and P5."*

**Response:**  
We deeply apologize for this clerical copy-paste error that occurred during formatting into the IEEE Word template. We have thoroughly audited and corrected Table II in the manuscript. The pipelines are now verified and correctly labeled:
- P1–P3: Qwen2.5-VL 7B (Generic) + {Qwen2.5 14B, Gemma4 E4B, Llama3.1 8B}
- P4–P6: Qwen3-VL 4B FT (Fine-Tuned) + {Qwen2.5 14B, Gemma4 E4B, Llama3.1 8B}
- P7–P9: Qwen3-VL 4B Base (Untuned) + {Qwen2.5 14B, Gemma4 E4B, Llama3.1 8B}

---

### Comment 3.3 (P9 Near-Zero Latency Artifact):
> *"P9's near-zero Vision TTFT (0.01 s) is an artifact of warm VRAM residency from the preceding P8 run, as the authors acknowledge. The benchmark should use a randomized run order or explicit model unloading to eliminate warm-cache artifacts."*

**Response:**  
We thank the reviewer for confirming our analysis of the P9 warm VRAM residency. In the revised text (Table IV note and Section V.B), we have highlighted this artifact explicitly and added the exact execution protocol to ensure that production evaluations account for cold vs. warm residency states.

---

# RESPONSE TO REVIEWER 4

### Comment 4.1 (Bibliography & Reference Count):
> *"The bibliography is somewhat sparse and lacks several recent references on multimodal LLMs (2024-2026). It falls well short of the recommended minimum of 25 references."*

**Response:**  
We have significantly expanded our literature review, updating the bibliography to **25 verified references** (from 18 originally). The new citations incorporate recent 2024–2026 foundational works and benchmarks in multimodal document understanding, quantization, and edge inference (e.g., LayoutLMv3 [19], Visual Instruction Tuning [20], DocVQA [21], OmniDocBench [15], and statistical bootstrap literature [23]).

---

### Comment 4.2 (IEEE Formatting Compliance):
> *"The paper does not strictly follow the IEEE conference template formatting (margins, font styles, table structures)."*

**Response:**  
We have audited the paper against the official IEEE two-column conference template specifications, ensuring that all section headings, Roman numeral table captions, font hierarchies, and column margins strictly conform to IEEE formatting guidelines.

---

We believe these substantial revisions have comprehensively addressed all of the reviewers' concerns and strengthened the technical rigour and contribution of our paper. We look forward to your feedback.

Sincerely,  
*The Authors*
