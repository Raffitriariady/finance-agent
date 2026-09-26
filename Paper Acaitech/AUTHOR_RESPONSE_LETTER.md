# Author Response to Reviewers — WORKING DRAFT

**ICAITech-2026** — *Performance and Accuracy Analysis of Quantized Vision-Language and Language Model Pipelines for Automated Receipt Extraction on Commodity Hardware*

> **Not ready for submission.** OCR-plus-parser and Donut comparison results, the final six-page IEEE Word/PDF manuscript, and any resulting table/section locations remain pending. Bracketed placeholders must be filled with measured results before this letter is sent. Reviewer quotations below follow the earlier response draft; check them against the actual review notices before submission.

Dear Editors and Reviewers,

Thank you for your comments. We have corrected the evaluation rather than retaining the original prompt, metric, and timing asymmetries. Three VLMs now receive the same Stage-1 instruction; all single- and two-stage systems are evaluated on the same three fields and standard information-extraction F1. Paired receipt-level confidence intervals are used for comparisons. A separate controlled latency/VRAM run now includes the three single-stage baselines as well as nine two-stage configurations. All systems claims are restricted to the evaluated RTX 4070, software environment, and CORD-v2 task. Our point-by-point response follows.

## Reviewer 1

**1.1 — Scope: only two receipt fields.**
> “The biggest disadvantage is a very restricted evaluation area, as the results are obtained solely from the tests performed on two receipt fields. As such, it does not demonstrate the overall receipt information extraction capability of the model.”

**Response:** We added `item_names`, scored as normalized exact multiset matches against CORD-v2 `gt_parse.menu[*].nm`, to `total_price` and derived `menu_items_count`. All 12 VLM configurations use this identical three-field metric on the 100-receipt test split (revised Table I). For example, the fine-tuned single-stage VLM obtains `item_names` F1 = 0.8770. We explicitly identify this as a targeted three-field study, not a full-schema CORD-v2 or nTED evaluation.

**1.2 — Latency, VRAM, and reloads.**
> “Besides, the latency analysis doesn't provide an in-depth description of VRAM usage model loading unloading and reload overheads.”

**Response:** We reran 3 single-stage and 9 two-stage configurations on 20 common images, three repetitions each, on a GeForce **RTX 4070** (12 GB) using Ollama 0.34.2. Models are unloaded before each repetition; only the first request afterward is labeled cold (3 per configuration), with the following 57 labeled post-cold. End-to-end wall-clock latency, background GPU-memory samples, per-stage Ollama load durations, and a separate residency diagnostic are recorded. Revised Table II reports cold/post-cold latency and sampled peak VRAM. For instance, the fine-tuned single-stage VLM has 1.581 s post-cold mean and a 4,853 MiB sampled peak, compared with 2.241 s and 10,069 MiB for P6. P1, P3, P4, and P7 show repeated stage reloads in this run; we do not claim a universal GPU memory mechanism from these observations.

**1.3 — F1 calculation and reproducibility.**
> “The authors need to offer a better explanation of how the F1-score is calculated and to lengthen the section on evaluation and fine-tuning to increase reproducibility.”

**Response:** Section III.E now specifies scalar TP/FP/FN accounting (a wrong non-empty value incurs both FP and FN), price/count normalization, exact normalized multiset matching for repeated item names, and equal-weight macro-F1 across three fields. Section III gives the matched Stage-1 prompt, exact Stage-2 template, image preprocessing, generation options, and checkpoint provenance. The public fine-tuned model's training history is taken from its model card; we did **not** reproduce training and therefore describe the measured improvement as associated with CORD-v2 adaptation.

## Reviewer 2

**2.1 — Fair prompting for the generic VLM.**
> “The generic VLM is prompted to produce descriptive prose, while the fine-tuned and base VLMs are asked to produce structured JSON. Its F1 = 0.0000 in Table I therefore reflects both the model's output and the evaluation/prompt design. The generic VLM should be tested with the same target schema.”

**Response:** All three VLMs were evaluated on the same 100 receipts using the identical strict-JSON Stage-1 instruction, same field extractor, and same three-field scorer. The generic single-stage VLM now obtains macro-F1 = **0.8253** [0.7760, 0.8683], rather than the original confounded zero. The descriptive-prompt result is no longer used as its primary baseline. Generic minus untuned base is −0.14 pp with paired 95% CI [−4.13, +3.61] pp; the study does not claim they differ in overall accuracy.

**2.2 — Llama3.1 and fragile parsing.**
> “The conclusion that Llama3.1 is poorly suited for structured extraction is not fully supported. The observed performance loss may be caused by a fragile parsing procedure.”

**Response:** Both architectures now use the same deterministic field extractor, which can read a JSON payload inside markdown fences. All 100 responses in each Llama-based pipeline (P3, P6, and P9) contain parseable JSON, although raw-only JSON compliance differs. Parsing wrappers therefore do not explain their current F1; we report semantic scores separately from format compliance and no longer claim that Llama3.1 is intrinsically unsuited to extraction. P6's three-field macro-F1 is **0.8395** [0.8001, 0.8762], below its own fine-tuned single-stage comparator (0.9284).

**2.3 — OCR-plus-parser and a CORD-specialized baseline.**
> “Add comparison baselines, including an OCR-plus-parser pipeline and a CORD-specialized document-understanding model.”

**Response:** **[PENDING EXPERIMENT — DO NOT SEND THIS PARAGRAPH AS A COMPLETED RESULT.]** We have specified two additional baselines: Tesseract OCR followed by fixed merchant-independent rules, and the public Donut-CORD-v2 checkpoint. The OCR rules are frozen after inspection of the train/validation split. Both systems will be scored using the same test receipts, three target fields, and F1 accounting as the VLM configurations; timing on the same workstation will identify the differing CPU/Transformers backends. Revised Table I includes placeholder rows. Final measured accuracy, latency (if available), and the interpretation of their comparison must be inserted here after the runs. The earlier model-card full-schema score is **not** substituted for this experiment.

**2.4 — Recall saturation from wrong predictions counted only as FP.**
> “A wrong but non-empty prediction is counted as FP but not FN. Under this definition, recall approaches 1.0, and F1 is driven mainly by precision.”

**Response:** We corrected the **primary** evaluation, not only a robustness check: a wrong non-empty scalar value now contributes one FP and one FN. Item names are scored as multisets with FP/FN for unmatched predictions/references. The revised macro-F1 and all confidence intervals were recomputed using this rule (Section III.E and Table I). Claims based on the original saturated-recall metric have been removed.

**2.5 — Statistical uncertainty.**
> “Report confidence intervals, bootstrap analysis, or repeated experiments to demonstrate whether accuracy differences between pipelines are statistically significant.”

**Response:** Table I gives percentile 95% confidence intervals using 1000 receipt-level bootstrap resamples. For matched systems, the same resampled receipt indices are applied to both and confidence intervals are computed on their **difference**. Fine-tuned minus untuned base single-stage macro-F1 is **+10.16 pp [paired 95% CI: +6.21, +15.11]**. Six of nine paired Stage-2 deltas have intervals entirely below zero; the other three are inconclusive. We do not infer significance solely from whether two separate score intervals overlap.

**2.6 — Double-blind anonymity.**
> “If ICAITech uses double-blind review, the Acknowledgment section identifies the authors' institution, grant, and Rector's decree.”

**Response:** The revised Markdown draft omits names and acknowledgments. **[PENDING FINAL WORD/PDF CHECK:]** Verify the conference's anonymity policy and remove identifying author/affiliation/acknowledgment information from the submitted IEEE file if double-blind review still applies. The earlier Word file still contains author-identifying text and is not the final revised submission.

## Reviewer 3

**3.1 — Only total and item count measured.**
> “Only two fields are scored (total_price and menu_items_count). The latter measures only the number of line items, not their content. This is a very narrow evaluation.”

**Response:** We now score `item_names` against the annotated names, in addition to price and count, for all configurations (Table I). `menu_items_count` remains a derived structural field; we do not present the three-field macro-average as the full CORD-v2 benchmark score.

**3.2 — Incorrect P4–P9 table labels.**
> “Table II contradicts Section III.B and Table III. P4-P6 should be fine-tuned VLM pipelines, and P7-P9 base VLM pipelines, but Table II labels almost everything as 'Qwen2.5-VL 7B'.”

**Response:** The revised configuration key defines P1–P3 as generic, P4–P6 as fine-tuned, and P7–P9 as untuned base, each paired in the same Qwen2.5/Gemma4/Llama3.1 Stage-2 order. These labels agree with the experiment records and revised tables. **[PENDING:]** Recheck every identifier after conversion to the final Word/PDF template.

**3.3 — P9 near-zero TTFT due to residency.**
> “P9's near-zero Vision TTFT (0.01 s) is an artifact of warm VRAM residency from the preceding P8 run. The benchmark should use a randomized run order or explicit model unloading to eliminate warm-cache artifacts.”

**Response:** The corrected run randomizes configuration order and image order and unloads models before each repetition, recording the first genuine cold request separately. P9 has 3 cold and 57 post-cold requests, a post-cold end-to-end mean of **2.394 s**, and sampled peak GPU VRAM of **9,678 MiB** (Table II). Its new mean *visible first-token* latency on the 57 post-cold requests is 0.458 s; this stream-based measure is not numerically interchangeable with the old `prompt_eval_duration`-based 0.01 s value. We removed that earlier claim and do not mix timings from the old two-field workload with corrected accuracy results.

## Reviewer 4

**4.1 — Recent literature and reference count.**
> “The bibliography is somewhat sparse and lacks several recent references on multimodal LLMs (2024-2026). It falls well short of the recommended minimum of 25 references.”

**Response:** The revised Markdown bibliography contains 25 references, including LayoutLMv3 [19], Visual Instruction Tuning [20], DocVQA [21], Tesseract [24], and recent model/system literature. **[PENDING FINAL WORD/PDF CHECK:]** Ensure all 25 cited entries are present, correctly numbered, and verified in the six-page submission. No unverified citations will be added solely to reach a count.

**4.2 — IEEE formatting.**
> “The paper does not strictly follow the IEEE conference template formatting (margins, font styles, table structures).”

**Response:** **[PENDING FINAL LAYOUT — do not claim completion yet.]** The corrected results are being condensed into two main tables and transferred to the IEEE Word template. We will inspect the exported PDF against the conference template and the six-page limit (including references), including table captions, fonts, and column widths, before submission.

## Additional scope comment supplied by the authors

> “The study uses one GPU, one runtime, one dataset, and no conventional OCR-plus-parser or document-understanding baseline. The conclusions should therefore be limited to this specific hardware and experimental setting rather than presented as a general deployment recommendation.”

**Response:** We have restricted the Abstract, Discussion, Limitations, and Conclusion to the tested RTX 4070/Ollama configurations, CORD-v2 receipts, three fields, and the specified prompts. The manuscript does not claim a general deployment recommendation or VLM superiority over OCR/document-understanding systems. The two requested baseline experiments are pending and the conclusions will be reconsidered after their results are available.

Sincerely,
*The Authors*
