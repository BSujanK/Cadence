# Small text-task models for a local teaching-video analysis app (claim checking, grammar suggestions, sentiment), as of December 2026

Method note: every number below was read on the linked page in this session unless marked "snippet only" (seen in a search-result summary, page not opened) or "inference" (mine). Pages for LLM-AggreFact, HF cards and arXiv were fetched; several fetches returned partial or summarised text, so exact table values should be re-checked before they go in a report. Not found anywhere: any CPU latency for Qwen3-0.6B..4B, any ModernBERT NLI CPU latency, any speech-specific false-positive study for edit-based GEC.

## 1. NLI / factual consistency (claim vs teacher notes): which checkpoints, what recipe

### Takeaway
The strongest small (0.4B) fact-checking encoders are FactCG-DeBERTa-v3-Large and MiniCheck (DeBERTa/RoBERTa/Flan-T5), at about 75 average balanced accuracy on LLM-AggreFact, but that benchmark measures document-grounded "supported / unsupported", not sentence-level "contradicts the teacher's definition", so it is weak evidence for the app's task. ModernBERT NLI checkpoints exist (tasksource, Apache-2.0) but an independent controlled study found DeBERTa-v3 still ahead on accuracy, with ModernBERT winning on speed. The best published recipe for squeezing an LLM judge into a small model is synthetic claim/document data plus teacher-filtered labels (MiniCheck, FactCG, HalluGuard).

### Cited Findings
LLM-AggreFact leaderboard (page undated; "Avg" column; the page lists 51 models, 23 were extracted; I did not confirm the metric label is BAcc, though the MiniCheck paper and leaderboard blog use BAcc):
- FactCG-DeBERTa-L, 0.4B: Avg 75.6 (CNN 70.1, WiCE 74.2, REVEAL 88.4, ClaimVerify 78.5, RAGTruth 82.3) — [LLM-AggreFact leaderboard](https://llm-aggrefact.github.io/)
- MiniCheck-Flan-T5-L, 0.8B: Avg 75.0 — [LLM-AggreFact leaderboard](https://llm-aggrefact.github.io/)
- Bespoke-MiniCheck-7B: Avg 77.4 — [LLM-AggreFact leaderboard](https://llm-aggrefact.github.io/)
- HalluGuard-4B Avg 75.7, Qwen3-4B backbone Avg 73.8, Granite Guardian 3.3 8B 76.5, MiniCheck-7B 77.4 — [HalluGuard paper](https://arxiv.org/html/2510.00880)
- Larger/general LLMs on the same board: gpt-4o-2024-05-13 75.9, Qwen2.5-72B-Instruct 75.6, Llama-3.3-70B-Instruct 74.5, Claude-3.5 Sonnet 77.2 — [LLM-AggreFact leaderboard](https://llm-aggrefact.github.io/)
- Superseded: the top rows are now 27B-class and proprietary entries (nimble-v4-max 27B 79.5, Clef 27B 79.0, GauntletScore 79.5), so Bespoke-MiniCheck-7B is no longer first; a search summary of arXiv 2505.04847 says the same — [leaderboard](https://llm-aggrefact.github.io/), [snippet only: arXiv 2505.04847](https://arxiv.org/html/2505.04847v2). Several top entries are commercial/closed (no weights), so they are not candidates.
- Not on the extracted leaderboard rows: AlignScore, HHEM, Phi, Gemma — [leaderboard](https://llm-aggrefact.github.io/) (only 23 of 51 rows were extracted, so absence is not proof).
- MiniCheck paper, average BAcc over 10 LLM-AggreFact datasets, no threshold tuning: MiniCheck-FT5 (770M) 74.7, MiniCheck-RoBERTa-L 72.7, MiniCheck-DeBERTa-L 72.6, AlignScore 70.4, T5-NLI-Mixed 61.0, GPT-4 75.3, GPT-3.5 69.6 — [MiniCheck, arXiv 2404.10774](https://arxiv.org/html/2404.10774v1)
- MiniCheck training data: 35K examples for DeBERTa and FT5 (about 14K synthetic plus 21K selected from ANLI); RoBERTa uses only the 14K synthetic. Synthetic data come from GPT-4 via "claim to doc" and "doc to claim" generation that forces multi-sentence reasoning; unsupported examples are made by dropping a sentence — [MiniCheck](https://arxiv.org/html/2404.10774v1)
- MiniCheck-Flan-T5-Large card: MIT licence, "~500 docs/min, depending on hardware" in a code comment (hardware unstated); siblings MiniCheck-RoBERTa-Large 0.4B, MiniCheck-DeBERTa-v3-Large 0.4B, Bespoke-MiniCheck-7B — [HF card](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large)
- FactCG (NAACL 2025, Microsoft): graph-based multi-hop synthetic data (CG2C); claims state-of-the-art average on LLM-AggreFact among comparable-size models and better than GPT-4o; DeBERTa-v3-Large release is 0.4B, MIT, binary labels (num_labels=2), English only, no scores or speed on the card — [FactCG HF card](https://huggingface.co/yaxili96/FactCG-DeBERTa-v3-Large), [snippet only: ACL anthology](https://aclanthology.org/2025.naacl-long.258)
- Vectara HHEM-2.1-Open: 0.1B, Apache-2.0, "unlimited" context, under 600 MB RAM at fp32, about 1.5 s for a 2k-token input on a modern x86 CPU. Card scores (BAcc/F1): AggreFact-SOTA 76.55/66.77, RAGTruth-Summ 64.42/44.83, RAGTruth-QA 74.28/60.00. It is below HHEM-1.0 on AggreFact-SOTA (78.87 BAcc) but above it on RAGTruth. The card does not use LLM-AggreFact — [HHEM card](https://huggingface.co/vectara/hallucination_evaluation_model)
- Vectara-affiliated tables put HHEM-2.1-Open at 62.7 or 59.6 and AlignScore-large (355M) at 59.0 on a different 4-benchmark subset, so figures are not comparable to the 10-11-dataset averages above — [snippet only: arXiv 2501.14883](https://arxiv.org/html/2501.14883v2)
- tasksource ModernBERT-large-nli: 0.4B, Apache-2.0, test accuracy MNLI 0.89, ANLI a1/a2/a3 0.72/0.54/0.55, WANLI 0.77, SNLI 0.94, RTE 0.91, FOLIO 0.71; no latency on card; the "better than Llama 3.1 8B on ANLI and FOLIO" claim is the author's, with no Llama numbers given — [HF card](https://huggingface.co/tasksource/ModernBERT-large-nli)
- tasksource ModernBERT-base-nli: MNLI 0.87, QNLI 0.93, RTE 0.85 (from search summary of card); Apache-2.0; uploaded 20 Dec 2024 — [snippet only: HF card](https://huggingface.co/tasksource/ModernBERT-base-nli)
- ModernBERT vs DeBERTa-v3 under controlled pretraining (French corpus): DeBERTa-v3-based CamemBERTaV2 beat ModernBERT on all three classification tasks, e.g. XNLI 84.82 vs 83.28/83.66; ModernBERT's advantage is speed, and "a significant portion of the speedup comes from engineering optimizations" (unpadding, FlashAttention) — [arXiv 2504.08716](https://arxiv.org/html/2504.08716v1)
- ModernBERT model card says ModernBERT-large is second only to DeBERTa-v3-large on GLUE, while the HF blog says ModernBERT beats DeBERTaV3 on GLUE; the claims conflict — [snippet only: search result summary of ModernBERT card/blog](https://huggingface.co/answerdotai/ModernBERT-base/blob/refs%2Fpr%2F85/README.md)
- MoritzLaurer deberta-v3-large-zeroshot-v2.0: 0.4B, MIT; mean f1_macro over 28 text-classification datasets 0.673 zero-shot (the `-c` commercially clean variant 0.676, deberta-v3-base-zeroshot-v2.0 0.643, base `-c` 0.619). The card gives no MNLI/ANLI scores or latencies; it says DeBERTa-v3 is "a bit slower" than RoBERTa and is the pick for texts of about 400 words or less — [HF card](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0)
- BTZSC (ICLR 2026) zero-shot classification benchmark, macro F1: NLI cross-encoders 0.49-0.60 across 11 models (best deberta-v3-large-nli-triplet 0.60) and "plateau" with size; Qwen3-Reranker-0.6B 0.61; Qwen3-4B 0.65; Qwen3-8B 0.66; Qwen3-Reranker-8B 0.72 — [BTZSC, arXiv 2603.11991](https://arxiv.org/html/2603.11991v1)
- Small LLM judges, fine-tuned: HalluGuard recipe = Qwen3-4B base, LoRA rank 16/alpha 16 on attention and FFN (about 33M trainable params), ORPO beta 0.1, lr 1e-6, 1 epoch, 75,360 preference pairs where the "chosen" answer came from Qwen3-32B and "rejected" from Qwen3-0.6B, consensus-filtered by Llama-3.3-70B and Mistral Large 2; one H100 for about 16 h; no latency reported. Fine-tuned 4B reaches 75.7 vs 73.8 for the raw Qwen3-4B (think mode, authors' prompt) — [HalluGuard](https://arxiv.org/html/2510.00880)
- Industry practice favours fine-tuned NLI DeBERTa cross-encoders over judge LLMs for latency: Luna (DeBERTa-large, starts from NLI weights) and RAGHalu (EMNLP 2024 industry) — [snippet only: search results incl. COLING 2025 industry paper](https://aclanthology.org/2025.coling-industry.34.pdf)
- SHROOM comparison: Qwen-7B best at 0.845 accuracy while much smaller DeBERTa NLI models "remain competitive" — [snippet only: INLG 2026](https://aclanthology.org/2026.inlg-short.4.pdf)
- Phi-4-mini and Gemma 3 as grounding judges: no result found (see Gaps).

### Inferences
- LLM-AggreFact asks "is the claim supported by the document?" with long documents; the app asks "does this sentence contradict a short note?" and flags only contradiction. A binary supported/unsupported model will call neutral (unrelated) pairs "unsupported", which would raise false flags unless a three-way head or a contradiction-only threshold is used. Treat LLM-AggreFact scores as a rough proxy for model quality, not for this operating point.
- The cheapest likely gain is a larger or better-trained encoder of the same family rather than a new family: the user's xsmall (about 22M backbone, from memory, unverified) is far smaller than the 0.4B models in every table above. A DeBERTa-v3-base class student (not benchmarked here) is the untested middle option; there is no published latency for it in the pages read.
- 0.4B encoders on a 1355U would be roughly an order of magnitude cheaper than any 1-4B LLM judge, but I have no measured number; benchmark with ONNX int8 on the target machine. HHEM-2.1's 1.5 s per 2k tokens (about 0.1B) suggests short sentence pairs (under 100 tokens) land in tens of milliseconds, an extrapolation, not a measurement.
- The user's own LLM-teacher results (Qwen2.5-7B 19/19, 0 false flags) are consistent with the literature that LLM judges beat small encoders on hard cases; the distillation gap (67% student vs 75% baseline) points at student capacity or label-noise recipe. Published recipes that worked at 0.4B all used purpose-built synthetic multi-sentence data with hard negatives (MiniCheck, FactCG) rather than only MNLI/WANLI soft labels. Qwen2.5-7B is a generation behind Qwen3; whether Qwen3-4B/8B is a better teacher for contradiction was not found in sources.
- ModernBERT's selling point here is speed with padded batches; for single short sentences on CPU the gain is unproven, and DeBERTa-v3 retains an accuracy edge in the one controlled study found (French, so transfer to English NLI is an assumption).

### Gaps
- No CPU latency for any NLI checkpoint at sentence length (DeBERTa-v3 base/large, ModernBERT, MiniCheck, HHEM) on an i7-1355U or similar.
- No published contradiction-only (3-way) results for MiniCheck/FactCG/HHEM; they are binary.
- tasksource deberta-v3-base-tasksource-nli and MoritzLaurer deberta-v3-large-mnli-fever-anli-ling-wanli cards: the first returned 401, the second was not fetched, so their MNLI/ANLI numbers are not recorded here.
- AlignScore's figure on the current official leaderboard, and Phi-4-mini / Gemma 3 grounding scores, were not found.
- Whether leaderboard "Avg" is BAcc on the page itself was not confirmed.

## 2. Grammatical error correction (closed-class swaps, tagging, spoken transcripts)

### Takeaway
Edit-based tagging (GECToR) remains the right architecture for fast, minimal-edit, low-false-positive CPU use: GECToR-2024 is about 300M parameters, 73.1 F0.5 on BEA-test as a single model. Fine-tuned 9B-27B decoder LLMs now beat it on BEA-test (77.4-78.7 F0.5) but are far too slow for per-sentence CPU use. A 2025 training-schedule trick (adding unedited sentence pairs, then training on correct-only data) directly targets false positives and could be copied for the tagger.

### Cited Findings
- GECToR original (XLNet): CoNLL-2014 65.3, BEA-2019 test 72.4 F0.5 single; ensemble 66.5/73.6 — [GECToR paper](https://arxiv.org/pdf/2005.12592) (via search summary; superseded by 2024 numbers)
- "Pillars of GEC" (BEA 2024, Grammarly): single models GECToR-RoBERTa(L) 62.2 CoNLL / 72.7 BEA; GECToR-2024 66.0 / 73.1; headline ensemble figures 72.8 CoNLL and 81.4 BEA-test, from different ensembles (majority voting of best 7: CoNLL 71.8, BEA 81.4). GECToR-2024 about 300M parameters. No inference speed measured; the paper says speed was not evaluated — [arXiv 2404.14914 HTML v1](https://arxiv.org/html/2404.14914v1), [abstract](https://arxiv.org/abs/2404.14914)
- Same paper, LLMs: fine-tuned Chat-LLaMa-2-7B 67.2 CoNLL / 71.2 BEA, 13B 67.9 / 73.1; zero-shot GPT-4 58.2 CoNLL, GPT-3.5 56.5. Authors say scaling alone did not break through and data quality is likely the limit — [arXiv 2404.14914](https://arxiv.org/html/2404.14914v1)
- Minimal-edit LLM GEC (2025): Gemma 2 9B training-schedule 77.41 BEA F0.5 (P 79.87, R 68.90); Gemma 2 27B 78.70 (P 82.28); GECToR row 73.21 (P 80.70, R 53.39); CoNLL: GECToR 64.00, Gemma 9B 69.24, Mistral-7b-EPO 70.26. Qwen2.5-1.5B and Llama-3.2-3B were used in dataset experiments only (their scores were not extracted) — [arXiv 2506.13148](https://arxiv.org/html/2506.13148v1)
- Same paper's recipe: split each erroneous pair so the corrected sentence also appears as an unedited source=target pair; train on FCE then BEA-train, erroneous-only first then correct-only at lower learning rate to trade recall for precision; very sensitive to learning rate (best 3e-7 in their sweep); SFT with the prompt "correct the following text, making only minimal changes where necessary", greedy decoding — [arXiv 2506.13148](https://arxiv.org/html/2506.13148v1)
- GECToR CPU latency, self-reported community export: roberta-base GECToR, PyTorch 1 thread about 282 ms/sentence, ONNX Runtime about 101 ms/sentence, 20 iterations, CPU not named — [HF model card](https://huggingface.co/letheviet/gector-roberta-base-5k-onnx) (snippet only)
- GECToR tagger is non-autoregressive encoder-only and "less resource-intensive"; original paper reports up to 10x faster than a Transformer seq2seq baseline (beam 12) on a V100 — [Pillars of GEC](https://arxiv.org/html/2404.14914v1), [GECToR paper](https://arxiv.org/pdf/2005.12592) (snippet only for the 10x figure)
- Spoken GEC (Cambridge): cascades ASR, disfluency removal and GEC propagate errors; LLM pipelines inherit ASR errors and over-correction, which matters for education where precision is essential; an end-to-end Whisper-based approach with confidence estimation for edits is proposed; the 2025 Speak & Improve challenge scores by WER and TER — [snippet only: arXiv 2506.18532](https://arxiv.org/html/2506.18532v1), [arXiv 2311.05550](https://arxiv.org/html/2311.05550v2), [arXiv 2412.11985](https://arxiv.org/pdf/2412.11985)
- A 2026 subword-level GECToR adaptation reports 62.4 CoNLL / 61.9 BEA, below original GECToR — [snippet only: ISP RAS 2026](https://ispras.ru/proceedings/docs/2026/38/3-1/isp_38_2026_3_187.pdf)

### Inferences
- The user's ELECTRA-base tagger at 11.6 ms/sentence is already about an order of magnitude faster than the 101 ms ONNX figure for a RoBERTa-base GECToR on one thread, though hardware, thread counts and sentence lengths differ (not comparable like for like). Speed is not the bottleneck; recall on plural errors (20%) is.
- None of the leading general GEC systems is evaluated on disfluent transcripts, and BEA/CoNLL are written essays, so their F0.5 does not predict the user's 1.3% false-flag rate on speech. Ideas supported by the sources: (a) include unedited pairs and a correct-only final stage (2506.13148); (b) put a probability threshold on the predicted edit tag (my recollection is that GECToR exposes keep-confidence and minimum-error-probability knobs; not verified here); (c) strip fillers/repetitions before tagging, as in the spoken-GEC cascades.
- Closed-class-only output is a narrower task than BEA GEC; a 9-27B LLM's 4-5 F0.5 point lead on BEA is unlikely to be worth the CPU cost for it. A small decoder (0.5-3B) could serve as an offline teacher/relabeller, but no source evaluated that for tagging distillation.

### Gaps
- No Qwen- or DeBERTa-encoder GECToR variants with scores; the Pillars paper's table gave no DeBERTa/XLNet numbers in the excerpt read.
- No source on false-positive rates of GEC on ASR transcripts or on plural-error recall, and no source for flan-T5-GEC / grammarly CoEdIT numbers (not searched successfully).
- No measured CPU latency for any 2025-2026 GEC model on a laptop CPU.

## 3. Sentiment / feedback classification (short educational comments, neutral class)

### Takeaway
Sentiment is the easiest of the zero-shot text-classification families (median macro F1 about 0.88-0.90 for strong models), and a fine-tuned RoBERTa-class encoder typically wins on in-domain educational data; the neutral class is the persistent weak spot for zero-shot LLMs and for any model. I found no public student-feedback benchmark with reported neutral-class F1 that I could open; evidence is mostly snippet-level.

### Cited Findings
- BTZSC sentiment macro F1: Qwen3-Reranker-8B 0.92, deberta-v3-large-nli-triplet 0.90, Qwen3-8B 0.90, Qwen3-4B 0.88, gte-large-en-v1.5 0.85, bart-large-mnli 0.84, all-MiniLM-L6-v2 0.35; strong embedding models give the best accuracy-latency trade-off, gte-reranker-modernbert-base is the one efficient reranker; large LLMs fall outside the efficient region — [BTZSC](https://arxiv.org/html/2603.11991v1)
- cardiffnlp/twitter-roberta-base-sentiment-latest: RoBERTa-base, about 124M tweets (2018-2021) then TweetEval sentiment, labels negative/neutral/positive, CC-BY-4.0; the card gives no macro-F1 and no neutral guidance — [HF card](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
- Student-feedback transformers: a Philippine five-year student-feedback study found Twitter-RoBERTa best (88% accuracy, best macro-F1); a computing-course reflections study notes words like "problem" make neutral labels ambiguous; an e-learning study had fine-tuned RoBERTa best (F1 0.84) while zero-shot Gemma 9B struggled with neutral — all snippet only, individual pages not opened — [snippet only: search results incl. RANLP 2025](https://aclanthology.org/anthology-files/pdf/ranlp/2025.ranlp-1.71.pdf), [arXiv 2301.08826 review](https://arxiv.org/pdf/2301.08826)
- General three-way sentiment: fine-tuned ELECTRA-base 79.14 macro-F1, zero-shot GPT-4o-mini 79.41, combined 82.50, fine-tuned GPT-4o 86.99 — [snippet only: arXiv 2501.00062](https://arxiv.org/html/2501.00062v2)
- SetFit: with 8 labelled examples per class it is competitive with fine-tuning RoBERTa-large on the full 3k-example Customer Reviews sentiment set; order of magnitude faster to train than PET/PEFT; SetFit (RoBERTa-large, 355M) 71.3 on RAFT — [SetFit README/blog via search](https://github.com/huggingface/setfit), [HF blog](https://huggingface.co/blog/setfit) (snippet only)
- A SetFit sentiment run reported F1 73% on three-class Arabic hotel reviews — [snippet only: arXiv 2511.15291](https://arxiv.org/pdf/2511.15291v1)

### Inferences
- The user's frozen-feature model (macro-F1 0.660; 64% coverage with 86.5% precision) is behind published fine-tuned encoders in the 0.79-0.84 range, but those are different datasets and label definitions, so the gap is directional only.
- Plausible neutral fixes consistent with the sources: fine-tune (not freeze) a 100-150M encoder such as twitter-roberta-base-sentiment-latest on in-domain comments, distil from an LLM-labelled set to enlarge neutral examples, and use calibrated abstention on the middle class. No source I opened tests these on student comments; treat as hypotheses.
- Qwen3-4B zero-shot at 0.88 sentiment F1 (BTZSC) is not better than a fine-tuned small encoder at a fraction of the CPU cost.

### Gaps
- No opened source gives per-class (neutral) F1 for education feedback, or a named public student-feedback dataset with licence. SetFit vs fine-tuned DeBERTa/ModernBERT on a neutral-heavy set was not found.
- Per-dataset sentiment scores in BTZSC Appendix D were not in the portion read (about 56% of the page was read).
- MiniLM+SST2 frozen-feature baselines were not compared against anything published.

## 4. One LoRA-tuned small LLM (Qwen3-1.7B/4B) for all three tasks vs encoders

### Takeaway
There is published evidence that LoRA-tuned Qwen3 models handle fact-checking-style and classification tasks (HalluGuard-4B, a Qwen3 0.6B-8B multi-task fact-checking LoRA study), but I found no source measuring CPU latency for Qwen3 0.6B-4B on a laptop, so the latency comparison below is reasoning, not data.

### Cited Findings
- LoRA fine-tuned Qwen3 (0.6B to 8B) multi-task on claim detection, evidence re-ranking and stance detection beat zero-shot, few-shot and non-LLM baselines (macro-F1; not LLM-AggreFact) — [snippet only: Factiverse, arXiv 2601.11293](https://arxiv.org/html/2601.11293v1)
- HalluGuard: LoRA (about 0.81% of parameters, rank 16) on Qwen3-4B lifts LLM-AggreFact average from 73.8 to 75.7 — [HalluGuard](https://arxiv.org/html/2510.00880)
- BTZSC: Qwen3-4B zero-shot 0.65 average macro F1, "LLMs become competitive from about 4B parameters" per a secondary summary; a 4-12B instruction-tuned LLM peaks at 0.67; large LLMs are outside the accuracy-latency frontier — [BTZSC](https://arxiv.org/html/2603.11991v1), [snippet only: summary](https://ai-paper-delta.vercel.app/en/papers/2603.11991)
- Compact-encoder study (not NLI/sentiment): a 17M-1B family of encoders; smallest model median request 14 ms on 16 threads versus 728 for a 435M DeBERTa-v3 zero-shot classifier (unit not stated on the page, presumably ms); per-option scoring needs 5-13x more passes — [arXiv 2610.30970](https://arxiv.org/abs/2610.30970)
- llama.cpp LoRA fine-tuning of Qwen3-1.7B GGUF (rank 16, 3 epochs) is documented, with no CPU speeds; one unrelated CPU datapoint, Qwen3.5-35B-A3B at about 7.45 tokens/s generation on a 40-thread server — [Tether QVAC](https://huggingface.co/blog/qvac/fabric-llm-finetune), [snippet only: igllama showcase](https://bkataru.github.io/igllama/showcase/)

### Inferences
- A single LoRA'd Qwen3-1.7B/4B is feasible in training terms on a Kaggle T4/P100 (QLoRA; HalluGuard needed an H100 at 32k context with 4B, so shorter contexts are required), but accuracy gains over a well-trained 0.4B NLI encoder are not guaranteed for three-way contradiction and unlikely for the tagger task (token-level edits are awkward for a generative model and prone to over-correction, see section 2).
- Per-sentence latency: a classification-only LLM reads a prompt (say 100-200 tokens including notes and instructions) and emits one label token; cost is dominated by prefill of 1.7-4B parameters, compared with roughly 20-400M for encoders. By parameter ratio that is one to two orders of magnitude more compute than the encoders, so milliseconds per sentence on a 1355U is unlikely for 4B and doubtful for 1.7B. No number is given because no source measured it; measure with llama.cpp `llama-bench` on the target laptop (recommended by the QVAC results summary only as a general approach).
- The better use of one small LLM is as an offline teacher/relabeller for all three encoders (soft labels for NLI, edit-level labels for GEC, class-balanced neutral examples for sentiment), which matches the user's existing distillation path; the sources show teacher-filtered preference/label data (HalluGuard consensus filtering) improves label quality.

### Gaps
- No Qwen3 0.6B/1.7B/4B CPU latency numbers or int4/int8 numbers on Intel iGPU/CPU were found.
- No source tested one LoRA model on NLI+GEC+sentiment jointly; the closest is Factiverse's three fact-checking subtasks.
- Phi-4-mini and Gemma 3 results on any of the three tasks were not found.
