# Commercial-licence-clean data and models: GEC and 3-class comment tone

Accessed 2026-12-23. Not legal advice. "Yes/No/Unclear" is a reading of the quoted text for a paid, hosted product.
Quotes marked (s) came through a page-summarising fetch tool; the others were grepped from the raw page, card or PDF.

## Traps found
1. CoEdIT is tagged apache-2.0, but 19,823 of 69,071 public train rows are task "gec". The paper (s): "NUS Corpus of Learner English (NUCLE), the W&I-locness, and the NAIST Lang-8". All three are NC or ruled out. https://arxiv.org/abs/2305.09857 ; counts from train.jsonl at https://huggingface.co/datasets/grammarly/coedit
2. GECToR code is Apache-2.0, but its released weights were fine-tuned on Lang-8, NUCLE, FCE, W&I (GECToR paper, Table 1, https://arxiv.org/abs/2005.12592).
3. Unbabel/gec-t5_small is tagged apache-2.0 but its card lists clang-8 (CC BY-NC-SA) and CoNLL as training data.
4. C4_200M: the corruption models that made it were fine-tuned on Lang-8 then BEA+FCE (https://arxiv.org/abs/2105.13318, sec. 4.1). Google still licenses the edits CC BY 4.0.
5. PIE errorify (MIT): its common insert/delete/replace dictionaries come from the learner parallel corpus (PIE paper A.3: "Commonly deleted words are also obtained from the parallel corpus"; corpora are Lang-8, NUCLE, FCE). https://arxiv.org/abs/1910.02893

## Task 1: GEC data

| Name | Size | Licence | Commercial | Quote | URL |
|---|---|---|---|---|---|
| C4_200M edits | ~200M sentences | CC BY 4.0 (edits); C4 is ODC-BY + Common Crawl ToU | Unclear (licence says yes; provenance above) | "The corruption edits in this dataset are licensed under CC BY 4.0." (s) | https://github.com/google-research-datasets/C4_200M-synthetic-dataset-for-grammatical-error-correction |
| C4 (source text) | - | ODC-BY + Common Crawl ToU | Unclear: database licence only | "We are releasing this dataset under the terms of ODC-BY. By using this, you are also bound by the Common Crawl terms of use" (s) | https://huggingface.co/datasets/allenai/c4 |
| liweili/c4_200m (HF mirror) | 14.9 GB | none stated | Unclear | no licence statement | https://huggingface.co/datasets/liweili/c4_200m |
| CoEdIT | 69.1k train, 1.7k val | apache-2.0 tag | No for GEC rows | see trap 1 | https://huggingface.co/datasets/grammarly/coedit |
| cLang-8 | 2,372,119 en | CC BY-NC-SA 4.0 | No | "distributed for research and educational purposes only" (s) | https://github.com/google-research-datasets/clang8 |
| JFLEG | 754 dev, 747 test | CC BY-NC-SA 4.0 | No | "Attribution-NonCommercial-ShareAlike 4.0" | https://github.com/keisks/jfleg |
| CWEB (low error density) | 13,574 sentences | CC BY-NC-SA 4.0 | No | from search result of the repo README, page not opened | https://github.com/SimonHFL/CWEB |
| PIE synthetic (1BW perturbed) | 9M pairs used by GECToR | repo MIT; no separate data licence | Unclear (trap 5; source 1BW licence not checked) | repo licence MIT (GitHub API) | https://github.com/awasthiabhijeet/PIE/tree/master/errorify |
| Troy-1BW / Troy-Blogs | 1.2M pairs each | repo Apache-2.0; no separate data licence | Unclear: teacher ensemble trained on NC data; Blogs corpus terms not checked | repo licence Apache-2.0 (GitHub API) | https://github.com/MaksTarnavskyi/gector-large |
| WikiAtomicEdits | 13.7M ins + 9.3M del (en) | README licence text is for a different dataset ("Query-wellformedness dataset is licensed under CC BY-SA 4.0") | Unclear; Wikipedia-derived, SA. Edits are not error corrections as such | as left | https://github.com/google-research-datasets/wiki-atomic-edits |
| GitHub Typo Corpus | 350k+ edits, 15+ languages | per source repository | Unclear | "license terms of the individual commits and texts ... follow the terms of the repositories they belong to" | https://github.com/mhagiwara/github-typo-corpus |

No English GEC corpus with real learner errors under CC BY / Apache / MIT was found (one extended search plus the checks above; not exhaustive). No commercially licensed English GEC test set was found either.

### Clean source text for making your own pairs
| Name | Licence | Note | URL |
|---|---|---|---|
| AMI Meeting Corpus | CC BY 4.0 | real spoken English transcripts, meetings | https://groups.inf.ed.ac.uk/ami/corpus/license.shtml |
| LibriSpeech | CC BY 4.0 | read books, not spontaneous speech | https://www.openslr.org/12 |
| People's Speech | CC BY and CC BY-SA subsets | "licensed for academic and commercial usage under CC-BY-SA and CC-BY 4.0"; take CC BY subset | https://huggingface.co/datasets/MLCommons/peoples_speech |
| Common Pile youtube_filtered | CC BY videos, Whisper transcripts | includes lectures and tutorials; card warns of "license laundering and inaccurate metadata"; ASR may silently fix grammar (my inference) | https://huggingface.co/datasets/common-pile/youtube_filtered |

### Synthetic error methods and tools
- Tagged corruption models (Stahlberg & Kumar 2021): https://aclanthology.org/2021.bea-1.4/ . Needs parallel data to train the corruption model, so the NC problem returns unless you hand-write it.
- PIE rule-based noising (Awasthi et al. 2019, appendix A.3): errors per sentence 0-4 with probabilities (0.05, 0.07, 0.25, 0.35, 0.28); types append/verb-form/replace/delete (0.30, 0.25, 0.25, 0.20). Reimplement with your own word lists. https://arxiv.org/abs/1910.02893
- ERRANT (error typing, MIT per GitHub API): https://github.com/chrisjbryant/errant . Its spaCy model licence was not checked.
- Follow-up with LLM-made tagged corruptions (BEA 2024): https://aclanthology.org/2024.bea-1.2/ (search result only, not opened).

### GEC base models (published F0.5 = CoNLL-14 / BEA-2019 test)
All published fine-tuned scores below used NC learner data, so they are ceilings, not what clean data will give.

| Model | Licence | Commercial | Published F0.5 | URL |
|---|---|---|---|---|
| roberta-base | MIT | Yes | GECToR 64.0 / 71.8 (repo, s) | https://huggingface.co/FacebookAI/roberta-base |
| xlnet-base-cased | MIT | Yes | GECToR 65.3 / 72.4 (paper) | https://huggingface.co/xlnet/xlnet-base-cased |
| deberta-v3-base | MIT | Yes | none found for v3. DeBERTa (v1) base tagger BEA-dev 53.38 without synthetic pretraining | https://huggingface.co/microsoft/deberta-v3-base |
| roberta-large | MIT (HF metadata) | Yes | 73.21 BEA test, single tagger, pretrained on Troy + PIE | https://arxiv.org/abs/2203.13064 |
| ModernBERT-base | Apache-2.0 ("weights ... under the Apache 2.0 license") | Yes | none found | https://huggingface.co/answerdotai/ModernBERT-base |
| t5-base | Apache-2.0 | Yes | 65.05 / 69.38 trained on cLang-8 (Rothe et al. 2021) | https://huggingface.co/google-t5/t5-base , https://arxiv.org/abs/2106.03830 |
| flan-t5-base, bart-base | Apache-2.0 | Yes | none collected | https://huggingface.co/google/flan-t5-base |
| grammarly/coedit-large | cc-by-nc-4.0 | No | - | https://huggingface.co/grammarly/coedit-large |
| gotutiyan/gector-* | "Only non-commercial purposes." | No | - | https://huggingface.co/gotutiyan/gector-roberta-base-5k |
| pszemraj grammar-synthesis | cc-by-nc-sa-4.0 and apache-2.0 both tagged, trained on JFLEG | No | - | https://huggingface.co/pszemraj/flan-t5-large-grammar-synthesis |
| prithivida/grammar_error_correcter_v1 | no licence in metadata | No | - | https://huggingface.co/prithivida/grammar_error_correcter_v1 |

Synthetic-only reference point: GECToR (XLNet) after stage I (PIE synthetic only) scored F0.5 49.9 CoNLL-14 test and 33.2 BEA-2019 dev, against 65.3 and 55.5 after all stages (Table 5, https://arxiv.org/abs/2005.12592).

### Three most promising, task 1
1. Own rule-based noiser on AMI + CC BY spoken text; GECToR-style tagger (code Apache-2.0) on roberta-base, deberta-v3-base or ModernBERT-base. Cleanest chain. Expect a large quality gap (see reference point).
2. Add C4_200M pretraining. Much stronger data; carries the trap-4 provenance risk and C4 web-text risk.
3. Error/correction pairs generated by an Apache-2.0 LLM (Qwen3-4B, Qwen2.5-7B-Instruct, Mistral-7B-Instruct-v0.3; licence tags checked on HF) from the clean spoken text, filtered with ERRANT. No published score found for this exact recipe.
For all three: annotate your own test set of real lesson-transcript sentences (with consent).

## Task 2: 3-class tone data

| Name | Size | Licence | Commercial | Quote | URL |
|---|---|---|---|---|---|
| DynaSent R1 | 94,459 train (3-class + mixed), 3,600 dev, 3,600 test | CC BY 4.0 | Unclear: sentences are from the Yelp Academic Dataset | "DynaSent has a Creative Commons Attribution 4.0 International License." | https://github.com/cgpotts/dynasent |
| DynaSent R2 | 18,535 train, 720 dev, 720 test | CC BY 4.0 | Yes, with a smaller caveat (some crowdworker prompts were Yelp sentences) | same | https://arxiv.org/abs/2012.15349 |
| UCI Sentiment Labelled Sentences | 3,000; binary | CC BY 4.0 | Unclear: sentences from IMDb/Amazon/Yelp; no neutral | "licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license" | https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences |
| GoEmotions | 43,410/5,426/5,427 (simplified) | Apache-2.0 | Unclear: Reddit user text; map 27 emotions to 3 classes | card links "Apache License 2.0" (repository licence) | https://huggingface.co/datasets/google-research-datasets/go_emotions |
| TweetEval sentiment | 45,615/2,000/12,284 | CC BY 3.0 + Twitter ToS | Unclear | "All of the datasets require complying with Twitter Terms Of Service"; X agreement bars using X content "to fine-tune or train a foundation or frontier model" | https://huggingface.co/datasets/cardiffnlp/tweet_eval , https://docs.x.com/developer-terms/agreement |
| SST-2 / SST-5 | 67,349 / 11,855 | unknown | Unclear: no licence; Rotten Tomatoes text | SST-2 card: "Unknown." | https://huggingface.co/datasets/stanfordnlp/sst2 |
| Rotten Tomatoes (MR) | - | unknown | Unclear | licence "unknown"; Cornell page states only a citation request (s) | https://www.cs.cornell.edu/people/pabo/movie-review-data/ |
| IMDB (Maas) | 25k+25k labelled, binary | none stated | Unclear to No | IMDb terms: may not be "exploited for any commercial purpose" (s) | https://www.imdb.com/conditions , https://ai.stanford.edu/~amaas/data/sentiment/ |
| Yelp Open Dataset / yelp_review_full | 650k/50k on HF | Yelp Dataset Terms, updated 2023-07-07 | No | "B. use the Data in connection with any commercial purpose;" (in the may-not list) | https://s3-media0.fl.yelpcdn.com/assets/srv0/engineering_pages/f64cb2d3efcc/assets/vendor/Dataset_User_Agreement.pdf |
| Amazon polarity / reviews | 3.6M/400k | HF card "Apache License 2.0" (third-party label) | Unclear to No | Amazon conditions limit use to "non-commercial use" and bar "data mining" | https://huggingface.co/datasets/fancyzhx/amazon_polarity , https://www.amazon.com/gp/help/customer/display.html?nodeId=GLSBYFE9MGKKQXXM |
| Amazon Reviews 2023 | - | none stated | Unclear | page has no licence (s) | https://amazon-reviews-2023.github.io/ |
| EduRABSA (student reviews) | 6,500 | CC BY-NC-SA 4.0 (description; Zenodo metadata says cc-by-nc-4.0) | No | "Attribution-NonCommercial-ShareAlike 4.0" | https://zenodo.org/records/18500517 |
| AIUB teacher-performance ABSA | not collected | CC BY NC 3.0 | No | "CC BY NC 3.0" | https://data.mendeley.com/datasets/b2yhc95rnx/1 |
| RateMyProfessor big set (Mendeley) | page description truncated; search reports ~9.5M | CC BY 4.0 on Mendeley | No in practice: crawled; RMP terms bar scraping and commercial use | "We have crawled almost one million professors' information." | https://data.mendeley.com/datasets/fvtfjyvw7d/2 , https://www.ratemyprofessors.com/terms-of-use |
| Udemy math course reviews | not collected | CC BY 4.0 on Mendeley | Unclear: collected from Udemy; labels not confirmed | "The data was collected from open reviwes" | https://data.mendeley.com/datasets/ms44sm264s/1 |

No commercially clean, 3-class, human-labelled education-feedback set was found (searched web, Mendeley, Zenodo; not exhaustive).

### Encoders and ready classifiers
| Model | Licence | Note |
|---|---|---|
| microsoft/deberta-v3-base | MIT | encoder |
| answerdotai/ModernBERT-base | Apache-2.0 | encoder |
| FacebookAI/roberta-base | MIT | encoder; DynaSent's baseline uses it |
| distilbert-base-uncased | Apache-2.0 | small encoder |
| MoritzLaurer/deberta-v3-base-zeroshot-v2.0 | MIT | zero-shot. The variants with "-c" in the name (e.g. ...-v2.0-c) are "trained on only commercially-friendly data" (Mixtral synthetic + MNLI + FEVER). Use a -c variant, not the plain one |
| cardiffnlp/twitter-roberta-base-sentiment-latest | CC BY 4.0 | 3-class, trained on tweets (X terms question) |
| nlptown/bert-base-multilingual-uncased-sentiment | MIT | 5-star, trained on product reviews (terms question) |
| lxyuan/distilbert-...-sentiments-student | Apache-2.0 | training set is an aggregate (tyqiangz); upstream licences not checked |
| tabularisai/multilingual-sentiment-analysis | cc-by-nc-4.0 | No |
| siebert/sentiment-roberta-large-english | none in metadata | No (binary anyway) |

No head-to-head 3-class benchmark of these encoders on short education comments was found.

### Three most promising, task 2
1. Own synthetic teacher/student-style comments from an Apache-2.0 LLM, plus a hand-labelled set of real comments (with consent) for test and calibration. Fit deberta-v3-base or ModernBERT-base.
2. Add DynaSent R2 (and R1 if counsel accepts the Yelp provenance). Only human-labelled 3-class set found with a commercial licence.
3. zeroshot-v2.0-c as immediate classifier or pre-labeller while 1 is built.

## CC BY-SA training data: must the model be CC BY-SA?
Unsettled. What the texts say:
- BY-SA 4.0 s.3(b): "if You Share Adapted Material You produce ... The Adapter's License You apply must be a Creative Commons license with the same License Elements". https://creativecommons.org/licenses/by-sa/4.0/legalcode.txt
- Adapted Material is material "derived from or based upon the Licensed Material ... in a manner requiring permission".
- s.2(a)(2): "where Exceptions and Limitations apply to Your use, this Public License does not apply" (e.g. fair use or a TDM exception).
- CC guide: "If AI models or outputs are based on ShareAlike content and they will be shared publicly, following the ShareAlike condition would require AI developers to use the same CC license as the original works." and BY/SA "are triggered only when works or adaptations of works are publicly shared." https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/
The texts do not settle whether weights are Adapted Material. Hosting the model without distributing weights probably does not "Share" the weights (my reading; CC BY-SA has no network-use clause that I saw, and outputs that reproduce source text are a separate question). Safest: keep BY-SA data out of any model that may ship on-device.

## Does labelling with an NC model (distillation) taint the student?
Unsettled; treat as tainted.
- BY-NC-SA 4.0 s.2(a)(1): rights to "reproduce and Share the Licensed Material ... for NonCommercial purposes only; and ... produce, reproduce, and Share Adapted Material for NonCommercial purposes only." Loading a copy of the weights to label data for a paid product is a reproduction for a commercial purpose, if copyright applies to the weights at all (my reading). https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt
- "NonCommercial means not primarily intended for or directed towards commercial advantage or monetary compensation."
- CC guide: "The NonCommercial (NC) restriction applies to all uses requiring permission under copyright." and with NC data "all stages, from copying the data during training to sharing the trained model, must not be for commercial gain." (about data, not teacher models)
- US Copyright Office Part 3 (pre-publication, May 2025): training "may result in model weights that contain copies of works in the training data. If so, then subsequent copying of the model weights ... could also constitute prima facie infringement." https://www.copyright.gov/ai/Copyright-and-Artificial-Intelligence-Part-3-Generative-AI-Training-Report-Pre-Publication-Version.pdf
- The licence says nothing about model outputs or student models. No case law on this was searched.
- vennify/t5-base-grammar-correction is cc-by-nc-sa-4.0 and trained on JFLEG (also NC), so the current tagger has both problems. https://huggingface.co/vennify/t5-base-grammar-correction

## Open legal questions for counsel
1. Are model weights, or a distilled student, Adapted Material of NC/SA teacher weights or data?
2. Does CC BY on C4_200M protect you if Google's corruption models were trained on NC learner corpora?
3. Is reliance on ODC-BY + Common Crawl ToU acceptable for web text (CC's ToS puts the risk on the user)?
4. Does a CC BY label on a dataset cure source-platform terms (DynaSent/Yelp, GoEmotions/Reddit, UCI)?
5. Which jurisdictions' TDM or fair-use exceptions apply (Kaggle training, hosting country, customers)?
6. Is evaluating a commercial model on NC test sets (BEA, JFLEG, CoNLL) itself commercial use?
7. CC BY attribution notices: where they appear in a hosted product.
8. Student and teacher comments: consent and data-protection basis for using them as training or test data.

## Not opened or not verified
- FCE licence text (ilexir page only says download "if you agree to the licence"): https://ilexir.co.uk/datasets/index.html
- Lang-8, NUCLE, W&I terms: taken as ruled out per the brief.
- One Billion Word and Blog Authorship corpus terms; WikEd corpus; MultiGEC.
- Reddit: only the Data API terms page was read (it bars "using User Content to train a machine learning or AI model without the express permission of rightsholders" for API use); GoEmotions predates it. https://www.redditinc.com/policies/data-api-terms
- Udemy terms (403); Yelp dataset landing page (no text returned).
