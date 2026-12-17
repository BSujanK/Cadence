# Public datasets for fine-tuning and evaluating classroom/lecture analysis models (as of December 2026)

Scope: ASR, NLI/claim checking, spoken-English GEC, student-feedback sentiment, teacher gesture detection, end-to-end teaching-feedback benchmarks. Licences are quoted as stated on the cited page. "Not verified" means I could not open a page that states it. Commercial-use judgements are in the Inferences and are not legal advice.

## Lecture/classroom speech datasets with transcripts (ASR, subject vocabulary, Indian English)

### Takeaway
Open, commercially usable lecture-style English speech exists at scale (People's Speech, YODAS, GigaSpeech, AMI, LibriSpeech, Earnings-22, Svarah), but the two most lecture-like clean sets are restricted: TED-LIUM 3 is CC BY-NC-ND 3.0 and the NCTE classroom transcripts are transcript-only, application-gated and carry a "no harm" use clause. For Indian-English technical lectures, NPTEL-derived corpora (NPTEL2020, TIE) are the best fit but have noisy transcripts and unclear or inconsistent licence statements.

### Cited Findings

Classroom corpora
- NCTE Transcripts: 1,660 whole-lesson transcripts of 45-60 minute 4th/5th-grade math lessons from 317 teachers; average 350 turns and 5,733 words per transcript; the paper describes only transcripts as the shared dataset (audio release not stated); transcribed by professional transcribers; 4% of teacher and 21% of student utterances contain [Inaudible]; Harvard IRB #17768 with parent and teacher consent for sharing de-identified data — [ar5iv of arXiv 2211.11772](https://ar5iv.labs.arxiv.org/html/2211.11772)
- NCTE licence/terms: no licence named in the paper; "Users of this data have to agree to never use the data in a way that may cause harm to students and teachers." — [ar5iv of arXiv 2211.11772](https://ar5iv.labs.arxiv.org/html/2211.11772)
- NCTE access: each user fills out a Google Form, then a Google Drive folder is shared; the repo itself is MIT-licensed but the page states no dataset-specific licence; annotations for a "small subset" only (student_reasoning, high_uptake, focusing_question etc.); observation scores and metadata are on ICPSR — [GitHub ddemszky/classroom-transcript-analysis](https://github.com/ddemszky/classroom-transcript-analysis)
- A separate paper claims NCTE has "5000 hours of transcribed classroom speech" with inaccurate transcripts not intended for ASR — [search result summary of an ASR classroom paper, source not opened](https://par.nsf.gov/servlets/purl/10520979); contradicted in scale by the NCTE paper's 45-60 minute x 1,660 lessons (derived roughly 1,245-1,660 h, my arithmetic) — [ar5iv NCTE](https://ar5iv.labs.arxiv.org/html/2211.11772)
- TalkMoves: K-12 math lesson transcripts annotated for teacher and student discursive moves (paper: 567 annotated transcripts); licence stated as "This work is licensed under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License."; public GitHub repo with Coding Manual — [GitHub SumnerLab/TalkMoves](https://github.com/SumnerLab/TalkMoves); paper at [arXiv 2204.09652](https://arxiv.org/abs/2204.09652) (567 figure from search summary of this paper)
- MyST (My Science Tutor): children's conversational speech with a virtual science tutor, roughly 400 h in the usual description (other sources say 470 or 499 h), about 230K utterances from about 10.5K sessions, grades 3-5; LREC-COLING 2024 version specifies CC BY-NC-SA 4.0; LDC lists it under its own agreement (LDC2021S05); commercial licensing via Boulder Learning — [LREC 2024 paper](https://aclanthology.org/2024.lrec-main.1052/), [LDC2021S05](https://catalog.ldc.upenn.edu/LDC2021S05) (details from search summary; pages not opened)
- RealClass: authors state it is the largest and only public classroom speech dataset (synthetic: adult and child speech from other datasets mixed with classroom noise via game engines); release plans, not confirmed released — [arXiv 2510.01462](https://arxiv.org/html/2510.01462v1)
- ICASSP 2024 classroom ASR paper: tuned Whisper reached 9.2% WER on MyST child speech but 54% WER on a harder classroom set (ISAT) — [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/10447428) (figures from search summary; abstract not opened)

Lecture and general ASR sets (ESB/Open ASR leaderboard table; hours train/dev/test)
- LibriSpeech 960/11/11 h, CC-BY-4.0; Common Voice ~1,409 h train, CC0-1.0; VoxPopuli 523 h train, CC0; TED-LIUM 454 h train, CC-BY-NC-ND 3.0; GigaSpeech 2,500 h train, Apache-2.0; SPGISpeech 4,900 h train, "Kensho user agreement"; Earnings-22 105 h train, CC-BY-SA-4.0; AMI 78 h train, CC-BY-4.0. Text notes figures in the prose differ from the table (e.g. Earnings-22 ~119 h) — [HF ESB listing](https://huggingface.co/datasets/hf-audio/esb-datasets-test-only-sorted)
- TED-LIUM 3: 2,351 talks, 452 h, licence CC BY-NC-ND 3.0; talks and text belong to TED Conferences LLC; reported 6.6% or 6.7% WER depending on arXiv version — [OpenSLR 51](https://www.openslr.org/51), [LIUM page](https://lium.univ-lemans.fr/?p=22550), [arXiv 1805.04699](https://arxiv.org/abs/1805.04699v3)
- AMI Meeting Corpus: 100 h of meetings, licence cc-by-4.0 on the HF card; ihm and sdm subsets — [HF edinburghcstr/ami](https://huggingface.co/datasets/edinburghcstr/ami)
- People's Speech: >30,000 h of transcribed English, "licensed for academic and commercial usage under CC-BY-SA and CC-BY 4.0"; subsets clean (CC-BY, ~1.55M rows), clean_sa, dirty, dirty_sa; legal/government proceedings, oral histories, speeches from archive.org; mostly American-accented; training transcripts unverified and some may be ASR output; v1.0 has known alignment problems; test/validation transcripts by paid native American English speakers — [HF MLCommons/peoples_speech](https://huggingface.co/datasets/MLCommons/peoples_speech)
- YODAS (espnet/yodas): 369,510 h across 149 languages; English roughly 29,155 h manual-caption plus 140,697 h automatic-caption (my sums of the listed shards); metadata licence cc-by-4.0, with the statement "We made sure that our dataset only consisted of videos with CC licenses"; "manual caption only indicates that it is uploaded by users, but not necessarily transcribed by a human" — [HF espnet/yodas](https://huggingface.co/datasets/espnet/yodas)
- Granary-v2 (NVIDIA): label manifests under CC BY-SA 4.0; audio must be fetched separately from source corpora, whose licences vary (CC-BY-4.0, CC0-1.0, Singapore Open Data Licence among those listed) — [HF nvidia/granary-v2](https://huggingface.co/datasets/nvidia/granary-v2) (from search summary; page truncated when fetched). Original Granary draws on YODAS, YouTube-Commons and MOSEL and flags that YODAS labels derive from YouTube captions — [arXiv 2505.13404](https://arxiv.org/html/2505.13404v2). Granary covers 25 European languages per its title.

Indian-English technical lectures
- NPTEL2020 Indian English Speech Dataset (AI4Bharat): 15,700 h in 6,253,389 chunks of 3-10 s from 19,500 videos (avg ~40 min); 1.1 TB compressed; licence shown as "Creative Commons" (YouTube CC link, no version named); transcripts not manually annotated (authors assume NPTEL used Google ASR plus corrections); only a 1k "Pure Set" is manually annotated; provided transcripts have WER 0.1451 against the Pure Set; download via scripts, Pure-Set release, or Academic Torrents — [GitHub AI4Bharat/NPTEL2020](https://github.com/AI4Bharat/NPTEL2020-Indian-English-Speech-Dataset)
- TIE (Technical Indian English): about 8,740 h from about 9,800 NPTEL lectures across India (search summary of the TIE authors' paper; also described as ~8K h, ~750 GB on the shorts card) — [arXiv 2307.10587](https://arxiv.org/pdf/2307.10587)
- TIE_shorts: ~70 h, 600K tokens, 9.8K clips of 25-30 s, 331 speakers; train 7.15K / val 986 / test 986; raw and normalised transcripts plus speaker metadata (gender, caste category, native region, speech rate, discipline group, lecture topic). Licence conflict on the same page: card text says "Attribution-ShareAlike 2.0 Generic (CC BY-SA 2.0)", metadata tag says apache-2.0 — [HF raianand/TIE_shorts](https://huggingface.co/datasets/raianand/TIE_shorts)
- Svarah: 9.6 h of transcribed Indian-accented English, 117 speakers, 65 locations in India; licence "This dataset is released under the CC BY 4.0."; gated (accept conditions and share contact info); evaluation benchmark rather than training-scale — [HF ai4bharat/Svarah](https://huggingface.co/datasets/ai4bharat/Svarah)

Current open-model ASR reference points (context for what the data must beat)
- Late-2026 Open ASR Leaderboard snapshots put the best open English models near 5.3-5.5% average WER (Nemotron 3.5 Transcribe 5.33% on an Oct 28 snapshot; Qwen3-ASR-1.7B 5.40% Oct 9; Cohere Transcribe 2B Apache-2.0 5.42% in March 2026; Whisper large-v3 7.16%); averages changed definition (9-set vs older 11-set), so numbers across snapshots are not comparable — [Apidog](https://apidog.com/blog/best-open-source-speech-to-text-models/), [Pinggy](https://pinggy.io/amp/blog/best_open_source_self_hosted_speech_to_text_models/), [MarkTechPost](https://www.marktechpost.com/2026/07/23/best-open-speech-recognition-asr-models-in-2026-wer-languages-latency-and-license-compared/) — secondary sources, leaderboard itself not read — [Open ASR Leaderboard paper](https://arxiv.org/html/2510.06961v3)

### Inferences
- Commercially usable under their stated licences: People's Speech (CC-BY / CC-BY-SA subsets), YODAS (cc-by-4.0 tag; source-video CC licences), AMI (CC-BY-4.0), LibriSpeech, VoxPopuli, GigaSpeech (Apache-2.0), Earnings-22 (CC-BY-SA, share-alike obligations for derivatives), Svarah (CC BY 4.0, but only 9.6 h). Non-commercial or restricted: TED-LIUM (NC-ND), TalkMoves (NC-SA), MyST (NC-SA), NCTE (application plus harm clause, no stated licence), SPGISpeech (user agreement).
- A fine-tuning mix for subject-heavy lecture speech that stays commercial-safe: People's Speech clean + YODAS manual-caption English filtered for lecture-like channels + AMI + NPTEL-derived data after resolving its licence. Filter YODAS and NPTEL transcripts (they are caption-derived); use TED-LIUM, Svarah and a manually checked NPTEL Pure Set only as evaluation material.
- NCTE is large and classroom-real but its transcripts are not ASR-grade (inaudible markers, no confirmed audio), so it suits language-level tasks (talk moves, uptake) more than acoustic fine-tuning.
- "Lecture-style" ASR evaluation: TED-LIUM test, AMI, Earnings-22 and Svarah test cover monologue, meeting, jargon and Indian accent respectively.

### Gaps
- Licence for NCTE audio: not found; whether audio is shared at all is unconfirmed.
- LibriLight/MLS and VoxPopuli full licence pages, MIT OCW and Coursera lecture transcript sets, CSLU kids/classroom corpora: not researched in depth. I did not find an open, teacher-only classroom ASR benchmark with standard splits.
- The NPTEL2020 and YODAS licence versions are not pinned precisely (NPTEL says only "Creative Commons"); NPTEL/YouTube CC terms should be checked per video before commercial use.
- Earnings-21/22 and Open ASR leaderboard per-dataset WER values were not retrieved (leaderboard page returned only API instructions).
- Amount of subject-specific vocabulary (science/maths terms) in each set was not measured.

## Science/education NLI and claim verification (contradiction against teacher notes)

### Takeaway
General NLI training data is mostly permissive (WANLI CC-BY-4.0, MNLI mixed CC-BY/CC-BY-SA/MIT-tagged) with ANLI and SciFact restricted to non-commercial. Science-specific entailment is thin: SciNLI (CC BY-SA 4.0) is NLP-paper-domain, SciFact and Climate-FEVER are claim-versus-evidence sets, and I found no open student-misconception NLI corpus.

### Cited Findings
- WANLI: 102,885 train / 5,000 test English pairs, GPT-3 generated from MultiNLI examples, filtered and labelled by crowdworkers; licence cc-by-4.0; card says a RoBERTa-large reaches 75.40%, and training on WANLI instead of MNLI (4x larger) improves 7 out-of-domain sets, with +11% on HANS and +9% on Adversarial NLI — [HF alisawuffles/WANLI](https://huggingface.co/datasets/alisawuffles/WANLI)
- ANLI: 169,265 rows over three rounds (R1 16,946 / R2 45,460 / R3 100,459 train; dev and test 1,000-1,200 each); licence CC BY-NC 4.0 — [HF facebook/anli](https://huggingface.co/datasets/facebook/anli)
- MultiNLI: ~433k pairs, five genres (government, telephone, fiction, slate, travel); HF tags cc-by-3.0, cc-by-sa-3.0, mit (a fourth tag was cut off in the fetched text) — [HF nyu-mll/multi_nli](https://huggingface.co/datasets/nyu-mll/multi_nli)
- SciNLI: 107,412 sentence pairs from NLP/computational-linguistics papers; test 4,000 and dev 2,000 human-annotated; "licensed with Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)"; follow-up MSciNLI (NAACL 2024) also cc-by-sa-4.0 — [GitHub msadat3/SciNLI](https://github.com/msadat3/SciNLI), [HF MSciNLI](https://huggingface.co/datasets/sadat2307/MSciNLI/blob/main/README.md)
- SciFact: scientific claims with evidence abstracts and rationales; claims train 1,261 / validation 450 / test 300; corpus 5,183 abstracts; "The SciFact dataset is released under the CC BY-NC 2.0." (card also says 1.4K claims, a mismatch with split counts) — [HF allenai/scifact](https://huggingface.co/datasets/allenai/scifact)
- Climate-FEVER: 1,535 claims, 7,675 claim-evidence pairs (5 Wikipedia evidence sentences per claim), single test split, labels SUPPORTS/REFUTES/NOT_ENOUGH_INFO/DISPUTED; licence field "unknown", licensing section "[Needs More Information]" — [HF climate_fever README](https://huggingface.co/datasets/climate_fever/blob/main/README.md)
- ScienceQA: 21.2k multimodal multiple-choice science questions (train 12.7k / val 4.24k / test 4.24k) with grade, topic, skill, lecture and solution fields; licence CC-BY-SA-4.0 — [HF derek-thomas/ScienceQA](https://huggingface.co/datasets/derek-thomas/ScienceQA)
- Student misconception data: an AIME-Con 2025 benchmark of >52,000 student math explanations over 15 questions scored by experts, used in the Kaggle "MAP - Charting Student Math Misunderstandings" competition; later paper says initial release >38,000 and another says 36,695 samples; no licence found — [AIME-Con 2025](https://aclanthology.org/2025.aimecon-wip.3)

### Inferences
- For contradiction detection against teacher notes, a commercially clean training stack is WANLI + MNLI (check the unseen fourth licence tag) + SciNLI (share-alike); ANLI and SciFact are fine for non-commercial evaluation or research.
- None of these sets contain spoken-language or notes-versus-lecture pairs; the domain gap (spoken, elliptical statements versus written sentence pairs) means a small in-domain evaluation built from public lecture transcripts plus public textbook/Wikipedia notes would be needed.
- Misconception data found is math-student-answer based, not teacher-statement based, so it does not directly serve teacher-claim contradiction.

### Gaps
- Climate-FEVER and SciTail licence: unresolved (Climate-FEVER "unknown" on HF; SciTail not searched).
- No education-specific contradiction/teacher-misstatement dataset found; textbook QA sets other than ScienceQA (TQA, OpenBookQA, ARC) not researched.
- MNLI full licence statement (fourth tag) and the exact MIME/MAP licence not retrieved.
- FEVER/VitaminC/DocNLI/SciRIFF-style sets not checked.

## Spoken-English grammar error and disfluency data

### Takeaway
Spoken GEC data is scarce and almost entirely non-commercial: the Speak & Improve Corpus 2025 (audio + GEC, ~55 h manually transcribed) forbids training commercial products, BEA-2019 corpora are non-commercial, Lang-8 is non-commercial research-only. NICT JLE (CC BY-SA 3.0, ~1M words) is the one open spoken-learner corpus found, but it is Japanese-learner, old, and lacks edits per the summary I saw.

### Cited Findings
- Speak & Improve Corpus 2025 (Cambridge University Press & Assessment): ~315 h of L2 learner speech, >45,000 utterances from >7,000 submissions; CEFR holistic level for all; ~55 h manually transcribed with disfluencies and language-error corrections (supports spoken GEC); train/dev/eval splits; access via registration form. Licence terms: "non-commercial research and educational purposes only" (clause 3); no use to "develop, train, fine-tune, evaluate, validate, improve" a commercial product or service (clause 5); no publishing or sharing of models, weights, synthetic datasets, aggregated statistics or benchmarks without Cambridge's prior written consent (clause 4); cannot be used in English language teaching materials (clause 9); no sharing through Hugging Face or GitHub; use only with local LLMs or commercial APIs that do not retain data — [CUP&A dataset page](https://researchdatasets.cambridge.org/datasets/speak-and-improve-corpus-2025); paper [arXiv 2412.11986](https://arxiv.org/pdf/2412.11986v1) and challenge paper [arXiv 2412.11985](https://arxiv.org/pdf/2412.11985)
- BEA-2019 shared task data: W&I+LOCNESS v2.1 (3,700 texts, 43,169 sentences, 801,361 tokens; 3,600 W&I submissions plus 100 LOCNESS native essays), FCE v2.1 (1,244 answers), NUCLE (1,400 essays), Lang-8; "All corpora are subject to similar licences and may only be used for non-commercial purposes."; W&I+LOCNESS and FCE directly downloadable; Lang-8 and NUCLE via online form; best test F0.5: 69.47 (restricted track, UEDIN-MS), 66.78 (unrestricted, LAIX); site notes migration to Codabench (30/01/2026) — [BEA 2019 shared task page](https://www.cl.cam.ac.uk/research/nl/bea2019st/)
- Lang-8 (NAIST): README restricts to research and educational use; commercial users directed to Lang-8 support; terms changed to sell licences for data created after January 2012 — [NAIST Lang-8 README](https://sites.google.com/site/naistlang8corpora/home/readme-en); cLang-8 (Google's cleaned version) is CC BY-NC-SA 4.0 and requires downloading original Lang-8 separately — [GitHub google-research-datasets/clang8](https://www.github.com/google-research-datasets/clang8)
- NUCLE (CoNLL-14): licence covers non-commercial use incl. academic or internal non-profit research; commercial use needs a separate agreement with NUS and a fee — [NUCLE licence PDF](https://www.comp.nus.edu.sg/~nlp/conll14st/nucle_license.pdf)
- NICT JLE Corpus: dialogue-type corpus from the Standard Speaking Test, ~1M words (another source says 1.2M words from 1,281 learners); NICT states use and redistribution are permitted under Creative Commons Attribution-Share-Alike 3.0; latest release 4.1 (2012) — [NICT JLE page](https://alaginrc.nict.go.jp/nict_jle/index_E.html)
- Switchboard (disfluency corpus): LDC catalogue page was down for maintenance when fetched; no terms retrieved — [LDC97S62](https://catalog.ldc.upenn.edu/LDC97S62)

### Inferences
- For a commercial or school-facing product, the only clearly permissive spoken-learner data found is NICT JLE (share-alike). Everything else (S&I, BEA, Lang-8, NUCLE, cLang-8) is research-only; they can serve as non-commercial evaluation/benchmark references but the S&I licence additionally forbids sharing derived models or benchmarks without consent.
- Practical alternative: synthesize spoken-style GEC pairs from a clean permissively licensed spoken transcript (e.g. AMI, People's Speech) with a model that injects errors/disfluencies; that is my suggestion, not a source claim.
- Because the S&I licence bars using the data for commercial training, "small fixes in spoken English" should either use general-purpose instruction models without S&I fine-tuning or accept a non-commercial release of any S&I-trained model (and that release itself needs Cambridge consent).

### Gaps
- Switchboard/Fisher licence and fee: not retrieved (LDC down). Disfluency-specific open sets (e.g. Switchboard-NXT annotations, DisfluencySpeech) not researched.
- Current Lang-8 terms-of-service (the retrieved READMEs date from 2011-2013).
- W&I+LOCNESS has no explicit licence name in the sources found beyond "non-commercial" on the task page.
- Known benchmark numbers for CoNLL-14 and spoken GEC (S&I challenge results) not collected.

## Student feedback sentiment datasets

### Takeaway
The best-matched labelled set is EduRABSA (6,500 education reviews, aspect-level), licensed CC BY-NC-SA 4.0, with source reviews under CC0 and CC BY 4.0. MOOC review corpora exist but I found no verified licences; short free-text feedback comments from schools are not available publicly in quantity.

### Cited Findings
- EduRABSA: 6,500 English tertiary student reviews from 2020-2023 (3,000 course, 3,000 teacher, 500 university); 21,276 sentences and 27,037 aspect-sentiment quadruplets (15,575 positive, 2,762 neutral, 8,700 negative); licensed CC BY-NC-SA 4.0; source reviews CC0 (course, university) and CC BY 4.0 (teacher); GitHub repo plus Zenodo archive (Zenodo notes a newer version exists) — [arXiv 2508.17008](https://arxiv.org/html/2508.17008v1), [GitHub yhua219/edurabsa_dataset_and_annotation_tool](https://github.com/yhua219/edurabsa_dataset_and_annotation_tool), [Zenodo 16935018](https://zenodo.org/records/16935018) (Zenodo and GitHub licence text not opened; the licence line is from the arXiv page summary, where the page does not state a separate dataset licence — treat as to be confirmed on the repo)
- EduRABSA benchmarks: ASC accuracy 0.79 for FAST_LSA_T_V2 (an F1 of 0.58 appears in the table); ASQE F1: T5_base 0.32, Tk-Instruct 0.26, GPT-4.1 0.26 few-shot / 0.18 zero-shot, Llama3.3-70B 0.20 / 0.14, Llama3-8B 0.14 / 0.03; all lower than SemEval Restaurant sets (T5_base 0.42 on Rest15, 0.57 on Rest16) — [arXiv 2508.17008](https://arxiv.org/html/2508.17008v1)
- A 2026 teaching-evaluation-comment study classifies comments by theme and sentiment; it uses a Spanish institutional corpus and a balanced 45,000-comment English corpus checked against an aspect-labelled education dataset; found no sentiment advantage of a frontier model over a cheap model on English; no dataset or code link on the page; paper CC BY 4.0 — [arXiv 2607.11873](https://arxiv.org/abs/2607.11873)
- MOOC review corpora: a 2.4-million-review, five-platform corpus (Gomez et al., Expert Systems with Applications, 2022) and an IEEE DataPort set of 40,906 reviews (Feb 2018-May 2021); no licence found — [arXiv 2201.06967](https://web3.arxiv.org/pdf/2201.06967), [IEEE DataPort](https://ieee-dataport.org/comment/5735) (search results only)

### Inferences
- EduRABSA fits "short student feedback comments" but has a non-commercial licence and a share-alike clause on derivatives; the CC0/CC BY source reviews could be re-annotated independently for a commercially clean set (attribution needed for the CC BY teacher reviews). That option follows from the stated source licences but is not confirmed by the authors.
- Quadruplet extraction is hard (best F1 0.32 on the paper's table); if the app only needs polarity, the ASC numbers (~0.79 accuracy) are the relevant reference.

### Gaps
- Verified licences for Coursera/MOOC review sets and the Hugging Face course-review sets: not found.
- Public datasets of school (K-12) student feedback comments or teacher-evaluation comments: none found.
- General short-text sentiment sets (SST-2, Amazon, tweet sets) and their licences were not researched.

## Teacher gesture and classroom video datasets

### Takeaway
No open, commercially licensed dataset of classroom teacher gestures with downloadable video was found. Gesture-generation corpora (BEAT, TED gesture) are open for research but are not classroom data; classroom-observation video sets are either unreleased, derived from restricted source video, or have no stated licence.

### Cited Findings
- BEAT: 76 h, 30 speakers, 8 emotions, 4 languages (English 60 h; Chinese 12, Spanish 2, Japanese 2); motion capture (75 joints, 120 FPS .bvh), facial blendshapes, 16 kHz audio and text; semantic-relevance scores; repository listed under Apache-2.0; data on Google Drive with a Hugging Face link; avatars shared only after confirming HumanGenerator V3 licence — [GitHub pantomatrix/BEAT](https://github.com/pantomatrix/BEAT); [ECCV 2022 paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670605.pdf). Data licence separate from repo licence is not stated on the page; the arXiv abstract says data will be released for research ([arXiv 2203.05297](https://arxiv.org/abs/2203.05297v1)).
- YouTube/TED Gesture Dataset (Yoon et al.): 1,766 TED videos, avg 12.7 min; 35,685 shots of interest, 106.1 h; distributes poses (ted_raw_poses 80.9 GB, shots-of-interest 13.3 GB, train/val/test speech-motion pairs 1.1 GB) but "We do not provide the videos and transcripts of TED talks due to copyright issues."; repo BSD-3-Clause, no separate dataset licence — [GitHub youngwoo-yoon/youtube-gesture-dataset](https://github.com/youngwoo-yoon/youtube-gesture-dataset)
- TUB-G (teacher gesture benchmark): NLD-TGR model reaches 93.7% accuracy on it (EDM 2025); dataset size, labels and licence not found — [EDM 2025 short paper 53](https://educationaldatamining.org/EDM2025/proceedings/2025.EDM.short-papers.53/index.html)
- TGAD (teaching gesture action dataset): four teaching gesture types, 400 samples, skeleton-based recognition (ST-TGR) — [PMC11054209](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11054209/) (from search summary; licence not checked)
- Nonverbal immediacy dataset (Germany): built from TALIS video, 135 videos, frames labelled by three trained raters; release not stated — [arXiv 2407.17209](https://arxiv.org/pdf/2407.17209)
- Singapore NIE classroom set: 45 recordings, ~69 h; public availability not stated — [arXiv 2506.11143](https://arxiv.org/html/2506.11143v2)
- TeachObs (see benchmarks section) contains a gesture code among its 20 visual codes — [arXiv 2605.30673](https://arxiv.org/html/2605.30673)

### Inferences
- Pose-based gesture classifiers (hand raised, pointing, writing on board) would have to be trained on self-labelled public classroom videos or on small research sets (TGAD, TUB-G) after confirming access; BEAT and TED poses help pretrain skeleton/pose motion models but come from speakers on stage or mocap studios, not teachers facing a class.
- TED talk poses are copyrighted-video derivatives; commercial use of the pose files is not clarified by the repo (BSD-3 covers code).

### Gaps
- Licences and availability of TUB-G and TGAD; whether any teacher-gesture classification dataset allows commercial use: not found.
- Classroom video sets from education research (e.g. TIMSS video, Massachusetts DESE calibration videos, Korean public lessons) are source material for TeachObs; their own terms were not retrieved.
- Gesture benchmarks for video (action recognition on Kinetics-style sets, AVA, hand-gesture datasets like Jester/IPN) not researched.

## End-to-end "teaching feedback" and teaching-quality benchmarks

### Takeaway
TeachObs (2026) is the closest public benchmark for multimodal classroom observation from video, but its licence is not yet stated and release is promised at paper acceptance. MRBench evaluates AI tutors, not recorded human lessons. No benchmark measures end-to-end feedback quality for a teacher-recording analysis tool, including speech, notes consistency and grammar together.

### Cited Findings
- TeachObs: 30 public lesson videos from eight countries (avg ~43 min; 10 from TIMSS 1999 Video Study, 10 Massachusetts DESE calibration, 10 Korean public lessons), 5,158 fixed 15-second scenes, 39 binary codes (20 visual, 19 nonvisual), lesson-level expert narratives in ten categories from three raters; seven researchers produced 210 coder-level files; test split seven lessons and 1,030 reference claims. Redistributes metadata, transcripts and segment specifications, not video frames. Results: segment coding macro F1 text-only best 0.277 (Claude Opus 4.7), text plus mid-frame best 0.510 (Gemini 3.1 Pro Preview), lesson-level coverage best 0.331 (Grok 4.3); adding a single frame improved every model. No dataset-specific licence stated (page shows CC BY-NC-ND 4.0 for the paper); release tied to a persistent identifier at acceptance — [arXiv 2605.30673](https://arxiv.org/html/2605.30673)
- MRBench: 192 conversations and 1,596 responses from seven LLM and human tutors, annotated on eight pedagogical dimensions (mistake identification, mistake location, revealing of the answer, guidance, actionability, coherence, tutor tone, human-likeness); derived from MathDial and Bridge; code at github.com/kaushal0494/UnifyingAITutorEvaluation; licence not retrieved — [arXiv 2412.09416](https://arxiv.org/abs/2412.09416); finding that most LLMs struggle with tutoring dimensions in math — [MBZUAI](https://mbzuai.ac.ae/news/tutors-of-tomorrow-a-new-benchmark-for-evaluating-llms/)
- NCTE annotations (high uptake, focusing question, student reasoning) and TalkMoves labels give turn-level teaching-practice measures usable as feedback targets — [NCTE repo](https://github.com/ddemszky/classroom-transcript-analysis), [TalkMoves repo](https://github.com/SumnerLab/TalkMoves)
- A 2026 benchmark of a teaching-feedback classification protocol (theme and sentiment of evaluation comments, Spanish and English) reports no descriptive advantage of a frontier model over a cheap one for sentiment — [arXiv 2607.11873](https://arxiv.org/abs/2607.11873)

### Inferences
- A usable end-to-end evaluation can be assembled: ASR WER on lecture sets, NLI accuracy on SciNLI/WANLI/SciFact, GEC F0.5 on BEA-style sets (research only), sentiment F1 on EduRABSA, and segment-level macro F1 on TeachObs once released. No single benchmark joins them.
- Low absolute scores on TeachObs (0.28-0.51 macro F1 for the best models) mean gesture and observation targets are still hard even for frontier multimodal models, which matters when setting expectations for a small fine-tuned model.

### Gaps
- TeachObs release status and licence at December 2026 (page promises release at acceptance; repository link is anonymous).
- MRBench and MathDial/Bridge licences.
- Other lesson-quality datasets (CLASS/MQI-scored video sets, TeacherEval-type corpora) not researched.

## Commercial-use summary across all tasks (compiled from the findings above)

### Takeaway
A school-deployable commercial product can train on People's Speech, YODAS (with caveats), AMI, LibriSpeech, GigaSpeech, WANLI, MNLI-family and SciNLI (share-alike). Spoken GEC, classroom talk-move, aspect-sentiment and gesture data are mostly non-commercial, so models trained on them could only be released non-commercially or need permission.

### Cited Findings
- Permissive or commercial-compatible by stated licence: People's Speech (CC-BY / CC-BY-SA) — [HF](https://huggingface.co/datasets/MLCommons/peoples_speech); AMI (cc-by-4.0) — [HF](https://huggingface.co/datasets/edinburghcstr/ami); WANLI (cc-by-4.0) — [HF](https://huggingface.co/datasets/alisawuffles/WANLI); GigaSpeech Apache-2.0, LibriSpeech CC-BY-4.0, VoxPopuli CC0, Earnings-22 CC-BY-SA-4.0 — [HF ESB listing](https://huggingface.co/datasets/hf-audio/esb-datasets-test-only-sorted); SciNLI CC BY-SA 4.0 — [GitHub](https://github.com/msadat3/SciNLI); ScienceQA CC-BY-SA-4.0 — [HF](https://huggingface.co/datasets/derek-thomas/ScienceQA); Svarah CC BY 4.0 — [HF](https://huggingface.co/datasets/ai4bharat/Svarah); NICT JLE CC BY-SA 3.0 — [NICT](https://alaginrc.nict.go.jp/nict_jle/index_E.html)
- Non-commercial or restricted: TED-LIUM CC BY-NC-ND 3.0 — [OpenSLR](https://www.openslr.org/51); TalkMoves CC BY-NC-SA 4.0 — [GitHub](https://github.com/SumnerLab/TalkMoves); ANLI CC BY-NC 4.0 — [HF](https://huggingface.co/datasets/facebook/anli); SciFact CC BY-NC 2.0 — [HF](https://huggingface.co/datasets/allenai/scifact); EduRABSA CC BY-NC-SA 4.0 — [arXiv](https://arxiv.org/html/2508.17008v1); BEA-2019 corpora non-commercial — [BEA site](https://www.cl.cam.ac.uk/research/nl/bea2019st/); Lang-8 research/educational only — [NAIST](https://sites.google.com/site/naistlang8corpora/home/readme-en); Speak & Improve 2025 non-commercial and bars commercial training — [CUP&A](https://researchdatasets.cambridge.org/datasets/speak-and-improve-corpus-2025); MyST CC BY-NC-SA 4.0 — [LREC 2024](https://aclanthology.org/2024.lrec-main.1052/)

### Inferences
- Share-alike licences (SA) require derived datasets to carry the same licence; whether model weights count as derivatives is not settled by any source I read, so legal review is needed before shipping weights trained on SA data.
- The no-private-media constraint is met by all of the above since they are public or consented; NCTE and S&I add consent-based access conditions (NCTE harm clause; S&I bars sharing).

### Gaps
- Unresolved or conflicting licences: Climate-FEVER (unknown), NPTEL2020 ("Creative Commons" without version), TIE_shorts (CC BY-SA 2.0 vs apache-2.0), YODAS (cc-by-4.0 tag vs original CC BY 3.0 content), MNLI (one tag unseen), W&I+LOCNESS (no named licence), BEAT data licence, TeachObs.
- This note is based on search summaries for several items (flagged inline); primary pages for MyST, TIE, Granary-v2 and the classroom ASR papers were not fully read.
