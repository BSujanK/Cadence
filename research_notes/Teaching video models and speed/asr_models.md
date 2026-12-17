# Open-weight English ASR models for long teaching videos on a laptop CPU/iGPU (state as of December 2026)

Scope notes. All leaderboard WERs are English, normalised (no punctuation or capitalisation), greedy decoding unless stated. RTFx on the Open ASR Leaderboard is audio seconds per second on a datacentre GPU (the paper used an A100; the current repo README says an H200), so RTFx numbers rank models against each other but say nothing about the target laptop. I could not load the live leaderboard (the Space returned only API instructions), so the leaderboard figures come from the paper and from model cards. Anything labelled "secondhand" came from a blog or a search-summary and was not checked against the primary page.

## 1. Which open-weight models lead the Open ASR Leaderboard now, with WER per dataset and RTFx?

### Takeaway
The top of the English table has moved well past Whisper: Cohere Transcribe, IBM Granite Speech, NVIDIA Canary-Qwen and Qwen3-ASR sit at 5.4–5.8% average WER, and a new NVIDIA Nemotron 3.5 Transcribe claims 4.71%. Parakeet TDT 0.6B v2/v3 are about 0.6–1 point worse on average but 10–20x faster on GPU, and Whisper large-v3-turbo is now near the bottom of the open list (7.83%). On the long-form track, Cohere Transcribe (9.73) and Parakeet TDT v3 (10.7) beat Whisper large-v3-turbo (11.0).

### Cited Findings
Short-form English, Open ASR Leaderboard paper (avg WER over 8 datasets; RTFx on A100, batch 64) — [arXiv 2510.06961v4, Table 3](https://arxiv.org/html/2510.06961v4):
- Cohere Labs Transcribe 5.42 WER, RTFx 525
- IBM Granite Speech 4.0 1B 5.52, RTFx 280
- NVIDIA Canary-Qwen 2.5B 5.63, RTFx 418
- IBM Granite Speech 3.3 8B 5.76, RTFx 145
- Qwen3-ASR 1.7B 5.76, RTFx 148
- IBM Granite Speech 3.3 2B 6.00, RTFx 271
- Microsoft Phi-4-Multimodal-Instruct 6.02, RTFx 151
- NVIDIA Parakeet TDT 0.6B v2 6.05, RTFx 3390
- NVIDIA Parakeet TDT 0.6B v3 6.32, RTFx 3330
- NVIDIA Canary 1B 6.50, RTFx 235
- Mistral Voxtral Small 24B 6.62, RTFx 54.1
- CrisperWhisper 6.67, RTFx 84.1
- NVIDIA Canary 1B v2 7.15, RTFx 749
- Distil-Whisper large-v3.5 7.21, RTFx 202
- NVIDIA Parakeet CTC 1.1B 7.40, RTFx 2730
- OpenAI Whisper large-v3 7.44, RTFx 146
- OpenAI Whisper large-v3-turbo 7.83, RTFx 200
- Meta Omnilingual ASR LLM 7B v2 8.14, RTFx 66.0
- Closed reference entries in the same table: Zoom Scribe v1 5.47, ElevenLabs Scribe v2 5.83, AssemblyAI Universal 3 Pro 6.21.

Long-form English, same paper, Table 5 (average of Earnings21/22 and CORAAL subsets; per-dataset values are not given in the paper's table) — [arXiv 2510.06961v4](https://arxiv.org/html/2510.06961v4):
- Cohere Transcribe 9.73 WER (RTFx 418); Parakeet TDT 0.6B v3 10.7 (RTFx 1000); Whisper large-v3-turbo 11.0 (RTFx 148); Canary-Qwen 2.5B 11.2 (RTFx 16.1); Whisper large-v3 11.2 (RTFx 68.6); Distil-Whisper large-v3.5 11.7 (RTFx 156); Parakeet CTC 1.1B 12.9 (RTFx 2790); Parakeet CTC 0.6B 13.7 (RTFx 4383).
- Closed leader on long-form: ElevenLabs Scribe v2 7.32. HF's own blog (21 Nov 2025 snapshot) said closed systems still beat open ones on long-form such as lectures — [HF blog](https://huggingface.co/blog/open-asr-leaderboard).

Per-dataset WER from model cards (greedy, normalised):
- Canary-Qwen-2.5B: AMI 10.18, Earnings22 10.42, GigaSpeech 9.41, LS-clean 1.60, LS-other 3.10, SPGI 1.90, TED-LIUM 2.72, VoxPopuli 5.66, mean 5.63, RTFx 418 — [model card](https://huggingface.co/nvidia/canary-qwen-2.5b)
- Parakeet-TDT-0.6B-v3: AMI 11.31, Earnings22 11.42, GigaSpeech 9.59, LS-clean 1.93, LS-other 3.59, SPGI 3.97, TED-LIUM 2.75, VoxPopuli 6.14, mean 6.34 (metadata 6.32), RTFx 3332.74 — [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
- Cohere Transcribe 03-2026: AMI 8.15, Earnings22 10.84, GigaSpeech 9.33, LS-clean 1.25, LS-other 2.37, SPGI 3.08, TED-LIUM 2.49, VoxPopuli 5.87, mean 5.42, RTFx 524.88 — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
- Qwen3-ASR-1.7B: mean 5.76, AMI 10.56, RTFx 147.93 on the leaderboard; TED-LIUM 4.50, GigaSpeech 8.45, LS clean/other 1.63/3.38 in the card's own table (different normalisation or setup from the leaderboard; not directly comparable) — [model card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- Granite Speech 4.1 2B: mean 5.33, RTFx 231.29; MOSS-Transcribe-preview-2B reported below 5.33; ARK-ASR-3B 5.04 on seven datasets excluding TED-LIUM (not comparable to the 8-set averages); Kyutai STT 2.6B 6.40; Voxtral Realtime (Mini 4B Realtime 2602) 7.68; Whisper large-v3 surpassed by about ten open models — [edgex.exchange summary of a 23 July 2026 snapshot](https://pro.edgex.exchange/en-US/news/article/open-asr-models-2026-whisper-rivals) (secondary source; it says it cannot compare averages across different dataset sets).

Newest entry (secondhand, treat as unverified):
- NVIDIA Nemotron 3.5 Transcribe (30B-A4B speech LLM, ~4.3B active params; dated 28 Oct 2026 by a secondary article) claims 4.71% mean WER over 9 public English leaderboard test sets and first place among open systems; per-dataset WER and RTFx are not on the NVIDIA page — [NVIDIA research page](https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Transcribe/). The company-reported figure is not independently confirmed.
- A search summary of a late-Oct 2026 snapshot lists Nemotron 3.5 Transcribe 5.33 avg WER / RTFx 462 (9th of 61), Qwen3-ASR-1.7B 5.40 / RTFx 819, "IBM Granite Speech 5.0 2B" 5.68 / RTFx 545, Cohere Transcribe 5.77 / RTFx 902, and says the open models sit behind eight closed APIs — source was a web-search summary of third-party blogs (including apidog.com and pinggy.io best-open-source-STT roundups) that I did not open. These numbers conflict with the cards above (e.g. Qwen3-ASR 5.40 vs 5.76; Cohere 5.77 vs 5.42), so they may be a different normalisation or leaderboard revision. Do not use them without checking the live leaderboard.

### Inferences
- The English-only accuracy gap between "best" and Parakeet TDT v2 is about 0.6 WER points (5.42 vs 6.05) on short-form, and about 1 point on long-form (9.73 vs 10.7). Whisper large-v3-turbo is about 1.8 points behind Cohere on short-form and 1.3 on long-form.
- AMI (meeting speech) and Earnings22 are the closest published proxies for noisy multi-speaker or spontaneous speech; TED-LIUM is the closest for lecture speech. The best models differ by 0.3 WER there (TED-LIUM 2.49–2.75 for Cohere, Canary-Qwen, Parakeet v3), so on lecture-style audio the leaderboard gap between Parakeet v3 and the leaders is small.

### Gaps
- Could not read the live leaderboard (dynamic Space) and so have no direct December 2026 table; the newest verified table is the arXiv paper version (date of v4 not confirmed) and cards.
- No per-dataset long-form numbers (Earnings21 vs Earnings22 vs CORAAL) for each model; the paper table gives only averages.
- Leaderboard value for Whisper large-v3-turbo per dataset (TED-LIUM etc.) was not retrieved.
- Nemotron 3.5 Transcribe per-dataset WER and independent verification missing; Granite Speech 5.0 existence not verified on a primary page.

## 2. Word timestamps, confidence scores, long-form audio, and hotword/context biasing

### Takeaway
Parakeet TDT v2/v3 has the most complete feature set for this app: word timestamps in NeMo, local-attention long-form up to 3 hours, and decode-time phrase boosting (GPU-PB) for TDT. The newest LLM-style models differ: Nemotron 3.5 Transcribe has prompt-based entity biasing and word timestamps; Granite 4.1 has keyword-in-prompt biasing and (on the Plus variant) word timestamps; Cohere Transcribe and Canary-Qwen have neither timestamps nor biasing documented.

### Cited Findings
- Parakeet TDT 0.6B v3: word, segment and character timestamps via NeMo `timestamps=True`; up to 24 min with full attention on an A100 80GB, up to 3 h with local attention (`rel_pos_local_attn`, `att_context_size=[256,256]`); 25 European languages with auto language detection; context biasing not mentioned on the card — [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
- NeMo word boosting: GPU-PB (shallow fusion with a phrase tree, no retraining) supports CTC, RNN-T/TDT (`greedy_batch`, `malsd_batch`) and Canary (beam); Flashlight is CTC-only lexicon mode; CTC-WS works with CTC or hybrid transducer-CTC models; the page gives no numeric WER gains — [NeMo docs](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/asr_customization/word_boosting.html)
- onnx-asr returns token-level timestamps and log probabilities on request, supports long-form recognition via VAD (Silero and others), and runs Parakeet v2/v3, Canary v1/v2 and Whisper variants — [onnx-asr README](https://github.com/istupakov/onnx-asr)
- Canary-Qwen-2.5B: trained on audio up to 40 s; longer input may degrade; timestamps and hotword support not mentioned on the card; CC-BY-4.0 — [model card](https://huggingface.co/nvidia/canary-qwen-2.5b)
- Cohere Transcribe 03-2026: internal chunking and reassembly for long audio; no timestamps and no diarisation (the cohere-transcribe-2.0 models add word timestamps); hotwords not mentioned; no automatic language detection — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
- Qwen3-ASR-1.7B: timestamps come from a separate Qwen3-ForcedAligner-0.6B (word or character level, up to 5 min per call, 11 languages); long audio possible with larger `max_new_tokens`; context biasing not mentioned on the card — [model card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- Nemotron 3.5 Transcribe: a CTC adapter gives word timestamps (optionally speaker-attributed); per-request natural-language instruction; supplying an entity list reduces named-entity errors "six-fold on ContextASR-Bench" (vendor claim); recordings up to one hour — [NVIDIA research page](https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Transcribe/)
- Granite Speech 4.1 2B: keyword-list biasing via prompt ("Keywords:" list); the 2B-Plus variant adds word timestamps (`prompt_mode="word_timestamps"`, segments up to 5 min, ASR up to 9 min). Sources disagree on whether Plus also supports keyword biasing — [Granite Speech GitHub / mirrors via search](https://github.com/ibm-granite/granite-speech), [MindStudio blog](https://www.mindstudio.ai/blog/ibm-granite-speech-4-1-asr-models-leaderboard) (not checked against IBM's own card).
- Moonshine v2 is a streaming encoder with sliding-window attention; the project says it matches Whisper large-v3 accuracy on its own benchmark (Medium Streaming 245M params, 6.65% WER vs Whisper large-v3 7.44%) — [Moonshine benchmarks](https://moonshine-voice.readthedocs.io/en/latest/using/benchmarks/), [paper](https://arxiv.org/html/2602.12241)

### Inferences
- For an app that needs word-level confidences, only the transducer or CTC models expose per-token probabilities in a straightforward way (onnx-asr documents this); the LLM-decoder models (Canary-Qwen, Cohere, Qwen3-ASR, Granite) generate text autoregressively, so confidences would have to come from token log-probs of the decoder, which I did not find documented for any of them. This is my inference, not a sourced claim.
- Parakeet TDT's phrase boosting (GPU-PB) is documented with CUDA-graph options; whether it runs efficiently on CPU in NeMo or in ONNX exports was not found. Treat hotword biasing on a CPU-only Parakeet path as unproven.

### Gaps
- NeMo confidence-estimation features (word/token confidence for TDT) not checked on a primary page.
- No source confirming hotword biasing works in sherpa-onnx or onnx-asr for Parakeet (sherpa-onnx has hotword support for some transducers, but I did not verify it for NeMo TDT).
- Granite 4.1 Plus keyword-biasing conflict unresolved; Voxtral and Kyutai feature details (timestamps, biasing) not retrieved.

## 3. Measured CPU and Intel iGPU speed; can Parakeet/Canary run via ONNX or OpenVINO on CPU?

### Takeaway
Yes: Parakeet TDT v2/v3 run on CPU via ONNX int8 (onnx-asr, sherpa-onnx) and OpenVINO. Reported CPU speeds range from about 10x to 30x real time on desktop-class CPUs, which is roughly equal to or faster than the current Whisper-turbo setup (RTF 0.41, about 2.4x real time) by a large margin. No source gives a figure for an i7-1355U or Iris Xe, and no benchmark of Whisper large-v3-turbo on an Iris Xe was found.

### Cited Findings
- onnx-asr table of RTFx on CPU: NeMo Parakeet v2/v3 36x on a Ryzen 9800X3D, 1.0x on a Cortex-A53; Canary v2 8x on the 9800X3D; also 57x on a T4 and 320x on an RTX 5070 Ti with TensorRT — [onnx-asr README](https://github.com/istupakov/onnx-asr)
- Parakeet TDT 0.6B v3, int8, onnx-asr on an Intel Core Ultra 7 265K CPU (ORT-CPU): 978 ms for a 10 s clip, 1,708 ms for 20 s, 5,011 ms for 60 s; the same author computed RTF about 0.084–0.098 from these. NPU FP32 was 204 / 615 / 818 ms for the same clips; INT8 was slower than FP32 on the NPU — [dev.to write-up](https://dev.to/cibernox/running-asr-for-smart-homes-in-the-npu-of-intel-processors-2iec)
- Third-party wrapper repo claims int8 v3 on CPU: about 29.7x on an i7-12700KF, 17.0x on an i7-4790, 20.3x on English YouTube audio (RTF 0.049); hardware and settings are not fully documented, self-reported — [groxaxo repo, via search results](https://github.com/groxaxo/parakeet-tdt-0.6b-v3-fastapi-openai)
- OpenVINO port of Parakeet TDT 0.6B v2 (FluidInference): on a Core Ultra 7 155H, NPU 37.8x RTFx on LibriSpeech test-clean (avg WER 2.87%), CPU 5–8x, and a PyTorch run on an Arc 140V GPU 19.8x; the card does not describe any result on an Iris Xe, and the benchmark was only short LibriSpeech utterances — [FluidInference card](https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v2-ov)
- NVIDIA's v3 card says it is optimised for NVIDIA GPUs, needs at least 2 GB RAM, and lists a C++ runtime (NeMo-Speech.cpp) with a quantised GGUF; no CPU figures — [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
- Moonshine docs benchmark (against faster-whisper on CPU, with Moonshine's own VAD segmenter): Moonshine Tiny Streaming 69 ms on Linux x86 vs 1,141 ms for Whisper Tiny; Medium Streaming 59 ms on a MacBook Pro vs 11,286 ms for Whisper large-v3. Latency is time to final transcript per phrase, not throughput on long files, and a third-party blog contradicts some of the numbers — [Moonshine benchmarks](https://moonshine-voice.readthedocs.io/en/latest/using/benchmarks/)
- Whisper OpenVINO: an Intel/Lenovo Xeon figure for whisper-large-v3 (OpenVINO FP16 10.42 audio sec/s vs 4.02 for Hugging Face FP16) exists, but nothing for turbo on an Iris Xe — [Lenovo Press PDF, via search](https://lenovopress.lenovo.com/lp2448.pdf)
- Canary-Qwen 2.5B / Cohere Transcribe / Qwen3-ASR cards list GPU-oriented software (NeMo, vLLM, CUDA FlashAttention); Cohere also has a GGUF via transcribe.cpp with Metal, Vulkan and CUDA backends, not an Intel path — model cards linked in section 1.

### Inferences
- The user's current figure is turbo RTF 0.41 (2.4x real time) on the i7-1355U. The nearest published Parakeet int8 CPU numbers are on faster chips (265K: about 10–12x; 12700KF: about 30x), so a 1355U with 2 P-cores and 8 E-cores likely lands somewhere below those. I would guess 4–10x real time, which is an extrapolation, not a measurement; benchmark it.
- A 600M-parameter FastConformer-TDT decoder loop in int8 is much cheaper than Whisper's 809M-parameter autoregressive decoder at beam 5, so a several-times speed-up over Whisper turbo is plausible and consistent with the 20x+ claims above.
- Canary-1B-class and 2.5B LLM-decoder models are 10x+ slower than Parakeet on GPU (RTFx 418 vs 3330) and onnx-asr shows Canary v2 at about a quarter of Parakeet's CPU speed (8x vs 36x), so they are poor fits for an iGPU laptop.
- The Intel NPU on newer Core Ultra chips is fast for Parakeet but the 1355U (13th gen) has no NPU, so the NPU results do not apply.

### Gaps
- No published measurement for an i7-1355U, Iris Xe, or 12-thread CPU for any model.
- No published sherpa-onnx RTF for Parakeet TDT v2 int8 (search found only the repo stub).
- No measurement of Whisper large-v3-turbo via OpenVINO on an Iris Xe iGPU, and no faster-whisper vs onnx-asr head-to-head on the same CPU.
- Nemotron 3.5 Transcribe (30B-A4B) CPU speed unaddressed; its GGUF path suggests CPU is possible but a 30B MoE at about 4B active parameters is very unlikely to match Parakeet on 16 GB RAM (inference).

## 4. Evidence on lecture and classroom audio, and domain fine-tuning gains

### Takeaway
There is no big benchmark of lecture or classroom ASR for the new models; published evidence is small and mixed. TED-LIUM (lecture-style talks) is nearly saturated at 2.5–2.8% WER for the leaders, while AMI-style meeting and classroom speech stays at 8–11%. Fine-tuning gains reported for lecture data are real but modest and sometimes negative, and sizeable in only one single-speaker Parakeet case study.

### Cited Findings
- TED-LIUM WER: Cohere 2.49, Canary-Qwen 2.72, Parakeet v3 2.75 (cards in section 1). The user's local measure is 4.16% (turbo) and 4.45% (small.en) on a 33-minute subset, which is not comparable to the leaderboard's normalisation. Qwen3-ASR's own card reports TED-LIUM 4.50 — [model card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- AMI WER: Cohere 8.15, Canary-Qwen 10.18, Qwen3-ASR 10.56, Parakeet v3 11.31 (cards in section 1).
- Whisper-large-v2 on 292 classroom recordings: teacher-speech WER 0.26 → 0.28 after filtering to teacher-labelled spans; English-only 0.160 → 0.213 — [search result summary of arXiv 2505.09972 / 2505.10879](https://arxiv.org/pdf/2505.09972v1) (I did not open the paper; confirm which paper this came from).
- A wav2vec2 paper on NCTE (2,128 elementary maths classrooms) reports continued pretraining cut WER by up to 40% relative to the unadapted model — [search result, NSF PAR](https://par.nsf.gov/servlets/purl/10499496) (not opened; not Whisper).
- Whisper on lecture audio, 5–10 h of fine-tuning data (UIC study): WER 0.230 → 0.183 at 500 steps in one experiment; in a second experiment WER got worse than baseline at some checkpoints (0.292 baseline vs 0.309 at 250 steps) — [UIC PDF](https://aseeilin2024.uic.edu/wp-content/uploads/sites/991/2024/03/less-is-more-efficiently-fine-tuning-whisper-foreducational-content.pdf) (from a search snippet)
- Whisper-small fine-tuned on about 10 h of live lecture recordings: 4.53% WER vs 5.51% for Whisper-medium and 5.78% for large-v2 (RIT thesis; small test set) — [RIT thesis](https://repository.rit.edu/theses/12081) (from a search snippet)
- Whisper base.en on OpenCourseWare lectures: frozen 11.98% WER; decoder fine-tuning at 20 h and 40 h 9.79% and 9.67%; for earnings calls full fine-tuning at 20 h was slightly worse than frozen — [arXiv 2407.17874](https://arxiv.org/pdf/2407.17874) (from a search snippet)
- Parakeet TDT 0.6B v2 full fine-tune on one speaker's read-aloud phone recordings: tech-sentence error 7.53% → 4.01% and target-term recall 65.1% → 79.6%; training hours not retrieved; single speaker — [Fritter-ASR card](https://huggingface.co/Fritter-ASR/Fritter)
- NVIDIA marketing FAQ claims a few hundred hours of domain audio cuts specialised-vocabulary WER 30–50%, citing no study; NeMo docs suggest learning rates 1e-4 to 1e-5 for domain adaptation — [NVIDIA FAQ](https://perspectives.nvidia.com/nemotron-speech/task/faq/which-speech-recognition-models-handle-medical-terminology-accurately-without-re/), [NeMo fine-tuning docs](https://docs.nvidia.com/nemo/speech/latest/asr/fine_tuning.html) (unverified claim)
- NVIDIA says Nemotron 3.5 Transcribe fine-tuning takes 0.5–2.3 GPU-hours per task on one GPU (vendor claim, model size makes a free Kaggle T4/P100 unlikely to fit it) — [NVIDIA research page](https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Transcribe/)

### Inferences
- Because Kaggle's T4/P100 have 16 GB, full fine-tuning of the 0.6B Parakeet is feasible in principle and LoRA on Whisper turbo is feasible; a 2–3B LLM-decoder or the 30B MoE is not practical for full fine-tuning there. This is my reasoning from model sizes, not a sourced statement.
- A fair expectation from the evidence above: tens of hours of matched, hand-corrected transcripts can give a relative WER cut of roughly 10–20% on lecture domain audio (UIC 20% in one experiment, OCW 18% from 20 h), with real risk of regression if the test set is not held out. Vocabulary-specific gains may be larger for glossary terms. For this app, decode-time hotword biasing is cheaper to try first than fine-tuning.
- Switching model gives a larger documented gain on speed than on accuracy: leaderboard accuracy gap between Whisper turbo and Parakeet v3 is 1.5 points short-form in Parakeet's favour (6.32 vs 7.83) and 0.3 long-form (10.7 vs 11.0).

### Gaps
- No lecture or classroom benchmark for Parakeet v3, Canary-Qwen, Cohere or Qwen3-ASR; only TED-LIUM and AMI from the leaderboard.
- No NCTE number for a modern open model; the classroom Whisper study gave teacher-only WER of 0.16–0.28 on a different filter setup.
- Hours-versus-WER curve for Parakeet fine-tuning on lecture or technical speech not found; the Fritter case study gives no hours.
- Search snippets for the UIC, RIT and OCW studies were not opened as full papers; numbers should be checked before quoting.

## 5. Licences

### Takeaway
All the leading candidates allow commercial use; Whisper is MIT, Parakeet and Canary-Qwen are CC-BY-4.0, Cohere, Qwen3-ASR and Granite are Apache 2.0. Nemotron 3.5 Transcribe uses a new OpenMDW-1.1 licence that I did not read.

### Cited Findings
- Parakeet TDT 0.6B v3: CC-BY-4.0, "ready for commercial/non-commercial use" — [model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
- Canary-Qwen-2.5B: CC-BY-4.0, ready for commercial use — [model card](https://huggingface.co/nvidia/canary-qwen-2.5b)
- Cohere Transcribe: Apache 2.0 (repo gated, so accepting terms on Hugging Face is needed) — [model card](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026), [edgex summary](https://pro.edgex.exchange/en-US/news/article/open-asr-models-2026-whisper-rivals)
- Qwen3-ASR-1.7B: Apache 2.0 — [model card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- Granite Speech 4.1 2B: Apache 2.0; Kyutai STT 2.6B: CC-BY-4.0; Voxtral Realtime Mini: Apache 2.0; Whisper large-v3: MIT (1.55B params) — [edgex summary](https://pro.edgex.exchange/en-US/news/article/open-asr-models-2026-whisper-rivals) (secondary source)
- Nemotron 3.5 Transcribe: OpenMDW-1.1 — [NVIDIA research page](https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Transcribe/)
- ONNX re-exports: onnx-asr and other community Parakeet ONNX repos carry CC-BY-4.0 (the soniqo repo shows cc-by-4.0) — [soniqo/Parakeet-TDT-v3-ONNX](https://huggingface.co/soniqo/Parakeet-TDT-v3-ONNX)

### Inferences
- CC-BY-4.0 needs attribution to NVIDIA in the app's credits; Apache 2.0 needs the licence notice. Neither blocks commercial use or local-only processing.

### Gaps
- Did not read the OpenMDW-1.1 text; Voxtral Small/Mini, Moonshine, Canary-1B-flash and distil-whisper licences not verified on primary pages (Moonshine and distil-whisper licence terms in particular are not confirmed here).
- Canary-1B-flash was not separately researched; it is the encoder base of Canary-Qwen per that card, and the paper table lists Canary 1B (6.50) and Canary 1B v2 (7.15, RTFx 749).

## Summary of what the sources suggest for this app (inference, labelled)
- Highest-value candidate: Parakeet TDT 0.6B v3 (or v2 for English-only, 6.05 vs 6.32 short-form) via ONNX int8 or OpenVINO: documented word timestamps, up to 3 h with local attention (NeMo), 10x+ real time on CPU in third-party tests, CC-BY-4.0, 0.6B size that fits Kaggle fine-tuning, and a NeMo phrase-boosting route. Missing evidence: confidence scores via ONNX are only token log-probs (onnx-asr), and biasing on CPU is unproven.
- Best accuracy but poor fit for the laptop: Cohere Transcribe, Canary-Qwen, Granite 4.1, Nemotron 3.5 Transcribe (GPU-oriented, 2–30B params).
- Keep Whisper as the second-listen model: it is the only one in the set with an established faster-whisper/CTranslate2 CPU path and its long-form WER (11.0) is within 0.3 of Parakeet v3 (10.7).
