# Unified open-weight multimodal model for a teaching-video analysis app (as of 2026-12-17)

Scope note: research was done with web search and page fetches on 2026-12-17. "Page says" items are quoted or paraphrased from the cited URL. "Inferences" are mine. Anything that may be superseded is flagged. Several 2026 arXiv items were reached only through search snippets and are marked.

## 1. Candidate unified models: sizes, modalities, licences, audio + video together

### Takeaway
Only a few open-weight models take audio and video together and fit near a 16 GB laptop: Gemma 4 E2B/E4B (Apache 2.0, but 30 s audio and 60 s video per call), Qwen2.5-Omni 3B/7B (3B is under a research licence), and MiniCPM-o 4.5 (9B, Apache 2.0). Qwen3-Omni is the strongest on benchmarks but is a 30B-A3B MoE that is far too large for this laptop, and Qwen3.5-Omni appears API-only.

### Cited Findings
- Qwen3-Omni-30B-A3B: Thinker is a 30B-A3B MoE, audio encoder (AuT) about 650M, vision encoder SigLIP2-So400M about 540M; Apache 2.0 for the Instruct, Thinking and Captioner models; takes video frames plus audio extracted from video on a shared 80 ms time base; up to 40 minutes of audio per recording for ASR/understanding. — [Qwen3-Omni Technical Report](https://arxiv.org/html/2509.17765v1)
- Qwen3-Omni HF card: only three 30B-A3B variants (Instruct, Thinking, Captioner), no smaller ones; minimum BF16 GPU memory 78.85 GB for 15 s video, 107.74 GB for 60 s, 144.81 GB for 120 s; vLLM path needed a fork, and `use_audio_in_video` was not available under `vllm serve` (audio and video must be passed separately). The page may have been updated since. — [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
- Qwen3.5-Omni (announced 2026-03-30, report arXiv 2604.15804): The Decoder reports weights were not released and it was API-only with no licence named; some lower-quality secondary sources claim open weights. Unresolved; verify on the official Qwen Hugging Face org. — [search results incl. The Decoder](https://the-decoder.com/?p=33841), [report](https://arxiv.org/abs/2604.15804)
- Qwen2.5-Omni-3B: HF metadata shows about 6B parameters in the safetensors file; licence listed as "qwen-research"; text, image, audio, video input, with `use_audio_in_video` option; minimum BF16 GPU memory 18.38 GB (15 s video), 22.43 GB (30 s), 28.22 GB (60 s), and the page says real usage is at least 1.2x that. — [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)
- Gemma 4 family (E2B, E4B, 12B Unified, 26B A4B, 31B): Apache 2.0; audio only on E2B, E4B and 12B Unified; all models take video as frames; context 128K (E2B/E4B) and 256K (others); **audio max 30 seconds, video max 60 seconds at 1 frame/s**. — [Gemma 4 model card mirror](https://gemma.ai/models/gemma-4/model-card/) (ai.google.dev redirected here), [HF Gemma-4-E4B](https://huggingface.co/google/Gemma-4-E4B)
- Gemma 4 E4B: 4.5B effective, 8B with embeddings, audio encoder about 300M parameters, tasks listed are ASR and speech-to-translated-text; audio costs 25 tokens/s for Gemma 4 versus 6.25 tokens/s for Gemma 3n. — [HF Gemma-4-E4B](https://huggingface.co/google/Gemma-4-E4B), [Google audio guide](https://ai.google.dev/gemma/docs/capabilities/audio)
- MiniCPM-o 4.5: 9B, built on SigLip2, Whisper-medium, CosyVoice2 and Qwen3-8B; image, video, speech, text; Apache 2.0; video up to 10 fps; llama.cpp and Ollama CPU inference claimed; llama.cpp-omni half-duplex speech needs Apple M3/M4/M5 16 GB or an NVIDIA 12 GB GPU; PyTorch NVIDIA path needs at least 28 GB. — [MiniCPM-o 4.5 card](https://huggingface.co/openbmb/MiniCPM-o-4_5)
- MiniCPM-o 4.5 audio-video: one mirrored card reports a 68.5 average on seven time-aligned audio-video benchmarks versus 63.7 for Qwen3-Omni-30B-A3B-Instruct (quantised mirror, not the official card; check the paper). — [search result citing mirror](https://huggingface.co/Edith08/MiniCPM-o-4_5-q4), [paper arXiv 2604.27393](https://arxiv.org/pdf/2604.27393)
- Phi-4-multimodal-instruct: 5.6B, MIT licence, text/image/audio input and text output only; video is not a listed input (multi-image up to 64 frames; Video-MME cited at 16 frames); 128K context; about 40 s audio suggested for good performance, summarisation up to 30 min. — [Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
- Voxtral-Mini-3B-2507: HF metadata about 5B parameters, Apache 2.0, 32k context, transcription up to 30 min, understanding up to 40 min, about 9.5 GB GPU RAM in bf16; audio+text, no video. — [Voxtral-Mini-3B-2507](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507)
- Kimi-Audio-7B-Instruct (open weights April 2025) and Step-Audio 2 mini (Apache 2.0, about 8B, open-sourced 2025-08-29) are audio models without video; Kimi-Audio licence was not confirmed. — [search results: Kimi-Audio repo](https://www.github.com/MoonshotAI/Kimi-Audio), [Step-Audio-2-mini](https://huggingface.co/stepfun-ai/Step-Audio-2-mini)
- Qwen3-VL: dense 2B, 4B, 8B, 32B plus two MoE; 256K native context; text-based timestamp tokens for video; no audio input. — [Qwen3-VL report](https://arxiv.org/pdf/2511.21631v2)
- Qwen3-ASR-1.7B/0.6B and Qwen3-ForcedAligner-0.6B are Apache 2.0 and built on Qwen3-Omni. — [Qwen3-ASR report](https://arxiv.org/abs/2601.21337)
- Not researched in depth (no sources collected): InternVL, SmolVLM2 audio, Gemma 3n benchmark numbers. llama.cpp lists SmolVLM2-256M/500M-Video as its video models. — [llama.cpp multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/multimodal.md)

### Inferences
- Models that take audio and video together AND are feasible on 16 GB: Qwen2.5-Omni-3B/7B (quantised), Gemma 4 E2B/E4B, MiniCPM-o 4.5 (4-bit). Qwen3-Omni is not feasible on this laptop.
- For a lecture video from a fixed camera, the audio stream and sparse frames can be handled in separate passes, so "audio+video in one forward pass" is not needed for any of the core tasks listed.
- The 30 s audio and 60 s video limits on Gemma 4 make it a chunked model, not a long-media model.

### Gaps
- No sources for Gemma 3n benchmark numbers, InternVL, SmolVLM2 audio, or Qwen2.5-Omni-7B memory.
- Qwen3.5-Omni weight availability is unresolved.
- Whether MiniCPM-o 4.5 is the newest omni model as of December 2026 was not checked; anything released after about mid-2026 may be missing.

## 2. Accuracy versus specialists: ASR, NLI, grammar correction, sentiment, gestures

### Takeaway
On ASR, big omni models match or beat Whisper on short clean sets (Qwen3-Omni 1.22/2.48 LibriSpeech WER) but the dedicated ASR leaderboard is led by specialist or ASR-tuned models, and Whisper large-v3-turbo is still best among open models on long-form. For classification (NLI, sentiment), fine-tuned encoders are as good or better than prompted LLMs at 1-2 orders of magnitude lower cost; I found no head-to-head of a LoRA-tuned small LLM against DeBERTa on MNLI. For gestures, video LLMs are weak at finger-level motion.

### Cited Findings
- ASR table (WER, lower better): Qwen3-Omni-30B-A3B-Instruct LibriSpeech clean/other 1.22/2.48; Fleurs-en 2.72; CommonVoice-15 en 6.05; versus GPT-4o-Transcribe 1.39/3.75, Qwen2.5-Omni 1.74/3.45. Whisper not in the table. — [Qwen3-Omni report Table 6](https://arxiv.org/html/2509.17765v1)
- MiniCPM-o 4.5 LibriSpeech test-clean 1.4, test-other 2.8; GigaSpeech 8.5; VoxPopuli-En 6.2. — [MiniCPM-o 4.5 card](https://huggingface.co/openbmb/MiniCPM-o-4_5)
- Qwen2.5-Omni-3B LibriSpeech test-clean 2.2, test-other 4.5; Fleurs en 5.4; MMLU-Pro 40.4; Video-MME 62.0 (no subs). — [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)
- Gemma 4 FLEURS (lower better, metric not labelled on the page): E4B 0.08, E2B 0.09, 12B Unified 0.069; MMLU-Pro E4B 69.4%, E2B 60.0%. No video benchmarks listed. — [Gemma 4 model card mirror](https://gemma.ai/models/gemma-4/model-card/)
- Kimi-Audio LibriSpeech 1.28/2.42 (secondary summary). — [search result](https://www.github.com/MoonshotAI/Kimi-Audio)
- Open ASR Leaderboard paper, short-form English average WER / RTFx: Whisper Large v3 Turbo 7.83 / 200; Whisper Large v3 7.44 / 146; Canary-Qwen-2.5B 5.63 / 418; Granite Speech 4.0 1B 5.52 / 280; Phi-4-Multimodal 6.02 / 151; Voxtral Small 24B 6.62 / 54.1. Qwen2.5-Omni, Qwen3-Omni, Gemma 3n/4 not in the extracted table. — [Open ASR Leaderboard paper](https://arxiv.org/html/2510.06961v4)
- Long-form English: Whisper Large v3 Turbo WER 11.0, RTFx 148; Canary-Qwen-2.5B WER 11.2 but RTFx falls to 16.1; the top open entry was Cohere Transcribe at 9.73; the paper says closed-source models are best on long-form. — [Open ASR Leaderboard paper](https://arxiv.org/html/2510.06961v4)
- HF blog: LLM-decoder ASR models "tend to be slower"; CTC/TDT decoders give 10-100x faster throughput at slightly higher error; Whisper Large v3 is the best open model on long-form. — [HF Open ASR blog](https://huggingface.co/blog/open-asr-leaderboard)
- A July 2026 secondary article says Cohere Transcribe (2B, Apache 2.0) led the leaderboard at 5.42 average WER in March 2026, IBM Granite Speech 4.1 2B 5.33 five weeks later, and some entries are tuned on leaderboard splits. The page returned 403 on fetch; this is from a search snippet only. — [MarkTechPost via search](https://www.marktechpost.com/2026/07/23/best-open-speech-recognition-asr-models-in-2026-wer-languages-latency-and-license-compared/)
- Qwen3-ASR report: the 1.7B model is claimed SOTA among open ASR models; abstract notes that benchmark scores can hide real-world quality differences. — [Qwen3-ASR report](https://arxiv.org/abs/2601.21337)
- Classification, encoder versus LLM: fine-tuned BERT/RoBERTa macro-F1 94.42 to 99.40 on SST-2, AG News, DBPedia, IMDB, equal or ahead of few-shot Claude Sonnet 4.5 except IMDB (RoBERTa 94.84 vs 96.48); encoder cost per 1M requests USD 5-33 versus 192-2700 for LLMs; p50 latency 98-622 ms versus 326-1435 ms. These are prompted frontier LLMs through APIs, not tuned small LLMs. — [arXiv 2602.06370](https://arxiv.org/html/2602.06370)
- Fully fine-tuned Llama3-70B beat RoBERTa-large by 0.7 to 3.8 points on 20NG and MASSIVE; a single consolidated multi-task model matched two separate models. Not sentiment or NLI; 70B model. — [arXiv 2412.08587](https://arxiv.org/html/2412.08587v2)
- DeBERTa-v3-base with LoRA scores about 95.8 on SST-2 and about 90.1 on MNLI-m (RefLoRA paper, averaged over 5 runs); full fine-tuning about 89.9 MNLI. — [RefLoRA, via search](https://arxiv.org/pdf/2505.18877)
- Classification-head fine-tuning beat label generation by 2-3% at Qwen3 0.6B and 1.7B on commonsense multiple-choice tasks (not NLI). — [arXiv 2607.03801](https://arxiv.org/pdf/2607.03801)
- GEC: GECToR-type systems reach about 72.9 F0.5 on BEA-2019 test and about 67 on CoNLL-14 (garbled table, snippet only); few-shot PaLM-62B scored 59.92 on CoNLL-14; a fine-tuned Llama-2-7B reached 0.5530 ERRANT on BEA dev versus 0.5630 for GECToR (XLNet). — [Type-Driven Multi-Turn Corrections](https://arxiv.org/pdf/2203.09136), [Small LMs Improve Giants](https://arxiv.org/pdf/2305.13514), [Multi-Dimensional Evaluation of LLMs for GEC](https://arxiv.org/pdf/2605.07635)
- Gestures: Video-MLLMs including Qwen2.5-VL perform poorly on finger-level motion captioning, partly from sparse frame sampling; hybrid systems pair MediaPipe landmarks with an LLM. — [FingerCap](https://arxiv.org/html/2511.16951v1), [Gestura](https://arxiv.org/pdf/2510.21814), [HandVQA](https://arxiv.org/pdf/2603.26362v1)

### Inferences
- The app's existing weak spots (NLI 75% on a 60-pair test, ELECTRA grammar tagger) are limited by training data and model size, not by architecture. A larger LLM fine-tuned on better NLI data could plausibly beat DeBERTa-v3-xsmall, but I found no source proving this for 1-4B models. A fairer encoder upgrade is DeBERTa-v3-base/large, which sits near 90 on MNLI per the RefLoRA table.
- Short-form LibriSpeech WER for omni models (1.2-2.2) says little about 10-60 min classroom audio; the long-form track shows rankings change and LLM-decoder models slow down.
- MediaPipe's landmark route is probably more reliable and cheaper than asking an LLM to recognise gestures from sparse frames; no head-to-head exists in what I found.
- Sentiment of short comments is a task where a 135M-400M encoder is hard to beat on cost; accuracy gain from an LLM is likely small.

### Gaps
- No Open ASR number for Gemma 4 or Qwen2.5/3-Omni on the leaderboard datasets.
- No sourced BEA-2019/CoNLL-14 F0.5 for any 1-8B instruction-tuned omni model.
- No direct NLI (MNLI/ANLI/FEVER) comparison of LoRA-tuned 1-8B LLM versus DeBERTa-v3.
- No zero-shot MediaPipe versus video-LLM gesture comparison.
- The ELECTRA tagger's metric is single-word fixes at 11.6 ms/sentence; no sourced LLM latency for that task (see section 4 for inference estimates).

## 3. Word-level timestamps and long (30-60 min) media

### Takeaway
None of the omni model cards I read mention word-level timestamps. The Qwen route to timestamps is a separate Qwen3-ForcedAligner-0.6B. Gemma 4 is hard-limited to 30 s audio and 60 s video per call, so a lesson needs chunking; Qwen3-Omni and Voxtral claim 30-40 min of audio per call but are too large (Qwen3-Omni) or audio-only (Voxtral).

### Cited Findings
- Qwen3-Omni report: no mention of word-level timestamps; 40 minutes audio per recording; pretraining max token length 32,768. — [Qwen3-Omni report](https://arxiv.org/html/2509.17765v1)
- Qwen3-ForcedAligner-0.6B: a non-autoregressive timestamp predictor for text-speech pairs in 11 languages, claimed better than the three strongest forced-alignment models. — [Qwen3-ASR report](https://arxiv.org/abs/2601.21337)
- Voxtral Mini and Phi-4-multimodal pages: word timestamps not mentioned. — [Voxtral](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507), [Phi-4-MM](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
- Gemma 4: audio max 30 s; video max 60 s at 1 fps; audio 25 tokens/s so 60 s is 1,500 audio tokens. — [HF Gemma-4-E4B](https://huggingface.co/google/Gemma-4-E4B), [Google audio guide](https://ai.google.dev/gemma/docs/capabilities/audio)
- Qwen3-VL uses textual timestamp tokens for video, 256K native context (1M is a vendor claim). — [Qwen3-VL report](https://arxiv.org/pdf/2511.21631v2)
- OpenVINO GenAI WhisperPipeline uses sliding-window chunking for audio over 30 s; nothing found on word-level timestamps in the pipeline (third-party doc mirrors). — [OpenVINO GenAI Quick Start](https://docs.openvino.ai/2025/_static/download/GenAI_Quick_Start_Guide.pdf)
- Whisper large-v3-turbo has the decoder cut from 32 to 4 layers. — [OpenAI model card](https://huggingface.co/openai/whisper-large-v3-turbo)

### Inferences
- A unified model would still need an external aligner (or Whisper-style timestamping) to give word times, so "one model for everything" does not remove an extra component here.
- Practical lesson handling for any candidate: split audio into 30 s windows with overlap (VAD-guided) and sample video at 0.2-1 fps in under-60 s clips, then merge text. I did not find a published pipeline doing this for omni models.

### Gaps
- Whisper's own word-timestamp support (cross-attention alignment) is not sourced here; Whisper large-v3-turbo's timestamp quality in the current app should be checked locally.
- Could not confirm whether Gemma 4 or MiniCPM-o can emit timestamps with fine-tuning.

## 4. Measured speed on CPU / Intel iGPU, and a 30-minute lesson on 16 GB

### Takeaway
No source gives measured speed for a 2-8B multimodal model on an i7-1355U / Iris Xe. The closest measurements: Gemma 4 E2B/E4B on Intel Lunar Lake (much stronger iGPU than Iris Xe), and a secondary report of Gemma 4 E2B on an i5-1335U Iris Xe at about 21 tokens/s generation. Audio support in llama.cpp has been unreliable for some models, and llama.cpp lists Gemma 4 E2B/E4B, Qwen2.5-Omni 3B/7B and Voxtral as audio-capable.

### Cited Findings
- Google LiteRT-LM table, Windows Intel Lunar Lake: Gemma 4 E2B CPU prefill 435 / decode 30 tokens/s, GPU 3751 / 48; E4B CPU 173 / 17, GPU 1202 / 25; peak memory E4B 9,372 MB (CPU) and 7,147 MB (GPU). Raspberry Pi 5: E4B 51 / 3. — [LiteRT-LM Gemma 4](https://developers.google.com/edge/litert-lm/models/gemma-4)
- Gemma 4 E2B on i5-1335U Iris Xe via llama-bench: Vulkan 359.78 tokens/s prompt, 20.65 tokens/s generation; SYCL 216.67 and 14.91. Secondary blog; could not re-fetch (403). — [Neura Market post, via search](https://www.neura.market/directories/midjourney/blog/devto-5170993)
- A community chart says for 7B models the GPU gives only 1.3x over CPU and CPU ties or beats GPU for models up to 4B; Qwen3-VL 8B via Ollama 5.14 tokens/s (backend unlabelled). — [steveleve benchmark page](https://steveleve.github.io/llm-benchmark-charts.html)
- llama.cpp audio-capable list: Ultravox 0.5, Voxtral-Mini-3B-2507, Qwen3-ASR 0.6B/1.7B, Qwen2.5-Omni 3B/7B, Qwen3-Omni-30B-A3B, Gemma 4 E2B/E4B; Qwen2-Audio has "very poor" results; page says image, audio and video input supported. — [llama.cpp multimodal.md](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/multimodal.md)
- A Hugging Face discussion (undated) said audio for Gemma 4 E2B GGUF in llama.cpp was not working, citing llama.cpp issue 21325; the llama.cpp doc above now lists Gemma 4 under audio, so this may be fixed. — [HF discussion](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/discussions/1)
- MiniCPM-o 4.5 on GPU: bf16 154.3 tokens/s (19 GB), int4 212.3 tokens/s (11 GB); Qwen3-Omni-30B-A3B ran out of memory in bf16, 147.8 tokens/s at int4 (20.3 GB). GPU numbers, not applicable to this laptop. — [MiniCPM-o 4.5 card](https://huggingface.co/openbmb/MiniCPM-o-4_5)
- Whisper.cpp on Core Ultra 7 155H: iGPU offload gave 3-4x realtime-factor improvement over CPU-only RTF of about 0.3. — [Phoronix](https://phoronix.com/news/whisper-cpp-1.8.3-12x-perf)
- Intel notes INT8/INT4 conversion of Whisper large-v3 was slower than FP32 in OpenVINO. — [Intel support article](https://www.intel.com/content/www/us/en/support/articles/000100845.html)
- OpenVINO GenAI lists Qwen2.5-VL, Qwen2-VL, Gemma 3, InternVL, MiniCPM VLMs and Whisper as supported (mirror of SUPPORTED_MODELS.md, not official). — [mirror](https://whitneyfoster.github.io/openvino.genai/docs/supported-models)
- Open ASR long-form: Whisper Large v3 Turbo RTFx 148 versus Canary-Qwen-2.5B 16.1 (GPU leaderboard hardware). — [Open ASR Leaderboard paper](https://arxiv.org/html/2510.06961v4)

### Inferences (my arithmetic, not measured)
- Gemma 4 E4B on audio: 30 min is 1,800 s x 25 tokens = 45,000 audio tokens, in 60 chunks of 30 s. At the Lunar Lake prefill of 173 tokens/s (CPU) that is about 4.3 min, or about 37 s at 1,202 tokens/s (GPU). A transcript of about 4,500 words is perhaps 6,000 tokens; at 17-25 tokens/s decode that is 4-6 min. So a lesson would take roughly 8-11 min of ASR alone on a Lunar-Lake-class machine, before any other task. An i7-1355U with Iris Xe is slower than Lunar Lake; the i5-1335U generation figure (about 21 tokens/s for E2B) suggests E4B near half that, which would put decode alone near 10 min. These need measuring.
- A 7-9B model (Qwen2.5-Omni-7B, MiniCPM-o 4.5) at 4-bit is about 4-5 GB of weights and would decode at roughly 5-8 tokens/s on this CPU/iGPU (extrapolated from the secondary Iris Xe figure and the "GPU is only 1.3x CPU for 7B" chart). Transcribing a 30-min lesson would then take on the order of 15-20 min of decoding. This is an estimate only.
- Whisper large-v3-turbo has a 4-layer decoder and RTFx 148-200 on GPU-class hardware, so it should stay faster than any LLM decoder per audio minute on the same machine. I found no measured RTF for it on Iris Xe.
- Qwen2.5-Omni-3B BF16 needs 18-28 GB even for 15-60 s video, so it must be run quantised; I found no quantised-memory table.

### Gaps
- No measured i7-1355U / Iris Xe numbers for any multimodal 2-8B model, and no OpenVINO GenAI VLM or audio-LLM throughput.
- No source for Gemma 4 audio speed in llama.cpp on CPU.
- Whisper turbo RTF on this CPU/iGPU not found.

## 5. Fine-tuning evidence: multi-task LoRA, LLMs vs encoders, QLoRA on a T4 with audio

### Takeaway
Gemma 4 E2B/E4B is the only candidate with documented small-GPU fine-tuning including audio (Unsloth docs and a Google T4 notebook). Multi-task LoRA works but suffers interference as tasks grow; mitigations exist (gradient projection, block-level LoRA) and per-task adapters avoid interference at the cost of switching adapters. Evidence that fine-tuned small LLMs beat fine-tuned encoders on NLI/sentiment is thin.

### Cited Findings
- Unsloth says it supports vision, text, audio and RL fine-tuning for Gemma 4 E2B, E4B, 26B-A4B and 31B, claims about 1.5x faster training with roughly 60% less VRAM; the notebook list includes a Gemma 4 E2B audio notebook; audio only on E2B/E4B; training loss around 13-15 is described as normal for multimodal models. — [Unsloth Gemma 4 guide](https://unsloth.ai/docs/models/gemma-4/train), [Unsloth notebooks](https://unsloth.ai/docs/get-started/unsloth-notebooks)
- Google has a Gemma 4 E2B/E4B audio fine-tuning notebook that it says runs on a T4, using Transformers and not Unsloth. — [Google audio guide](https://ai.google.dev/gemma/docs/capabilities/audio)
- Phi-4-multimodal Korean ASR SFT: 35K samples on one A100 80GB; unfreezing the audio encoder gave WER 3.54%, LoRA 4 epochs gave 7.19%, LoRA 1 epoch 11.52% (the page calls it a proof of concept). — [Phi-4-multimodal-instruct](https://huggingface.co/microsoft/Phi-4-multimodal-instruct)
- Single shared LoRA suffers negative transfer from conflicting gradients, worse under the low-rank constraint; Ortho-LoRA (gradient projection) claims to recover about 95% of the multi-task to single-task gap with 1/N of the parameters on GLUE. — [Ortho-LoRA](https://arxiv.org/html/2601.09684v1)
- mtLoRA (ICLR 2026) reports multi-task LoRA degrades sharply as task count grows; block-level adaptation gave 91.2% vs 89.0% accuracy. — [arXiv 2603.01526](https://arxiv.org/html/2603.01526)
- Library-of-LoRAs paper describes per-task private adapters as the straightforward option and notes a shared adapter can lose capacity and suffer interference across many tasks. — [arXiv 2405.11157](https://arxiv.org/pdf/2405.11157)
- A consolidated multi-task fine-tuned Llama3-70B matched two separate task models (92.1 vs 91.9 on 20NG). — [arXiv 2412.08587](https://arxiv.org/html/2412.08587v2)
- Encoders (BERT-family) match or beat prompted LLMs on SST-2 and AG News at far lower cost (see section 2). — [arXiv 2602.06370](https://arxiv.org/html/2602.06370)
- Fine-tuned smaller LLMs significantly outperform zero-shot LLMs on text classification; DeBERTa V3 included among fine-tuned baselines (sentiment, stance, emotion, not NLI). — [arXiv 2406.08660](https://arxiv.org/pdf/2406.08660)
- Voxtral-Mini-3B takes about 9.5 GB in bf16, so inference tests fit a 16 GB T4 but 5B-class training would need QLoRA. — [Voxtral card](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507)

### Inferences
- A 16 GB T4 (no bf16, no flash-attention 2) can plausibly QLoRA Gemma 4 E2B/E4B with short audio clips because Unsloth and Google both document it; Qwen2.5-Omni-7B and MiniCPM-o 4.5 (9B) would be tight and I found no documented recipe. Qwen3-Omni (30B) cannot be trained on free Kaggle GPUs.
- With 5-6 tasks of very different output formats (transcripts, labels, token tags, gesture labels), a single adapter risks interference; per-task adapters on one frozen backbone avoid it and swap in milliseconds to seconds, but do not reduce the number of forward passes.
- Mapping the tasks: token-level grammar tagging and NLI/sentiment classification suit classification heads; ASR needs audio tokens through the full LLM. A single generative model is a poor fit for the 11.6 ms/sentence grammar tagger.

### Gaps
- No multi-task LoRA study combining audio ASR with text classification and grammar tasks on a 2-8B omni model.
- No fine-tuned 2-8B LLM versus DeBERTa-v3 on MNLI or sentiment found.
- Unsloth audio support for MiniCPM-o and Qwen2.5-Omni not verified; Kaggle weekly-hour feasibility not quantified.

## 6. Overall verdict: one model versus hybrid

### Takeaway
The evidence supports a hybrid: keep a dedicated ASR model, MediaPipe for gestures and a small encoder for classification, and use at most one small LLM (Gemma 4 E2B/E4B or Qwen3-class 1-4B text) with swappable task adapters for text-reasoning tasks. A single fine-tuned omni model would very likely be slower on this laptop and not clearly more accurate. This is my judgement from the sources below, not a published result.

### Cited Findings
- LLM-decoder ASR models are slower than CTC/Whisper-style models, and long-form rankings differ from short-form. — [Open ASR Leaderboard paper](https://arxiv.org/html/2510.06961v4), [HF blog](https://huggingface.co/blog/open-asr-leaderboard)
- Gemma 4 audio is limited to 30 s per call and 25 tokens per second; E4B decodes at 17 tokens/s on Lunar Lake CPU. — [HF Gemma-4-E4B](https://huggingface.co/google/Gemma-4-E4B), [LiteRT-LM](https://developers.google.com/edge/litert-lm/models/gemma-4)
- Qwen3-Omni, the strongest open omni model in the sources, needs about 79-145 GB at BF16 for 15-120 s video. — [Qwen3-Omni card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
- Encoders match or beat prompted LLMs on classification at 1-2 orders of magnitude lower cost. — [arXiv 2602.06370](https://arxiv.org/html/2602.06370)
- Multi-task LoRA degrades as tasks grow; mitigations are partial. — [mtLoRA](https://arxiv.org/html/2603.01526), [Ortho-LoRA](https://arxiv.org/html/2601.09684v1)
- Hand-pose and gesture work pairs MediaPipe landmarks with LLMs rather than replacing them; video LLMs struggle with fine finger motion. — [Gestura](https://arxiv.org/pdf/2510.21814), [FingerCap](https://arxiv.org/html/2511.16951v1)
- Whisper large-v3-turbo had the best open long-form WER (11.0) in the leaderboard table among the models listed apart from Cohere Transcribe (9.73), and a 4-layer decoder. — [Open ASR Leaderboard paper](https://arxiv.org/html/2510.06961v4), [OpenAI model card](https://huggingface.co/openai/whisper-large-v3-turbo)

### Inferences
- Feasible unified option: Gemma 4 E4B (or E2B) with LoRA adapters per task, on 30 s audio chunks. Accuracy on ASR is unproven (FLEURS 0.08 versus the Open ASR numbers for specialists are not comparable), and speed on this CPU is probably several minutes per 30 min lesson for ASR alone.
- Upgrades likely to give accuracy gains without an LLM: a larger NLI cross-encoder (DeBERTa-v3-base/large, about 90 MNLI per the RefLoRA table versus the app's xsmall), more training data for the grammar tagger, and, if timestamps matter, Whisper plus alignment.
- A LoRA-tuned Gemma 4 E2B/E4B is the candidate worth benchmarking against the current specialists on the app's own test sets (60-pair NLI, sentiment labels, grammar fixes), because Gemma 4 is the only option here that is small, Apache 2.0, has documented audio fine-tuning on T4, and runs in llama.cpp and LiteRT-LM.
- Date caveat: Gemma 4, MiniCPM-o 4.5, Qwen3.5 and Cohere Transcribe are 2026 releases; newer models may exist after the searches done here.

### Gaps
- No head-to-head benchmark exists in the sources that tests one fine-tuned omni model against separate specialists on all of these tasks.
- No measured end-to-end timing on the target laptop; the timings above are estimates and need a local llama-bench / OpenVINO run.
- Open ASR numbers for the 2026 leaderboard rest on one secondary article that returned 403 on fetch.
