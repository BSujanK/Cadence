# Fast local processing of a long lesson video on an Intel i7-1355U laptop (as of December 2026)

Scope note: about 30 searches/fetches were run. Many targeted numbers do not exist publicly for Iris Xe or the i7-1355U; those are listed under Gaps rather than guessed. "Page says" items are in Cited Findings; my own reasoning is in Inferences. User-measured figures (turbo RTF 0.41 at 8 threads on 33 min audio; 77.7 s for the whole signal pass on a 100 s excerpt) come from the task brief, not from a web source.

## 1. Intel iGPU inference for ASR: OpenVINO GenAI, whisper.cpp (Vulkan/SYCL/OpenVINO), ONNX Runtime EPs; word timestamps

### Takeaway
There is no published Iris Xe Whisper RTF for OpenVINO GenAI or for whisper.cpp. The only iGPU number is a whisper.cpp Vulkan claim (3-4x over a CPU RTF of about 0.3) measured on Meteor Lake Arc graphics and Radeon 680M, not Iris Xe. OpenVINO GenAI's Whisper pipeline can run on "GPU" and now supports word timestamps (added in the 2026.0 line). Whether it beats a tuned CPU int8 run on a 96-EU Iris Xe is unproven and needs a local benchmark.

### Cited Findings
- whisper.cpp PR #3492 (merged 2025-11-01, commit 999a7e0) extends GPU backend init to accept integrated GPUs; the author reports "3-4x better realtime factor" than CPU-only (CPU RTF about 0.3) on a Ryzen 7 6800H (Radeon 680M) and a Core Ultra 7 155H (Arc graphics, Meteor Lake). The same page also says "approximately 12x speedup"; the two figures do not reconcile and no absolute GPU RTF or method is given. — [whisper.cpp PR 3492](https://github.com/ggml-org/whisper.cpp/pull/3492)
- In that PR thread a user on Windows with Intel Iris Xe, using the v1.8.3 `whisper-blas-bin-x64` build, reported the GPU was not recognised; no confirmed fix. The same thread cross-references issue #4014 (SYCL segfault on Intel iGPU, regression between v1.8.2 and v1.8.3). — [whisper.cpp PR 3492](https://github.com/ggml-org/whisper.cpp/pull/3492)
- Phoronix headline "12x Performance Boost" for whisper.cpp 1.8.3 with integrated graphics (page itself returned 403 to my fetch; headline and figures reached me only through search snippets, so treat as secondary). — [Phoronix](https://phoronix.com/news/whisper-cpp-1.8.3-12x-perf)
- whisper.cpp README: the encoder can run through OpenVINO on x86 CPUs and Intel GPUs (integrated and discrete); first run compiles a device blob. It gives no numeric OpenVINO or Vulkan speedup; its only numeric speedups are for Apple Core ML/ANE. — [whisper.cpp README](https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/README.md)
- faster-whisper README, small model, 13-min clip, i7-12700K, 8 threads, beam 5: whisper.cpp fp32 2m05s; whisper.cpp with OpenVINO (device not stated in the table) fp32 1m45s; faster-whisper int8 1m42s. So the OpenVINO encoder was about 16% faster than plain whisper.cpp there and slower than faster-whisper batch 8 int8 (51 s). — [faster-whisper README](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/README.md)
- OpenVINO GenAI speech-recognition guide: "Use CPU or GPU as devices without any other code change"; Whisper is processed in 30 s windows automatically; word timestamps are enabled with `word_timestamps=True` at pipeline construction then in `generate()`. The page gives no performance numbers and does not mention VAD. — [OpenVINO GenAI speech recognition](https://openvinotoolkit.github.io/openvino.genai/docs/use-cases/speech-recognition)
- WhisperPipeline API docs describe a `word_timestamps` constructor property and `alignment_heads` for word-level timestamps; Phoronix (search snippet) attributes word-level timestamps to the OpenVINO GenAI 2026.0 release. — [WhisperPipeline 2026 docs](https://docs.openvino.ai/2026/api/genai_api/_autosummary/openvino_genai.WhisperPipeline.html), [Phoronix OpenVINO 2026.0](https://phoronix.com/news/intel-openvino-2026.0-released)
- OpenVINO 2026.3 notes (search snippet): stateless Whisper decoder support removed; use stateful models. Flag: older tutorials using stateless exports are superseded. — [OpenVINO releases](https://github.com/openvinotoolkit/openvino/releases)
- Intel support article: converting openai/whisper-large-v3 to FP16, INT8, INT4 made inference slower than FP32; the article says the model "is not enabled" for those precisions. No hardware, version or numbers given. — [Intel article 000100845](http://www.intel.com/content/www/us/en/support/articles/000100845/software.html)
- The FluidInference whisper-large-v3-turbo int4 OpenVINO model card targets NPU, gives no RTF table, and contradicts itself on weight precision (title int4, text FP16). — [HF model card](https://huggingface.co/FluidInference/whisper-large-v3-turbo-int4-ov-npu)
- Home Assistant thread: discrete Arc A380 with whisper.cpp SYCL ran large-v3-turbo short commands in about 0.7 s; a Gen7 iGPU failed with "can not find preferred GPU platform"; Intel's SYCL requirement lists 11th gen and newer iGPUs. No iGPU timings. — [Home Assistant forum](https://community.home-assistant.io/t/intel-gpu-accelerated-speech-to-text-using-whisper-cpp-in-docker/851772)
- ONNX Runtime with OpenVINO or DirectML execution providers: I found no Whisper-on-Iris-Xe measurements for either.

### Inferences
- The 3-4x Vulkan figure comes from chips with a larger iGPU (Arc 8 Xe-cores on 155H; 12 CU on 680M) than the 96-EU Iris Xe; expect less on the 1355U, and the CPU baseline of 0.3 is for a different CPU, so the ratio does not transfer directly. Moreover, a laptop iGPU shares memory bandwidth and the 15 W power budget with the CPU, so running ASR on the iGPU and vision on the CPU may reduce the CPU's turbo headroom.
- Turbo has a heavy 32-layer encoder and a 4-layer decoder (a Mac M2 comparison cited this reasoning), so offloading only the encoder (whisper.cpp OpenVINO encoder, or OpenVINO GenAI encoder on GPU) is the plausible best-case split, but I have no Iris Xe evidence.
- OpenVINO GenAI is the only iGPU path with documented, supported word timestamps; whisper.cpp supports word timestamps via token timing (my knowledge, not verified this session), but faster-whisper is the current pipeline and already gives word timestamps.
- Plan: benchmark three candidates on a 5-minute clip of a real lesson: faster-whisper int8 (baseline), OpenVINO GenAI `WhisperPipeline(..., "GPU")` with FP16 weights (avoid INT8/INT4 given Intel's note), and whisper.cpp Vulkan. Decide on measured RTF and WER.

### Gaps
- No published RTF of any Whisper variant on Iris Xe (96 EU) or i7-1355U.
- No source on whether OpenVINO INT8/INT4 for large-v3-turbo on GPU is fast or slow; Intel's note is about large-v3 only.
- ONNX Runtime OpenVINO/DirectML EP Whisper numbers: none found.
- Phoronix page and Audacity forum thread ("Performance of the OpenVINO Whisper transcription models") returned 403; the latter might contain real laptop numbers worth reading manually: https://forum.audacityteam.org/t/performance-of-the-openvino-whisper-transcription-models/137626

## 2. Faster ASR architectures on CPU (Parakeet-TDT, Moonshine, distil-whisper, batched Whisper, CTranslate2 settings)

### Takeaway
Three levers have published support: (a) faster-whisper's batched pipeline (about 2x on CPU for the small model on a 12700K, at about 2.4x RAM), (b) distil-large-v3.5 (vendor-claimed 1.5x faster than turbo, English only, slightly worse long-form WER), and (c) Parakeet-TDT via ONNX int8 (published RTF 0.033-0.054 on desktop Core i7 chips, roughly 10x faster than the user's 0.41, with timestamps, but I found no accuracy comparison on lecture speech and no sherpa-onnx or 1355U numbers).

### Cited Findings
- faster-whisper README, small model, i7-12700K, 8 threads, beam 5, 13-min audio: fp32 2m37s (2257 MB); fp32 batch_size=8 1m06s (4230 MB); int8 1m42s (1477 MB); int8 batch_size=8 51 s (3608 MB). — [faster-whisper README](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/README.md)
- Same README: `BatchedInferencePipeline` is a drop-in wrapper; batched transcription enables Silero VAD by default; standard transcribe with `vad_filter=True` removes silence longer than 2 s by default (configurable with `min_silence_duration_ms`); `word_timestamps=True` is supported; distil-large-v3 works with `condition_on_previous_text=False`; use `OMP_NUM_THREADS` for CPU thread control. — [faster-whisper README](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/README.md)
- CTranslate2 CPU tips: quantize to int8; AVX-512 CPUs preferred; keep `inter_threads` x `intra_threads` at or below physical cores; packed GEMM is on by default with the MKL backend (`CT2_PACKED_GEMM=0` disables). No numbers. — [CTranslate2 performance](https://opennmt.net/CTranslate2/performance.html)
- distil-large-v3.5 model card: about 1.5x faster than large-v3-turbo on long-form transcription (relative latency 1.46 vs 1.0); long-form WER 11.39 vs turbo 10.25 (lower is better); 756M parameters; English only; CTranslate2 and ONNX conversions exist. Hardware for the speed figure not stated. — [distil-large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5)
- Parakeet-TDT-0.6B-v3 via ONNX Runtime int8 (not sherpa-onnx): RTF about 0.033 (29.7x) on i7-12700KF and about 17x on an older i7-4790; LibriSpeech test-clean int8 RTF 0.054 with WER 2.16% across int8/fp16/fp32. The README lists "timestamps" but gives no granularity or accuracy; it reuses onnx-asr 0.12.0. Single-author project; footnote and table disagree on i7-12700K vs 12700KF. — [groxaxo/parakeet-tdt-0.6b-v3-fastapi-openai](https://github.com/groxaxo/parakeet-tdt-0.6b-v3-fastapi-openai)
- parakeet.cpp (C++), 20-core x86 host, 8 threads, f32, LibriSpeech test-clean: tdt-0.6b-v2 RTFx 32.4 (NeMo PyTorch 22.4); rnnt-0.6b 34.1. Claims about 27x faster than whisper.cpp on CPU on one clip at equal WER (absolute whisper.cpp timing and hardware not given). — [LocalAI parakeet.cpp](https://localai.io/blog/parakeet-cpp-asr-on-cpu/)
- Parakeet TDT 0.6B v2 OpenVINO build (FluidInference): RTFx 37.8 on NPU (Core Ultra 7 155H), 19.8 on an Arc 140V GPU (PyTorch), CPU 5-8x on 155H (OpenVINO). Lists per-token timestamps; uses 10 s chunks with 3 s overlap. — [FluidInference parakeet-tdt-0.6b-v2-ov](https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v2-ov)
- A cautionary data point: in a streaming paper, Parakeet TDT-0.6B-v3 got CPU RTFx 1.38 at batch 1 on a 32-core AMD EPYC 7V12 (streaming/PyTorch setup, not ONNX int8). — [arXiv 2604.14493](https://arxiv.org/html/2604.14493v1)
- sherpa-onnx documents an int8 Parakeet-TDT-v3 export run through `sherpa-onnx-offline --model-type=nemo_transducer`; the page excerpt I saw had no RTF. — [sherpa-onnx NeMo transducer models](https://csukuangfj.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html)
- Moonshine v2: authors claim quality and speed matching models 6x larger at much lower latency; docs table (M-series Mac, CPU, faster-whisper for Whisper) lists Moonshine Medium Streaming 6.65% WER, 245M parameters, 59 ms; Whisper Large v3 7.44% WER, 11,286 ms. Secondary sites give 107 ms, so the figure is inconsistent; no comparison against turbo on x86. — [Moonshine v2 paper](https://arxiv.org/html/2602.12241), [Moonshine benchmarks](https://moonshine-voice.readthedocs.io/en/latest/using/benchmarks/)

### Inferences
- The user's measured RTF 0.41 at 8 threads for turbo beam 5 is slow mainly because of beam 5, fp32 mel/feature work and E-cores (see section 4). Expected cheap wins, in rough order: beam 5 to beam 1-2 (not measured in any source I found), `BatchedInferencePipeline` (published about 2x for small on a 12700K; on 2P+8E the batch workspace and memory-bandwidth limits will reduce this), VAD pre-skip of silence (speed-up proportional to silence share; no lecture-specific figure found).
- Parakeet is the only candidate that could plausibly be about 5-10x faster than turbo on this CPU. Scaling from a 12700K (8 P-cores, 125 W class) to a 15 W 2P+8E 1355U is my estimate: perhaps 2-4x slower, giving RTF about 0.1-0.2, still 2-4x faster than 0.41. This estimate is unverified.
- Risks for Parakeet in this app: the existing second pass uses Whisper small.en on "uncertain spans", which relies on Whisper token log-probs; Parakeet has different confidence signals. Word timestamps exist but their accuracy was not benchmarked in any source found. English-only lesson content would also fit v2 (English) or distil-large-v3.5.
- Moonshine is aimed at short, latency-critical utterances; I found nothing supporting a gain on 30-60 min offline transcription versus turbo.

### Gaps
- No CPU RTF for sherpa-onnx Parakeet on any Intel laptop; no thread-count sweep.
- No WER comparison of Parakeet vs Whisper turbo on teaching or classroom speech, and no word-timestamp accuracy test (alignment error in ms).
- No source for faster-whisper with turbo/large on CPU in batched mode (only small).
- No measured effect of beam size on CPU RTF.
- VAD speed-up figures for lecture audio: not found.

## 3. Video decode: Quick Sync / D3D11VA in ffmpeg, decoding only needed frames

### Takeaway
For 5 fps sampling the strongest published lever is not hardware decode but avoiding full decode: `-skip_frame nokey` before `-i` gave 244 fps vs 2.2 fps for the `fps` filter on one Win11 system (about 110x), at the cost of irregular sampling set by the GOP. Hardware decode on Windows has no published like-for-like Iris Xe numbers, and one Intel forum report shows D3D11VA far slower than DXVA2.

### Cited Findings
- Jellyfin trickplay issue: `fps` filter (decodes every frame) 2.2 FPS vs keyframe-only (`-skip_frame nokey` before `-i`, `-vsync passthrough`) 244 FPS on Win11 with a Ryzen 7950X3D in Eco Mode; keyframe interval caveat (about 1 s Blu-ray, 2-4 s streaming; arbitrary intervals need timestamp alignment). Maintainer note: QSV and CUVID decoders do not support the `skip_frame` option. — [Jellyfin issue 11336](https://github.com/jellyfin/jellyfin/issues/11336)
- 2013 FFmpeg ticket: `select` runs after decoding, so every frame is still decoded. — [FFmpeg trac 2656 list post](https://lists.ffmpeg.org/pipermail/ffmpeg-trac/2013-June/015631.html)
- Fasthumb project: `-discard nokey` works on MP4 but appears to have no effect on MPEG-TS. — [Fasthumb](https://git.tdem.in/hrvach/Fasthumb)
- Intel community thread: on an i7-8700 (UHD 630) FFmpeg decoding 1080p H.264 gave 400+ fps with DXVA2 but under 100 fps with D3D11VA; VTune pointed at `ID3D11DeviceContext_Map`. Intel closed it without a fix (2020, older driver generation). — [Intel community](https://community.intel.com/t5/Graphics/FFmpeg-D3D11VA-accelarator-slow-performance/m-p/662355)
- FFmpeg QSV wiki: crude decoder benchmark `ffmpeg -hwaccel qsv -c:v h264_qsv -i input.mp4 -f null -`; Windows route uses DXVA2/D3D11VA decode with `scale_qsv`, `hwdownload` for raw output. — [FFmpeg QuickSync wiki](https://trac.ffmpeg.org/wiki/Hardware/QuickSync?version=25)
- A 2019 FFmpeg ticket reports QSV decode plus VPP much slower than VA-API/MediaSDK paths (Linux), with lower CPU power; and a 2016 mailing-list post measured h264_qsv at about 170-240 fps vs Intel's sample decoder at 370 fps (old hardware). — [ticket 7690](https://fftrac-bg.ffmpeg.org/ticket/7690), [ffmpeg-devel 2016](https://ffmpeg.org/pipermail/ffmpeg-devel/2016-August/197989.html)
- gyan.dev Windows builds list d3d11va, dxva2 and libvpl; opencv-python issue says D3D11 was not built into some bundled Windows DLLs. I could not determine the configuration of the Windows ffmpeg binary that imageio-ffmpeg ships; `IMAGEIO_FFMPEG_EXE` can point to another build. — [gyan.dev builds](https://gyan.dev/ffmpeg/builds), [opencv-python issue 520](https://github.com/opencv/opencv-python/issues/520)

### Inferences
- The upload is converted to 1280x720 MP4 first (stage 1), then decoded again for stage 5. Both could be a single decode: have the stage-1 transcode (or a new stage) produce a keyframe-dense, low-resolution proxy, or run the 5 fps scale/pad off the same pass via a second output (`-filter_complex split`) so the source is decoded once.
- If the stage-1 MP4 is encoded by the app with a controlled GOP (for example `-g 5` frames at the source frame rate or `-force_key_frames` every 0.2 s), then `-skip_frame nokey` after that would give exact 5 fps sampling at keyframe-only decode cost. That is my design idea, not a sourced result; the cost is a slightly bigger file and encode time.
- A software decode of 720p H.264 is cheap relative to ASR (720p decodes at hundreds of fps on a modern CPU, my knowledge, unverified here), so hardware decode mainly buys CPU headroom for ASR rather than wall time, and QSV `skip_frame` is unsupported. Test `-hwaccel d3d11va`, `-hwaccel dxva2`, `-c:v h264_qsv` and software with `-f null -` on the real file before adopting any.
- Stage 1 (re-encode to 720p) is likely the largest ffmpeg cost: `h264_qsv` encoding or stream-copy when the upload is already H.264 720p could cut it, but I have no measured numbers for it from sources.

### Gaps
- No measured software vs QSV vs D3D11VA decode fps for 720p/1080p H.264 on Iris Xe (i7-1355U).
- No numbers for h264_qsv encode speed on Raptor Lake U.
- Unknown hwaccel support in the imageio-ffmpeg Windows binary.

## 4. Concurrency on a hybrid CPU (P/E cores, iGPU, 16 GB)

### Takeaway
Intel and llama.cpp users recommend P-cores only (or dynamic scheduling) for equal-chunk thread pools on hybrid CPUs; static splitting across E-cores is slower. With only 2 P-cores on the 1355U that recommendation is weaker, so thread count must be benchmarked rather than assumed. Memory: batched Whisper int8 raised RAM about 2.4x over unbatched in the published small-model table.

### Cited Findings
- Intel oneMKL guide: for Alder Lake-class hybrid chips "we recommend running threads on the P-cores only"; static splitting across equal numbers of P and E cores likely performs worse because E-cores finish later; if E-cores far outnumber P-cores, using all cores may beat P-only (needs measurement); `KMP_HW_SUBSET` (for example `8c:intel_core,1t`) controls placement; hyper-threading off on P-cores helps. No benchmark numbers. — [Intel oneMKL developer guide](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-windows/2025-1/managing-performance-with-heterogeneous-cores.html)
- llama.cpp discussion #572: "Performance 3x better when use performance core only on Intel gen 12th cpu"; one explanation offered is that spin-waiting threads on fast cores block the scheduler from rebalancing. Anecdotal user report, LLM workload. — [llama.cpp discussion 572](https://github.com/ggerganov/llama.cpp/discussions/572)
- CTranslate2: keep inter_threads x intra_threads at or below physical cores. — [CTranslate2 performance](https://opennmt.net/CTranslate2/performance.html)
- faster-whisper README memory: int8 batch 8 on small model 3608 MB vs 1477 MB unbatched. — [faster-whisper README](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/README.md)

### Inferences
- The user's 8-thread setting on a 2P+8E (12 hardware threads) chip likely straddles core types; I found no faster-whisper/CTranslate2-specific measurement, so test `cpu_threads` of 2, 4, 6, 8, 10 and an OMP affinity mask for the 2 P-cores plus a few E-cores. Any claimed gain here is unverified.
- Practical concurrency design: ASR (CPU, intra_threads about 6) and the vision stage (decode plus MediaPipe, 2-3 threads) can overlap, because they depend on different inputs (audio vs frames). The sequential order is not required by the data flow, only by the current code. Expected overlap gain is bounded by the longer stage plus contention; both share a 15 W power budget (my inference), so do not expect the sum of stages to shrink to the max.
- RAM: turbo int8 (about 1.6 GB weights) plus Whisper small.en second pass plus MediaPipe plus a frame queue fits comfortably in 16 GB if the second-pass model is loaded after the first is released or both stay resident and batch size is capped; Parakeet int8 files are about 0.5 GB (sherpa-onnx archive about 487 MB, per search listing). Memory is not the binding constraint unless batch size is large.
- Thread Director: I found no Windows-specific measurement of it on Raptor Lake U for these workloads.

### Gaps
- No Raptor Lake U (1355U) measurements of faster-whisper or CTranslate2 vs thread count or affinity.
- No source on Windows EcoQoS / power-mode effects for background worker subprocesses (Windows may place a background-priority process on E-cores; this is my knowledge, unverified here; check the worker's process priority and power throttling attribute).

## 5. Pitch tracking alternatives

### Takeaway
Praat autocorrelation is probably already cheap; the published fast ML alternatives (PESTO, SwiftF0) are not obviously faster than classical methods on CPU, and I found no measured Praat or pYIN timings. Pitch is unlikely to be a main bottleneck and swapping it carries accuracy-validation cost.

### Cited Findings
- PESTO README: with a 10 ms step on an i7-1185G7 (8 threads) it processed a 2m51s file in 13 s (about 13x real time, RTF about 0.076), while CREPE took 12 minutes; implemented in plain PyTorch and "may be further accelerated". — [PESTO GitHub](https://github.com/SonyCSLParis/pesto), [PyPI](https://pypi.org/project/pesto-pitch/)
- SwiftF0 paper: reports about 42x faster than CREPE on CPU; does not benchmark PESTO; classifies Praat and pYIN/YIN as traditional periodicity methods. — [SwiftF0 arXiv 2508.18440](https://arxiv.org/html/2508.18440v1)
- No pYIN/RAPT/YAAPT timing or accuracy figures were returned by search.

### Inferences
- PESTO's RTF of about 0.076 on a similar-class CPU is not clearly better than parselmouth's pitch (which in my experience runs well under RTF 0.05, unverified here). Measure the pitch stage alone before optimising: the user's 77.7 s for a 100 s signal pass is dominated by ASR (turbo RTF 0.41 implies about 41 s on 100 s) plus vision, not pitch.
- Cheap gain, no model change: run pitch in a separate thread/process concurrently with ASR (parselmouth releases the GIL in Praat calls; my knowledge, unverified) or compute it only on VAD-detected speech segments.

### Gaps
- No Praat/parselmouth timing source; no accuracy comparison of PESTO/SwiftF0 vs Praat on speech.

## 6. MediaPipe on GPU on Windows vs OpenVINO-converted models

### Takeaway
MediaPipe's Python Tasks API has no GPU path on Windows as far as any maintainer statement shows. Staying on CPU is the supported option. OpenVINO conversion of MediaPipe hand/pose models exists as community work only, with no Iris Xe numbers.

### Cited Findings
- MediaPipe issue "GPU support in PyPI package on Windows": maintainer (May 2024) "We don't have a GPU layer that works on Windows at the moment"; "not something we are currently working on". Issue was closed as completed on 2026-10-28 by a commenter noting MediaPipe is at version 1.1.1; the closing comment does not say Windows GPU support shipped. — [MediaPipe issue 5385](https://github.com/google-ai-edge/mediapipe/issues/5385)
- The Gesture Recognizer Python guide shows only `model_asset_path` in BaseOptions; the `delegate: "GPU"` example is Web only; the only GPU latency data is Pixel 6 where GPU (20.87 ms) was slower than CPU (16.76 ms). — [Gesture Recognizer Python guide](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer/python)
- The Python API lists `Delegate.GPU` (value 2) alongside CPU, DEFAULT, NPU, but the page gives no platform support. — [BaseOptions.Delegate](https://developers.google.com/edge/api/mediapipe/python/mp/tasks/BaseOptions/Delegate)
- Python GPU-delegate failures reported on other setups (#5503, #5568, #6041 on macOS). — [issue 5503](https://github.com/google-ai-edge/mediapipe/issues/5503)
- Community openvino_blazepose converts MediaPipe pose/hand TFLite models to OpenVINO (built on OpenVINO 2021.2, likely outdated flags). — [openvino_blazepose](https://github.com/tankmasterrl/openvino_blazepose)

### Inferences
- The Pixel 6 figure (16.76 ms CPU per gesture-recognizer frame) shows the model is small; at 5 fps (200 ms budget per frame) CPU inference is not the likely bottleneck on a laptop. Profile the vision stage; I suspect pipe transfer and BGR/RGB conversion plus Python overhead matter more than the model. This is a hypothesis.
- Porting to OpenVINO GPU would require converting the palm detector, hand landmark and gesture classifier graphs and re-implementing MediaPipe's tracking/graph logic; engineering cost is high and gain on a stage that is probably not dominant is unproven. Not recommended before profiling.
- Decimating further (for example 2-3 fps when no hand was seen recently, adaptive sampling) is a lower-risk lever; it changes behaviour, so validate against the current results.

### Gaps
- No measured MediaPipe gesture-recognizer throughput on i7-1355U or any Intel laptop.
- No OpenVINO-GPU hand landmark benchmark on Iris Xe.

## 7. Overall: achievable end-to-end RTF for a 30-minute lesson

### Takeaway
No source gives an end-to-end figure for this hardware, so the numbers below are projections from the user's measurements plus published ratios. Baseline: the user's 100 s excerpt took 77.7 s (RTF 0.78 for the whole pass); a 30-min lesson extrapolates to about 23 min if linear (1800 s x 0.78 = 1400 s). A plausible range after the cheap measures is RTF about 0.35-0.5 (10-15 min); an aggressive Parakeet plus overlap path could reach about 0.15-0.25 (5-8 min). Neither is verified.

### Cited Findings
- Inputs from the brief (not web sources): turbo RTF 0.41 at 8 threads on 33 min audio; 77.7 s for a 100 s excerpt signal pass.
- Published ratios used in the projection: batched faster-whisper int8 about 2x unbatched on CPU ([faster-whisper README](https://raw.githubusercontent.com/SYSTRAN/faster-whisper/master/README.md)); distil-large-v3.5 about 1.5x turbo ([model card](https://huggingface.co/distil-whisper/distil-large-v3.5)); Parakeet-TDT int8 RTF 0.033-0.054 on desktop i7 ([groxaxo](https://github.com/groxaxo/parakeet-tdt-0.6b-v3-fastapi-openai)); keyframe-only decode about 110x faster than full decode with fps filter ([Jellyfin 11336](https://github.com/jellyfin/jellyfin/issues/11336)).

### Inferences
Ranked by expected gain per effort (all estimates are mine, not measured on this laptop):
1. Silero VAD pre-pass and transcribe only speech: gain equals the silence share (teaching video often 10-30% silence; unverified), accuracy-safe, low effort.
2. Run pitch and the vision stage concurrently with ASR instead of sequentially: if vision plus pitch cost about 0.1-0.2 RTF today (my guess: 77.7 s total minus about 41 s ASR leaves about 36 s on 100 s), overlapping removes most of that from the critical path, bounded by shared power budget.
3. Batched pipeline, tuned `cpu_threads`, lower beam: published about 2x for batching on a 12700K; on the 1355U treat 1.3-1.6x as a planning figure. Needs a WER check.
4. Decode once, sample cheaply: single decode, or keyframe-dense proxy plus `-skip_frame nokey`, to cut stage 1 and stage 5 ffmpeg cost.
5. Swap ASR engine: distil-large-v3.5 (about 1.5x, English only) or Parakeet-TDT int8 (potentially 2-4x on this CPU). Requires re-validating word timestamps, uncertainty-span logic and WER.
6. iGPU Whisper (OpenVINO GenAI GPU or whisper.cpp Vulkan): potentially 2-4x on encoder per the 155H claim, but unproven on Iris Xe and risky on Windows (an Iris Xe user could not get the GPU recognised in whisper.cpp 1.8.3). Treat as an experiment last.
- Combined realistic path: items 1-4 together suggest about 0.35-0.5 overall RTF (about 10-15 min for 30 min of video) versus about 0.78 now; adding item 5 with Parakeet could reach about 0.15-0.25. Accuracy risk rises with item 5 and is the reason to benchmark first.
- A fair "done" criterion is a benchmark harness on one fixed 5-minute lesson clip recording per-stage wall time, peak RAM, WER against the current turbo transcript, and word-timestamp drift.

### Gaps
- No end-to-end measured figure for any comparable pipeline on a 15 W Raptor Lake U laptop.
- Stage cost breakdown of the user's 77.7 s (ASR vs pitch vs vision vs decode) is unknown to me; every projection above depends on it. Profile first.
- Several pages that likely hold real laptop numbers were unreachable (Phoronix and Audacity forum: HTTP 403).
- Superseded items to avoid: OpenVINO stateless Whisper decoder exports (removed in 2026.3 per search snippet); old OpenVINO 2021-era MediaPipe conversion flags; 2016 QSV decode numbers; the 2020 D3D11VA/DXVA2 finding (UHD 630 era, may not apply to current Iris Xe drivers).
