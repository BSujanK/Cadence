# Gesture, hand and pose models for teacher-gesture analysis on a laptop CPU / Intel iGPU (as of December 2026)

Scope note: the app's own figures (500 frames at 5 fps, 77.7 s for a 100 s excerpt, i7-1355U, Iris Xe, MediaPipe Gesture Recognizer in VIDEO mode) come from the assignment brief, not from a web source. Items marked "Inference" are mine, not stated by any page. About 30 tool calls were used; several pages (PMC articles, some PDFs) could not be read, listed under Gaps.

---

## 1. Pose and hand models: CPU/iGPU speed and accuracy

### Takeaway
No published benchmark was found for any of these models on an i7-1355U or Iris Xe, and none for RTMPose/RTMW with OpenVINO. The best published numbers are ONNX Runtime CPU latencies on desktop/server CPUs (RTMPose, RTMW, YOLO) and phone numbers for MediaPipe. The RTMPose family has the most useful whole-body speed/accuracy data; Ultralytics YOLO has the best OpenVINO/iGPU data but only for detection (not pose) and on Core Ultra chips, not Iris Xe.

### Cited Findings

**MediaPipe Gesture Recognizer / Hand Landmarker (current app baseline)**
- Gesture Recognizer bundle = hand landmark bundle + gesture classifier bundle; inputs 192x192 and 224x224, float16; the model card is on Hugging Face under `litert-community/MediaPipe-GestureRecognizer`. — [Google AI Edge: Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)
- Pipeline: palm detector finds hands, then a landmark model predicts 21 keypoints per cropped hand. In VIDEO/LIVE_STREAM mode the previous frame's landmarks locate the hand in the next frame, and palm detection re-runs only when tracking fails or too few hands are found. — [Google AI Edge: Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)
- Whole-pipeline latency on a Pixel 6: Gesture Recognizer 16.76 ms CPU / 20.87 ms GPU. — [Google AI Edge: Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)
- HandLandmarker (full) on a Pixel 6: 17.12 ms CPU / 12.27 ms GPU; trained on about 30K real-world images plus synthetic rendered hands; no accuracy numbers on the page. — [Google AI Edge: Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)
- Default `numHands` is 1. Canned classes: Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou. Extending to more gestures is supported by bundling a custom gesture classifier; if both classifiers recognise a gesture, the custom result wins. — [Google AI Edge: Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)
- VIDEO mode processes every frame synchronously in order; LIVE_STREAM drops frames when busy. — [Google AI Edge: Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)
- MediaPipe Pose Landmarker has lite / full / heavy bundles; legacy BlazePose latency on a 2017 MacBook Pro: heavy 38 ms, full 27 ms, lite 25 ms; Pixel 3 TFLite GPU: heavy 53, full 25, lite 20 ms. These are the archived legacy Pose solution, not the current Pose Landmarker bundles. — [MediaPipe legacy pose.md](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/pose.md)
- A search for MediaPipe hand-tracking latency on an Intel laptop CPU found no published figure. A Stanford CS231n report mentions about 30 ms per frame after downscaling vs 60 ms at default higher-resolution input, hardware not stated in the snippet. — [Stanford CS231n report](https://cs231n.stanford.edu/papers/text_file_841435106-231n%20Final%20Report.pdf) (snippet only; not fetched in full)

**RTMPose / RTMW / RTMO (MMPose)**
- RTMPose body model CPU latency (ONNX Runtime 1.12.1, Intel i7-11700, desktop CPU; one thread in the paper): t 3.20 ms, s 4.48, m 11.06, l 18.85 (all 256x192); m at 384x288 24.78 ms. COCO AP: t 68.5, s 72.2, m 75.8, l 76.5, l-384 78.3. Pipeline numbers assume the detector runs every 5 frames, no flip test. — [MMPose RTMPose project page](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
- Whole-body RTMPose latency (same hardware): m 256x192 13.50 ms, l 256x192 23.41 ms, l 384x288 44.58 ms. — [MMPose RTMPose project page](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
- RTMW paper (COCO-WholeBody, hand AP): RTMW-m 256x192 hand AP 49.1; RTMW-l 256x192 59.8 (whole 66.2); RTMW-l 384x288 hand AP 66.3 (whole 70.1); RTMW-x 384x288 hand AP 66.4 (whole 70.2). RTMPose-l* 384x288 hand AP 57.9; DWPose-l 384x288 hand AP 62.1 (whole 66.5). — [RTMW paper, arXiv 2407.08634](https://arxiv.org/html/2407.08634v1)
- RTMW CPU latency (ONNX Runtime, CPU model not named, no flip test): RTMW-l 256x192 35.3 ms (66.0 AP), RTMW-l 384x288 47.6 ms (70.1 AP) vs RTMPose-m 256x192 13.5 ms. HRNet-w48+DARK 384x288 150.8 ms for comparison. — [RTMW paper, arXiv 2407.08634](https://arxiv.org/html/2407.08634v1)
- A hand-only RTMPose-m model (marked alpha) is listed with 81.5 PCK@0.2 on COCO-WholeBody-Hand and 96.4 PCK@0.2 on Hand5; no latency listed. — [MMPose RTMPose project page](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
- OpenVINO: listed as a supported backend (MMDeploy has an OpenVINO config for RTMPose 256x192) and as an optional backend in rtmlib (opencv / onnxruntime / openvino), but no OpenVINO latency figures are published on the project page. — [MMPose RTMPose project page](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose); [rtmlib](https://github.com/Tau-J/rtmlib)
- RTMO (one-stage, multi-person): with ONNX Runtime it is on par with RTMPose at about four people, faster beyond that; with TensorRT FP16 faster from two people. — [RTMO paper, arXiv 2312.07526](https://arxiv.org/pdf/2312.07526) (via search summary)

**Ultralytics YOLO pose**
- YOLO11-pose (640 px, CPU ONNX, speeds measured on an EC2 P4d instance; CPU model not named on the page): n 50.0 mAP / 52.4 ms; s 58.9 / 90.5 ms; m 64.9 / 187.3 ms; l 66.1 / 247.7 ms; x 69.5 / 488.0 ms. Licence AGPL-3.0 (enterprise licence available). — [Ultralytics YOLO11 on Hugging Face](https://huggingface.co/Ultralytics/YOLO11)
- Newer YOLO26-pose (640 px, ONNX Runtime FP32, 8 EPYC 9655 cores): n 56.9 mAP / 7.16 ms; s 62.9 / 17.67 ms; m 68.8 / 48.92 ms; l 70.3 / 61.87 ms; x 71.7 / 129.20 ms. Timing excludes pre/post-processing. The pose page lists no pretrained hand-keypoint model. — [Ultralytics pose docs](https://docs.ultralytics.com/tasks/pose/)
- Ultralytics OpenVINO benchmarks cover YOLO26 detection only (no pose), on Core Ultra X7 358H, Core Ultra 7 258V and Core Ultra 7 155H, each with an integrated Arc GPU. On the 155H, YOLO26n: PyTorch CPU 33.19 ms, OpenVINO CPU FP32 13.43 ms, CPU INT8 11.40 ms, iGPU FP16 9.07 ms, iGPU INT8 5.79 ms; YOLO26s: PyTorch CPU 70.92, OpenVINO CPU FP32 36.16, iGPU INT8 9.27 ms. No Iris Xe or U-series chip in the tables. — [Ultralytics OpenVINO integration](https://docs.ultralytics.com/integrations/openvino/)
- An Ultralytics guide snippet says YOLO26m drops from 192 ms in PyTorch to 36 ms with OpenVINO INT8 on a laptop Core Ultra CPU (matches the 155H row above). — [Ultralytics Academy OpenVINO course](https://academy.ultralytics.com/courses/yolo-in-production/openvino-on-cpu) (snippet only)
- YOLO12-pose: no source found (see Gaps).

**Intel iGPU pose reference points (generic model, not a named architecture)**
- Geekbench AI user runs with OpenVINO on Iris Xe (Core i7-1165G7) log "pose estimation" at 11.7 / 8.57 / 33.9 inferences per second across three precision modes; Core i5-1240P 8.75 / 6.52 / 29.5 IPS; Core i7-1260P (July 2025) 11.9 / 9.06 / 35.7 IPS. The three modes are not defined in the snippet. — [Geekbench AI result 1](https://browser.geekbench.com/ai/v1/886), [result 2](https://browser.geekbench.com/ai/v1/287972) (search snippets; user-submitted)

**DWPose, ViTPose, Sapiens**
- DWPose (distilled whole-body model, RTMPose-based) 256x192 hand AP 52.7 (m) and 56.6 (l); l at 384x288 hand AP 62.1. — [DWPose paper, arXiv 2307.15880](https://arxiv.org/pdf/2307.15880) (via search summary; the table itself matches RTMW paper Table 1 above)
- ViTPose figures in the DWPose paper are body only (ViTPose+-S 5.4 GFLOPs, +-H 122.9 GFLOPs). No whole-body/hand ViTPose speed found. — [DWPose paper, arXiv 2307.15880](https://arxiv.org/pdf/2307.15880) (via search summary)
- Sapiens (Meta): pose checkpoints 0.3B/0.6B/1B on Hugging Face, 308 keypoints incl. hands; 0.6B pose model is 0.664B params and 2.583 TFLOPs at 1024x768; model cards give cc-by-nc-4.0 (non-commercial). No latency figures found. — [facebook/sapiens-pose-0.6b](https://huggingface.co/facebook/sapiens-pose-0.6b/blob/main/README.md), [Sapiens collection](https://huggingface.co/collections/facebook/sapiens)
- A GitHub discussion describes DWPose as faster but less accurate than RTMW (poster notes datasets differ). — [mmpose discussion 3135](https://github.com/open-mmlab/mmpose/discussions/3135)

### Inferences
- The app's 77.7 s for 500 frames is about 155 ms per frame, roughly 9x the Pixel 6 CPU figure (16.76 ms). That gap suggests the time is not dominated by the hand-landmark network alone; decoding, 608x608 letterboxing, multi-hand palm re-detection, Python overhead and laptop thermal limits are candidates. Profiling each stage is needed before swapping models.
- For hands, RTMW-l 256x192 (about 35 ms ONNX on a desktop i7-11700, hand AP 59.8) or DWPose-l are the accurate open alternatives to MediaPipe's 21-point hand model, but their hand AP (50-66) is on COCO-WholeBody crops of whole bodies, not comparable to MediaPipe's own validation, which Google does not publish on these pages.
- A cheaper way to cut cost is a body-pose model (RTMPose-s/m at 4-11 ms on a desktop i7, or YOLO26n-pose with OpenVINO) to find the teacher and wrist positions, then running hand landmarks only on crops when the wrist is moving. This is my design suggestion, not a published pipeline.
- The i7-1355U has lower sustained throughput than the desktop i7-11700; expect RTMPose latencies to be somewhat higher than the quoted values. Magnitude unknown.
- YOLO11 is superseded on Ultralytics' pages by YOLO26 (more accurate and several times faster at equal size on the stated CPU), though the two CPU rows are measured on different machines, so the speed ratio is not a clean comparison. AGPL-3.0 applies to Ultralytics weights/code.

### Gaps
- No OpenVINO latency for RTMPose/RTMW/DWPose on any Intel CPU or iGPU; no benchmark on i7-1355U or Iris Xe for any model here.
- No MoveNet figures searched or found; no YOLO12-pose source found; no ViTPose whole-body speed; no Sapiens latency.
- No MediaPipe hand/gesture benchmark on an Intel laptop CPU.
- RTMW table CPU hardware not named in the paper.

---

## 2. Co-speech gesture detection/classification research and datasets

### Takeaway
Research on detecting gesture phases/types from pose keypoints exists, mostly on conversation corpora, and gets moderate scores: stroke F1 around 58 and gesture-unit F1 around 67 on a referential-game corpus. No dataset of teacher/lecture video labelled deictic/iconic/beat was found. A 2025 teacher-gesture paper reports 93.7% accuracy on TBU-G, but via per-frame GPT-4o descriptions, so it is not a CPU option.

### Cited Findings
- Ghaleb et al. (WACV 2024) frame gesture detection as multi-phase sequence labelling. Input: 27 upper-body joints from MMPose (x, y, confidence) at 29.97 fps; 18-frame windows (about 0.58 s, equal to the mean stroke duration) with stride 2; ST-GCN window embeddings, a 4-layer Transformer encoder and a CRF. — [arXiv 2308.10680](https://arxiv.org/html/2308.10680v2)
- Their results on the Rasenberg referential-game corpus (19 dialogues, 38 participants, about 16 h, about 6,100 annotated strokes): stroke F1 58.4 (IoU 41.2); gesture-unit F1 67.2 (IoU 50.6); per-phase F1 Preparation 34.9, Stroke 58.4, Retraction 28.3. The Neutral class is 89.4% of windows. Only pose estimates are released, not video. — [arXiv 2308.10680](https://arxiv.org/html/2308.10680v2)
- In that corpus, iconic gestures dominate: 4,952 iconic, 360 other (beat and interactive), 145 deictic. — [arXiv 2308.10680 search summary](https://arxiv.org/pdf/2308.10680)
- Yung and Phuangschoke (arXiv 2611.27415, 20 Nov 2026, CC BY 4.0) benchmark existing co-speech gesture detectors on the same cross-validation folds across MULTISIMO, GESRes and CABBS, at frame, span and window level. They report that previously reported performance does not consistently transfer under the common evaluation, and propose CTR-GCN + BiLSTM, which beats the previous best method (MPSL) on CABBS. The abstract page gives no numeric scores or code link. — [arXiv 2611.27415](https://arxiv.org/abs/2611.27415)
- GRW (Hegde, Prajwal, Zisserman, ECCV 2026): about 140k annotated clips and about 17k semantic co-speech gesture instances with frame-level boundaries for 155 words, drawn from lectures, talk shows and interviews. Tasks: semantic vs non-semantic classification (iconic, deictic or metaphoric count as semantic), word recognition, temporal localisation. Hugging Face metadata lists Apache-2.0; the project page says the website is CC BY-SA 4.0 and gives no data licence; videos are fetched from YouTube separately; an email is given for access requests. Benchmark numbers were not extractable from the pages read. — [arXiv 2605.31589](https://arxiv.org/abs/2605.31589), [GRW project page](https://www.robots.ox.ac.uk/~vgg/research/grw), [GRW dataset on Hugging Face](https://huggingface.co/datasets/sindhuhegde/grw)
- A 2026 semantic-expressiveness benchmark (arXiv 2612.09722) trains a judge model on GRW, Seamless Interaction and BEAT2: gesture-detection accuracy 81.7% (GRW), 71.4% (Seamless), 60.4% (BEAT2); right-word accuracy 83.4% / 78.1% / 73.0%. It cites comprehension effect sizes (Cohen's d) of 0.66 for iconic, 1.41 for metaphoric, 0.20 for beat gestures, and says about 83% of gestures in a four-hour BEAT subset have low semantic relevance. — [arXiv 2612.09722](https://arxiv.org/html/2612.09722)
- BEAT (ECCV 2022) is motion-capture data from 30 speakers with semantic relevance labels on a 0-10 scale (0 none, 1 beat, 2-4 deictic, 5-7 iconic, 8-10 metaphoric) per a GitHub mirror. Licence not found. — [BEAT paper arXiv 2203.05297](https://arxiv.org/pdf/2203.05297.pdf), [camenduru/BEAT mirror](https://github.com/camenduru/BEAT)
- Teacher-specific: "Natural Language-Driven Teacher Gesture Recognition" (EDM 2025) uses GPT-4o per-frame text descriptions of the teacher's hand posture fused with video features; reports 93.7% accuracy on the TBU-G benchmark. Class list and dataset size not readable in the fetched PDF. — [EDM 2025 short paper 53](https://educationaldatamining.org/edm2025/proceedings/2025.EDM.short-papers.53/2025.EDM.short-papers.53.pdf)
- A 2025 PeerJ paper combines AlphaPose and Faster R-CNN for teacher behaviour detection, with 74 clips and 51,800 annotated frames; a separate arXiv paper estimates teacher nonverbal immediacy with a gesture-intensity regressor trained on 400 30-second German classroom segments. Details not verified beyond search snippets. — [PMC12193412](https://pmc.ncbi.nlm.nih.gov/articles/PMC12193412/), [arXiv 2407.17209](https://arxiv.org/html/2407.17209v1)
- Older classroom/lecture work: HOG-SVM deictic-target localisation in one-to-one tutoring (over 85% accuracy at a 12-pixel cutoff); skin-colour plus frame-differencing detection of lining/circling/pointing in lecture videos; a lecture-style assessment system that computes MediaPipe hand speed per elapsed frame (so values depend on frame rate). — [Sathyanarayana CVPRW 2014](https://openaccess.thecvf.com/content_cvpr_workshops_2014/W14/papers/Sathayanarayana_Towards_Automated_Understanding_2014_CVPR_paper.pdf), [arXiv 2312.00201](https://arxiv.org/pdf/2312.00201) (snippets)
- A TU Delft thesis notes pointing can be both deictic and beat, so labels are ambiguous. — [TU Delft thesis](https://repository.tudelft.nl/file/File_c379dc50-0f70-4d41-8070-33dc09883415) (search snippet)

### Inferences
- With an average stroke of about 0.58 s, a pose-keypoint detector at modest accuracy (F1 about 58-67 even in controlled dialogues) will be noisy on lecture video; expect a "gesturing vs not" score with smoothing rather than reliable type labels.
- Deictic vs iconic vs beat classification is the weakest-supported target: datasets are imbalanced (145 deictic vs 4,952 iconic in one corpus) and class boundaries are ambiguous. Binary "semantic vs not" (GRW style) or "pointing toward board" (geometry from wrist/forearm direction plus the board region) is better supported.
- A teacher-in-front-of-board "pointing at the board" detector could be built from arm-extension geometry and the app's known board region without training; this is my suggestion and has no published accuracy.

### Gaps
- No public lecture/teacher video dataset with deictic/iconic/beat labels found; TBU-G details and availability unverified.
- Numeric results from Yung and Phuangschoke (2611.27415) and GRW benchmarks not read.
- BEAT licence not found; PMC12589646 (a richly annotated co-speech hand-gesture dataset) was blocked by a browser check and not read.

---

## 3. Video-language models for describing gestures

### Takeaway
Small open VLMs exist (SmolVLM2 256M/500M/2.2B, Qwen3-VL 2B/4B/8B, both Apache-2.0), but no gesture-specific accuracy and no CPU latency figures were found for any of them. Their general video scores are modest for the small sizes.

### Cited Findings
- SmolVLM2 video scores (Video-MME / MLVU / MVBench): 2.2B 52.1 / 55.2 / 46.27; 500M 42.2 / 47.3 / 39.73; 256M 33.7 / 40.6 / 32.7. Apache-2.0. The 2.2B card says 5.2 GB GPU RAM for video inference; the 500M card says 1.8 GB. — [SmolVLM2-2.2B card](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct), [SmolVLM2-500M card](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)
- The SmolVLM2 card links 20 quantised builds for llama.cpp, Ollama, LM Studio; no CPU throughput numbers found. — [SmolVLM2-2.2B card](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)
- Qwen3-VL technical report: dense 2B/4B/8B/32B plus two MoE models; video evaluation includes VideoMME, MVBench, MLVU, Charades-STA among others; the headline is that the 8B model is competitive with Qwen2.5-VL 72B. The 2B model card (Apache-2.0, BF16, many GGUF quantisations linked) lists no VideoMME/MVBench scores in the text I could read and no CPU guidance. — [Qwen3-VL Technical Report](https://arxiv.org/pdf/2511.21631), [Qwen3-VL-2B-Instruct card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- The NLD-TGR teacher-gesture paper uses GPT-4o (a closed, cloud model), not an open VLM, for frame descriptions. — [EDM 2025](https://educationaldatamining.org/edm2025/proceedings/2025.EDM.short-papers.53/2025.EDM.short-papers.53.pdf)

### Inferences
- A VLM pass over every 5 fps frame of a lecture is unlikely to be feasible on a 15 W-class i7-1355U with no CUDA: even a 256M-500M model would need to process many image tokens per clip. No measurement supports a precise estimate, so this needs a test on the target machine.
- A VLM is more plausible as a second stage on a handful of short clips the keypoint stage flags (for example a 2-4 s window labelled "possible gesture"), or as an offline step. Accuracy for gesture description at these sizes is unknown.
- InternVL was named in the brief but not researched (not enough tool budget).

### Gaps
- No gesture-description accuracy, no CPU latency, no InternVL data; Qwen3-VL 2B/4B Video-MME numbers not confirmed (a search surfaced a Video-MME-v2 paper whose table was unparseable).

---

## 4. Small keypoint-sequence classifier trained on Kaggle: feasibility, datasets, licences

### Takeaway
Feasible in principle: published models of this type (ST-GCN + Transformer + CRF; CTR-GCN + BiLSTM) are small and operate on 27-ish upper-body joints, so a Kaggle T4/P100 is ample. The blocker is labelled data and licences, not compute.

### Cited Findings
- Models used: ST-GCN + 4-layer Transformer + CRF on MMPose 27 upper-body joints, 18-frame windows (stroke F1 58.4). — [arXiv 2308.10680](https://arxiv.org/html/2308.10680v2). CTR-GCN + BiLSTM beats MPSL on CABBS. — [arXiv 2611.27415](https://arxiv.org/abs/2611.27415)
- Ghaleb et al. release only pose estimates for their corpus because of privacy and EU data-sharing limits. — [arXiv 2308.10680](https://arxiv.org/html/2308.10680v2)
- GRW: Apache-2.0 on the Hugging Face metadata, CC BY-SA 4.0 for the website, videos must be downloaded from YouTube separately; 17k semantic-gesture clips with temporal boundaries. — [GRW dataset card](https://huggingface.co/datasets/sindhuhegde/grw), [GRW project page](https://www.robots.ox.ac.uk/~vgg/research/grw)
- HaGRID (hand-gesture images, 18 classes plus no_gesture, about 554,800 FullHD images, about 723 GB; licence is a CC BY-SA 4.0 variant); on HaGRIDv2 a YOLOv10x detector reaches 89.4 mAP and YOLOv10n 88.2. These are static canned signs (call, ok, peace, palm, etc.), not co-speech gestures. — [HaGRID repo](https://github.com/ai-forever/hagrid), [HaGRID paper](https://arxiv.org/html/2206.08219v2)
- BEAT semantic labels (beat/deictic/iconic/metaphoric via a 0-10 scale) exist for mocap data. — [camenduru/BEAT mirror](https://github.com/camenduru/BEAT)
- MediaPipe lets users bundle a custom gesture classifier on top of the hand embedding. — [Google AI Edge: Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)

### Inferences
- A pragmatic recipe: extract upper-body + wrist keypoints (RTMPose/RTMW) from GRW-linked clips and the app's own lessons, pretrain a small GRU/ST-GCN on GRW "semantic vs not" localisation, then fine-tune on a few hundred hand-labelled seconds from the target teachers. Nothing in the sources proves this will reach useful accuracy; published stroke F1 is about 58-67.
- Because GRW videos are YouTube downloads and the CC BY-SA/Apache statements conflict in scope, licence review is needed before shipping a model derived from them. Keypoint-only training data (not video) reduces privacy risk but not licence risk.
- Using BEAT (mocap, studio) as pretraining for real lecture video would involve a domain gap (3D skeleton to 2D camera keypoints); no source tests this.

### Gaps
- Licence of BEAT not found. TED gesture datasets (e.g. TED Gesture / TED-Expressive) were not researched. HaGRID is the wrong task for co-speech gesture. IPN Hand, Jester and others not searched.

---

## 5. Frame-sampling strategy and motion-based skipping

### Takeaway
No source gives a validated minimum fps for co-speech gesture detection. The only temporal anchor found is stroke duration: mean 0.58 s, median 0.42 s, and the detector in that study used 29.97 fps video.

### Cited Findings
- Mean stroke duration 0.58 s, median 0.42 s; models use 18-frame windows at 29.97 fps, stride 2 frames. The paper does not analyse other frame rates. — [arXiv 2308.10680](https://arxiv.org/html/2308.10680v2)
- MediaPipe VIDEO/LIVE_STREAM modes use previous-frame landmarks to track hands and only re-run palm detection on tracking failure. — [Google AI Edge: Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)
- RTMPose benchmark pipeline numbers assume the person detector runs every 5 frames. — [MMPose RTMPose project page](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
- A lecture-style system divides hand displacement by elapsed frames, so any speed measure depends on the sampling rate. — [arXiv 2312.00201](https://arxiv.org/pdf/2312.00201) (snippet)
- Earlier lecture-video gesture work found that plain frame differencing was not robust enough for gesture detection in 4K lecture video (a thesis, via search snippet). — [UCT thesis](https://open.uct.ac.za/bitstreams/1d94abe0-6206-4e87-bc2d-8c0ba567172f/download)
- Ultralytics OpenVINO INT8 gives speedups on Intel CPUs of about 1.2-3.8x over FP32 and about 1.4-2.3x on the 155H iGPU for YOLO26 detection; on some larger Arc iGPUs INT8 was slightly slower for the smallest model. — [Ultralytics OpenVINO integration](https://docs.ultralytics.com/integrations/openvino/)

### Inferences
- At 5 fps, a typical 0.42-0.58 s stroke spans about 2-3 frames, so single strokes are barely sampled; the existing 5 fps is adequate for "is the teacher gesturing in this 2-3 s window" but thin for phase detection. A fixed 10 fps over only the flagged windows may be a better use of budget than 5 fps everywhere. This is an estimate from arithmetic, not a tested result.
- Motion-gated pipeline suggestion: run a cheap motion score (frame difference inside the teacher box, or pose-wrist displacement) at 5 fps; run landmark/pose inference only on frames/windows above a threshold, with hand tracking carried over frames. No source measures the saved time; it would need profiling.
- The 608x608 letterbox may be larger than needed: the hand landmark/gesture model takes 192-224 inputs and the pose detectors 256x192 to 384x288 crops, so cropping to the teacher region before inference should cut cost. Suggestion only.

### Gaps
- No paper found giving gesture-detection accuracy as a function of fps; no published benchmark of motion-gated skipping for gesture recognition.
