# Cadence production architecture

Status: proposal, 2026-12-17. Supersedes the workstation-only constraint in DECISIONS.md lines 13, 15 and 19 once approved.

Owner's direction, 2026-12-17: the current stage is building the application with the best open-weight models, fine-tuned and tested on real public data on Kaggle. Nothing is hosted yet, so the hosting parts (sections 3 D1, D2, D5 and D6, tenancy and the cloud layout) wait until a host is chosen. Every model must train and run its tests on Kaggle's 16 GB T4 or P100. That rules out Nemotron 3.5 Transcribe, which needs a 48 GB+ GPU, so the glossary second listen uses Parakeet TDT 0.6B v3 with phrase boosting.

## 1. Problem

Teachers upload a recorded lesson (up to 90 minutes, up to 2 GB) and get back the same report the workstation studio produces today: a timed transcript, glossary and pace cards, grammar and accuracy suggestions, voice and gesture signals, and class check-in results with text tone. The production version serves many schools at once from GPU servers. "Working" means:

- A 60-minute lesson is ready within 10 minutes of the upload finishing, p95.
- No lesson is lost or processed twice when a worker, GPU node or database failover happens mid-job.
- One school can never read another school's lessons, replies or media.
- Every number in a report can be traced to the model versions that produced it.
- Lesson media never leaves infrastructure the operator controls, and no third-party model API sees it.

### Constraints

| Constraint | Status |
|---|---|
| English lessons, one main speaker, 1 s to 90 min (`signals.probe` limit 5,400 s) | verified in code |
| Upload up to 2 GB, MP4/MOV/MKV/WebM (magic-byte check) | verified in code |
| Report JSON keys `duration, voice, gestures, segments, speech, alerts, runtime` consumed by `ui/` | verified in code |
| "Never send lecture or class data to a model provider" (`service/language.py:1`) | verified; kept by self-hosting every model |
| No staff ranking, no learner emotion from video, tone shown apart from self-reports (AGENTS.md, DECISIONS.md) | verified; carried over as invariants |
| Training compute is Kaggle (T4 or P100, 16 GB, two GPU sessions at a time) | stated by the owner; session limit verified earlier |
| Serving runs on rented GPUs in one cloud region | assumed; provider and region are open question 1 |
| Product may be sold to schools (commercial use) | assumed; changes which models and data are allowed (open question 3) |
| Load: up to 2,000 lessons a day, peaks during school hours | assumed for sizing; the design scales linearly past it |

## 2. Model choice per task

Chosen for accuracy first, then reliability (timestamps, calibrated scores, deterministic output), then GPU cost. Sources are in [the research report](../reports/Teaching%20video%20models%20and%20speed.md) and the model cards linked below, read on 2026-12-17.

| Task | Model | Why | Licence |
|---|---|---|---|
| Speech, first pass | [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), 2B | Lowest Open ASR mean WER among models with built-in word timestamps: 4.97 over 9 sets, AMI 6.52, Earnings-22 4.27. 3,969x real time on one H100 with timestamps, so a 60-minute lesson takes about a second. No keyword biasing. | Apache 2.0 |
| Speech, second listen with the glossary | [Nemotron 3.5 Transcribe 30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), FP8 | Takes context terms in the prompt, gives word timestamps, handles up to an hour per request. Mean WER 4.71 on its own card; Cohere's card lists it at 6.13 on a set that includes two hidden tests, so the two cards are not comparable. | OpenMDW-1.1, not yet read |
| Second listen in the build stage | [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) with NeMo phrase boosting | Runs and fine-tunes on a Kaggle T4, has word timestamps, and the card states CC-BY-4.0. Nemotron returns only if a 48 GB+ GPU becomes available. | CC-BY-4.0 |
| Claim checking | [DeBERTa-v3-large MNLI/FEVER/ANLI/LING/WANLI](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli), ONNX on GPU | Measured on a Kaggle T4 (2026-12-18, `ml/results/text_claim.json`): WANLI held-out accuracy 0.786 [0.767, 0.803] against 0.793 [0.774, 0.810] for the Gemma 4 12B claim adapter, so no difference, at 3.5 ms per pair in batches of 32 against 222 ms. The encoder wins on latency at equal accuracy. Decided on 2026-12-23 with the one logged look at the 300-pair lesson test set (`ml/results/nli_large.json`): served as ONNX fp16 on GPU at threshold 0.56 (fixed on validation before the look), it caught 95 of 100 contradictions with 1 false flag, against 59 with 6 for the shipped xsmall; recall +0.36 [0.27, 0.46], accuracy +0.19 [0.14, 0.24]. The desktop build keeps xsmall, because int8 on the laptop CPU is 374 ms per pair. | MIT |
| Grammar | ELECTRA-base word tagger trained on AMI transcripts with injected errors, int8 ONNX, CPU (shipped 2026-12-24) | One logged test look (300 sentences and their corrupted copies): 92 of 129 errors fixed (0.713 [0.636, 0.791]) against 91 for the CC BY-NC-SA tagger it replaced, 5 of 300 natural sentences flagged against 4, no wrong edits, 29.7 ms per sentence on the laptop CPU. A tie within noise, with a licence that allows sale. | Apache 2.0 base; CC BY 4.0 data |
| Comment tone | DeBERTa-v3-base 3-way classifier fine-tuned on DynaSent round 2 and synthetic lesson comments, int8 ONNX, CPU (shipped 2026-12-24) | One logged test look (300 comments written and labelled by Claude models): macro-F1 0.865 [0.828, 0.902] against 0.493 [0.437, 0.542] for the head it replaced, 45.9 ms per comment on the laptop CPU. Not yet checked on real student comments. | MIT base; CC BY 4.0 and synthetic data |
| Hand keypoints | MediaPipe hand landmarker (unchanged), CPU, run in parallel with speech | RTMW-l was measured on a T4 on 2026-12-23 (`ml/results/vision_keypoints.json`): hand PCK@0.2 0.827 against MediaPipe's 0.377 on COCO-WholeBody val, and 14.8 ms per frame at batch 32. It cannot ship: 5 of its 14 training sets forbid commercial use (COCO-WholeBody, InterHand2.6M, 300W, Human-Art, LaPa; quotes in `notes/SOURCES.md`). It stays an evaluation reference. A keypoint model trained only on commercially usable data would replace MediaPipe if one is found. | Apache 2.0 |
| Gesture phases | Rules over hand keypoints: still from wrist speed, pointing from arm extension, gesturing otherwise | No commercially usable video data with gesture-phase labels was found (GRW videos are research-only, Seamless Interaction is CC BY-NC; BEAT is Apache 2.0 but is studio motion capture with no "still" label). The rules ship only after they are checked against CC BY lecture clips labelled with a written guide. | Own code |
| Voice pitch | Praat autocorrelation (unchanged), CPU | 1.4% of the pass on the workstation; no model beats it on cost. | unchanged |
| Note matching | all-MiniLM-L6-v2 (unchanged), CPU | Retrieval only; no accuracy problem reported. | Apache 2.0 |

Speech measured on a Kaggle T4 on 2026-12-18 (`ml/results/asr_gpu.json`, Whisper normaliser, 1,000-resample bootstrap; TED-LIUM 3 test, AMI IHM and Earnings-22 samples of about an hour each):

| Model | TED-LIUM WER | AMI WER | Earnings-22 WER | Speed on T4 (x real time) | Glossary-term recall (TED) |
|---|---|---|---|---|---|
| Cohere Transcribe 2.0, verbatim mode | **1.95%** [1.6, 2.3] | **7.44%** [6.7, 8.2] | **13.2%** [11.4, 15.3] | 58-66 | 0.938 |
| Cohere Transcribe 2.0 Nano, verbatim | 2.05% | 8.79% | 14.4% | 106-126 | 0.919 |
| Parakeet TDT 0.6B v3, boost 1.0 | 2.56% | 10.1% (no boost) | 15.8% (no boost) | 141-150 | **0.952** |
| Whisper large-v3-turbo (faster-whisper, CUDA) | 2.59% | 14.9% | 17.2% | 8-25 | 0.938 |

So the first pass is Cohere 2.0 in verbatim mode, and the second listen is Parakeet with boost 1.0: it raises term recall from 0.916 to 0.952 with WER unchanged. Boost 2.0 reaches 0.966 recall but WER rises to 2.80%. Nano is the fallback when GPU memory is short (2.5-5.6 GB against 5.7-8.8 GB).

Gemma 4 E2B/E4B and the omni models were rejected as the single model for everything: Gemma 4 hears 30 s of audio per call and has no word timestamps, and Qwen3-Omni needs about 79 GB for 15 s of video. Speech and vision stay with specialist models; the "one fine-tuned model" is the text backbone.

What would change these picks:

- **Second listen.** If the OpenMDW-1.1 text forbids hosted commercial use, or Nemotron adds less than 1 point of glossary-term recall over Cohere alone on the lecture evaluation set, drop the second listen to Parakeet with boosting or remove it.
- **Text backbone.** Settled for claim checking on 2026-12-18: the adapter tied DeBERTa-v3-large on WANLI held-out (2,000 pairs) and was 60x slower, so the encoder ships and no test look was spent. The fp16 QLoRA run also diverged after step 800 (validation accuracy fell to 0.33), so any further Gemma adapter needs bf16-free stabilisers (lower LR, loss-scale floor, early stop on validation).
- **Training on Kaggle.** If QLoRA of the 12B does not train in fp16 on a T4, train Gemma 4 E4B adapters instead and accept the accuracy cost.

## 3. Decisions that are expensive to reverse

**D1. Where state lives.**
- (a) **SQLite per node.** Free to keep, but the API cannot run on more than one node.
- (b) **Postgres plus object storage.** Adds a managed database and a bucket. It buys multi-node APIs, row-level security per school and transactional job state. **Chosen**, because tenancy and failover need it.
- (c) **A document store.** Loses the foreign-key cascades the delete path relies on.

Change if: none expected.

**D2. Job queue.**
- (a) **Postgres table with `FOR UPDATE SKIP LOCKED` leases.** No new service, and the job and lesson state commit in one transaction. **Chosen.**
- (b) **Redis/Celery.** A second store whose state can drift from the lesson row.
- (c) **Temporal.** Durable workflows, but a cluster to run.

Change to Temporal if the pipeline grows past about 10 stages with branching, or the queue passes about 50 job claims a second.

**D3. How models run.**
- (a) **Each job container loads its own models.** Simple, but there is a 1-3 minute cold load per job, and a 2B model wastes an 80 GB GPU.
- (b) **Long-running inference servers (vLLM, ONNX Runtime) behind internal HTTP.** Requests from many jobs batch together, and models load once. **Chosen.**

Change if: none expected.

**D4. GPU layout.**
- (a) **One H100 80 GB per replica, all models.** Nemotron FP8 (about 35 GB) plus Gemma 12B FP8 (about 13 GB) plus Cohere 2B plus RTMW fit with room for KV cache.
- (b) **Two 48 GB L40S pools split by model.** Lets the cheap and expensive models scale apart.

Pick (a) to start: one pool, one image, one autoscaling rule. Revisit when one model's queue grows twice as fast as the others'. The memory figures are estimates from parameter counts; step 4 measures them.

**D5. Identity and tenancy.**
- (a) **Local accounts as today.** Schools cannot manage their staff.
- (b) **OIDC sign-in through the school's Google or Microsoft account, with tenants and roles in our database.** **Chosen**, since DECISIONS.md line 15 names tenant integration as a hosting requirement.
- (c) **SAML.** Add later per customer.

Change if: none expected.

**D6. Upload path.**
- (a) **Stream through the API**, as today. 2 GB requests tie up API workers.
- (b) **Presigned multipart upload straight to object storage**, then a "complete" call to the API. **Chosen.**

Change if: none expected.

**D7. Public API contract.** Keep every `/api/...` path and response shape that `ui/api.ts` uses. Only upload (D6) and the student check-in (now a public HTTPS page instead of a LAN listener) change. This keeps the UI working through the move.

## 4. Components

| Component | Responsibility |
|---|---|
| `web` | Serves the built UI as static files from a CDN. |
| `api` (FastAPI, stateless, 2+ replicas) | Sign-in, sessions, lessons, votes, replies, live rooms, upload initiation and completion; never touches media bytes. |
| `checkin` (FastAPI, stateless) | Public student page and its two endpoints for live rooms; rate limited per room and per IP. |
| `orchestrator` (CPU worker pool) | Claims jobs, runs the stage graph, writes stage results, renews leases, sweeps deletions. |
| `media` (CPU workers, ffmpeg) | Probe, transcode to the playback MP4, extract 16 kHz audio, decode frames, pitch. |
| `asr` (vLLM, GPU) | Hosts Cohere Transcribe 2.0 and Nemotron 3.5 Transcribe behind one internal transcription API. |
| `text` (vLLM multi-LoRA, GPU) | Hosts Gemma 4 12B with adapters `claim`, `grammar`, `tone`; returns label probabilities from token log-probs. |
| `vision` (ONNX Runtime CUDA, GPU) | RTMW keypoints for frame batches and the gesture-phase classifier. |
| `postgres` (managed, HA) | All relational state and the job queue; row-level security by tenant. |
| `objects` (S3-compatible bucket, KMS-encrypted) | Uploads, playback MP4, stage outputs; lifecycle rules for retention. |
| `registry` (bucket path plus `models.lock`) | Pinned model and adapter digests and calibration files; promotion records. |
| `observability` | OpenTelemetry traces, Prometheus metrics, structured logs without lesson text. |

Network: only `web`, `api` and `checkin` are public. GPU services and the database sit in private subnets with no internet egress. That is how the "no model provider sees lesson data" rule is enforced, not by policy alone.

## 5. Interfaces

### 5.1 Database (Postgres, migrations with Alembic)

Every tenant-owned table carries `tenant_id` and has a row-level security policy `tenant_id = current_setting('cadence.tenant')::uuid`. The API sets that setting per transaction from the session.

```
tenants(id uuid pk, name text, region text, retention_days int not null default 365,
        raw_retention_hours int not null default 24, created timestamptz)
users(id uuid pk, tenant_id uuid fk, issuer text, subject text, email text,
      role text check (role in ('teacher','admin')), created timestamptz,
      unique(issuer, subject))
sessions(digest bytea pk, user_id uuid fk on delete cascade, tenant_id uuid, expires timestamptz)
lessons(id uuid pk, tenant_id uuid, owner_id uuid fk, request text, created timestamptz,
        state text check (state in ('uploading','queued','running','ready','failed','deleting')),
        progress smallint check (progress between 0 and 100), stage text,
        profile jsonb, report jsonb, rev int not null default 1, attempt int not null default 0,
        media jsonb,          -- {"upload": key, "play": key, "bytes": n, "duration": s}
        models jsonb,         -- {"asr_primary": "cohere-transcribe-2.0@<sha>", ...}
        unique(owner_id, request))
jobs(id bigserial pk, tenant_id uuid, lesson_id uuid fk on delete cascade,
     kind text check (kind in ('analyze','explain')),
     state text check (state in ('queued','running','done','failed','cancelled')),
     attempt int not null default 0, lease_until timestamptz, worker text,
     error text, created timestamptz, updated timestamptz)
stage_results(lesson_id uuid fk on delete cascade, stage text, model text,
              output_key text, duration_ms int, created timestamptz,
              primary key (lesson_id, stage))
replies, votes, explanations  -- as today, plus tenant_id
rooms(id uuid pk, tenant_id uuid, lesson_id uuid fk on delete cascade, token_digest bytea,
      expires timestamptz, info jsonb, closed timestamptz)
audit(id bigserial pk, tenant_id uuid, user_id uuid, action text, target uuid, at timestamptz)
```

Job claim:

```
update jobs set state='running', attempt=attempt+1, worker=$1, lease_until=now()+interval '2 minutes'
where id = (select id from jobs where state='queued' or (state='running' and lease_until < now())
            order by created for update skip locked limit 1)
returning *
```

The orchestrator renews the lease every 30 s. A job whose `attempt` reaches 3 goes to `failed`.

### 5.2 Public API changes (everything else unchanged)

```
POST /api/uploads                      {bytes:int, type:str} -> {upload:uuid, parts:[{n:int, url:str}], part_size:int}
POST /api/uploads/{upload}/complete    Idempotency-Key header; form: profile (Profile JSON), consent="yes", etags:[{n,etag}]
                                       -> 202 {id:uuid}   (same id for a repeated key)
DELETE /api/uploads/{upload}           aborts the multipart upload
GET  /api/video/{uid}                  -> 302 to a 10-minute presigned URL for the playback MP4
POST /api/lesson/{uid}/live            -> {url:"https://checkin.<domain>/r/<room>#<token>", expires}
GET  https://checkin.<domain>/r/{room}/question   X-Room: <token>
POST https://checkin.<domain>/r/{room}/submit     X-Room: <token>, body = Reply (≤32 KB)
GET  /api/auth/login?tenant=<slug>     -> OIDC redirect;  GET /api/auth/callback -> session cookie
```

The CSRF header `X-Cadence: studio`, the `Sec-Fetch-Site` check, the 1.5 MB body limit on other routes and the per-owner queue limits stay as they are.

### 5.3 Internal inference APIs (private network, JSON over HTTP)

```
POST asr/v1/transcribe
  {audio_key:str, model:"primary"|"glossary", context_terms:[str] (≤200, glossary only),
   spans:[[start_s,end_s]] | null}
  -> {model:str, words:[{w:str, start:float, end:float, p:float|null}], language:str}

POST text/v1/classify
  {task:"claim"|"tone", items:[{id:str, a:str, b:str|null}]}   (b = statement for claim; null for tone)
  -> {model:str, adapter:str, results:[{id:str, probs:{label:float}}]}

POST text/v1/grammar
  {items:[{id:str, text:str}]}
  -> {model:str, adapter:str, results:[{id:str, edit:{index:int, replacement:str}|null, p:float}]}

POST vision/v1/keypoints   {frames_key:str, fps:float} -> {model:str, keypoints_key:str}
POST vision/v1/gestures    {keypoints_key:str}         -> {model:str, segments:[{start,end,kind,p}]}
```

`probs` come from the log-probabilities of the label tokens under a fixed prompt at temperature 0, so the existing threshold logic (`contradiction ≥ 0.92` and so on) keeps working with recalibrated values. Grammar output is constrained to the JSON schema with guided decoding, then passed through the existing `explain.grammar_edit` filter unchanged.

### 5.4 Stage graph for `analyze`

```
probe ─► transcode ─► audio ─┬─► pitch
                             ├─► asr_primary ─► asr_glossary(spans) ─► reconcile
                             └─ (frames) ─► keypoints ─► gestures
reconcile + pitch + gestures ─► enrich (coach.enrich) ─► report
```

Each stage writes its output to `objects://<tenant>/<lesson>/stages/<stage>.json`, then inserts its `stage_results` row. A retried job skips stages that already have a row. `reconcile` keeps the current rule: a glossary-pass word replaces a primary word only when the primary word is low-confidence or the two passes disagree, and the replacement matches a glossary term. Unresolved disagreements are flagged as today. The `explain` job kind runs claim and grammar checks for `/simplify`, as the in-process code does now, and caches results in `explanations`.

### 5.5 Report

Same keys as today, plus `models: {stage: "name@digest"}` and `runtime: {stage: seconds}`. The UI ignores keys it does not know.

## 6. Data flow and failure paths

**Main path.**
1. The browser asks `api` for upload URLs and puts the parts straight into the bucket.
2. `complete` verifies the parts, writes the lesson as `queued` and inserts the `analyze` job in one transaction.
3. An orchestrator claims the job and runs the stage graph, calling `media` locally and the GPU services over HTTP.
4. It writes the report, sets the lesson `ready` and deletes the raw upload once `raw_retention_hours` have passed.

| Failure | Handling |
|---|---|
| Upload abandoned | The bucket lifecycle aborts incomplete multipart uploads after 24 h; a lesson stuck in `uploading` for 24 h is deleted by the sweeper. |
| Bad or undecodable media | `probe` or `transcode` fails without retry. The lesson goes to `failed` with the existing plain-language message; the retry button reruns it. |
| GPU service down or overloaded | The stage retries 5 times with exponential backoff from 2 s to 60 s, then releases the job with its lease. Another attempt starts later. After 3 attempts the lesson is `failed` and an alert fires. |
| `asr_glossary` alone fails | The report ships from the primary pass with the alert used today when the second listen cannot finish. |
| `gestures` fails | The report ships without gesture cards and with the existing alert. |
| Orchestrator crashes mid-stage | The lease expires after 2 minutes, another worker claims the job and finished stages are skipped. A half-written object is harmless because only the `stage_results` row marks a stage done. |
| Lesson deleted while running | The orchestrator rechecks the lesson state at each stage boundary and each lease renewal, and stops. The sweeper deletes objects, then rows, as it does today. |
| Same upload completed twice | `unique(owner_id, request)` returns the existing id. |
| Two workers claim one job | `skip locked` plus the lease prevents it. A worker whose lease has lapsed fails its next write, because writes check `worker = me and lease_until > now()`. |
| Model upgraded during a job | The job pins model digests in `lessons.models` at its first stage. Services keep the previous version loaded until drained. |
| Database failover | The API returns 503 for writes for the failover window. Orchestrators lose their connection, their leases lapse and the jobs resume. |

## 7. Invariants (each needs a test)

1. A request authenticated for tenant A never reads or writes a row or object of tenant B. Test: two tenants, every endpoint, expect 404.
2. A job is run by at most one worker at a time. Test: two orchestrators, one job, assert a single `stage_results` row per stage and a rejected stale write.
3. Rerunning a finished stage changes nothing. Test: run `analyze` twice; reports compare equal and the row counts do not change.
4. Every report names the model digest behind each stage, and every digest is in `models.lock`. Test: report schema check.
5. Inference services have no route to the internet. Test: an egress probe from each GPU pod fails.
6. Deleting a lesson removes its objects and rows within 1 hour, and raw uploads disappear `raw_retention_hours` after processing. Test: the sweeper against a fake clock.
7. Thresholds are read from versioned calibration files whose values were fitted on validation data only. Test: each calibration file records its dataset digest, and that digest is not the test set's.
8. Grammar suggestions always pass `explain.grammar_edit`. Test: the existing grammar tests pointed at the service.
9. Tone labels are never used to order or score teachers, and Neutral is never shown (`service/text.py`). Test: the existing sentiment tests.
10. Every `/api` path and response shape that `ui/api.ts` uses, apart from upload, video and live, is unchanged. Test: contract test generated from `ui/api.ts`.

## 8. Training and model release (Kaggle)

- **Data.** Only commercially usable sets go into shipped weights: WANLI, AMI, People's Speech CC-BY, GigaSpeech, LibriSpeech, VoxPopuli, plus synthetic pairs labelled by an Apache-licensed teacher (Gemma 4 31B or Qwen4-35B-A3B, 4-bit on Kaggle). TED-LIUM, ANLI, BEA-2019 and Speak & Improve are used for evaluation only, or not at all.
- **Grammar.** Settled on 2026-12-24 with an encoder instead of a Gemma adapter: the shipped ELECTRA tagger is trained on AMI with injected errors, so it has no non-commercial ancestry.
- **Adapters.** QLoRA rank 16 per task on Gemma 4 12B, sequences up to 512 tokens. Each adapter is pushed to a private Hugging Face repo, pinned by commit in `models.lock`.
- **Evaluation gates before promotion**, each on a test set looked at once and logged in `ml/kaggle/LEDGER.md`:
  - **claim:** at least 300 in-domain pairs; contradiction recall and false flags at the calibrated threshold must beat the current encoder by more than the 95% interval.
  - **grammar:** the 1,000-sentence fresh slice method; false flags on correct sentences ≤ 0.5%.
  - **tone:** a new labelled set of at least 300 comments with at least 60 neutral; Neutral precision ≥ 0.80 or Neutral stays hidden.
  - **ASR:** a public lecture set (AMI, Earnings-22, a TED-LIUM evaluation split) plus glossary-term recall on lecture slides' terms.
- **Rollout.** A new adapter runs in shadow on 5% of jobs for a week, with results stored but not shown. Then a canary at 10%, watching the card vote rates, then full rollout. Rollback is a `models.lock` revert.

## 9. Capacity estimate (unmeasured)

Per 60-minute lesson on one H100:
- **Cohere pass:** about 1 s, from the card's 3,969x real time.
- **Nemotron on uncertain spans:** under 10% of the audio, about 10-40 s, from an assumed 100-400x open-source throughput.
- **Gemma:** about 1,500 short classification calls, batched, about 20-40 s.
- **RTMW:** 36,000 frames at 10 fps, assumed 1-3 ms each when batched, about 40-110 s.

The GPU work comes to about 2-3 minutes, inside the 10-minute target. At 2,000 lessons a day, that is about 70-100 GPU-hours a day, so about 4 H100 replicas at peak and fewer off-hours. Step 4 replaces these with measurements before any cost estimate goes to the owner.

## 10. Ways this fails, and the answer

1. **Benchmarks are not classrooms.** Every model above was ranked on public speech and text, and none on teaching audio, so real accuracy can come out lower than expected. Answer:
   - Collect a consented, labelled evaluation set of 20 lessons from pilot schools before launch.
   - Gate every promotion on it (section 8).
   - Keep per-card vote rates as the live signal.
   - Accepted risk: the first pilot schools see unproven accuracy, so the UI keeps its "possible" wording.
2. **GPU cost or capacity spikes at school hours.**
   - The queue absorbs bursts, with autoscaling on queue depth and a warm minimum of one replica from 07:00 to 18:00 in the tenant's region.
   - When the queue is over 30 minutes deep, the orchestrator skips `asr_glossary` and sets the existing alert, so the report arrives on time without it.
   - Accepted risk: lessons uploaded overnight wait for scale-up, about 5 minutes.
3. **Licence or legal block.**
   - OpenMDW-1.1, the MMPose and RTMW weights and the GRW data are unreviewed, and a hosted service holds recordings of teachers and possibly students.
   - Answer: step 0 is a licence read, with Parakeet as a ready fallback.
   - Launch needs a data processing agreement, per-tenant retention settings (already in the schema), region pinning and a third-party security review, as DECISIONS.md line 15 requires.
   - Accepted risk: none; launch waits on these.

## 11. Out of scope

- Real-time or streaming analysis during a live lesson.
- Speaker diarization and identifying students.
- Languages other than English.
- LLM-written explanations or rewrites; `simpler` and `break_up` stay rule-based.
- Mobile apps.
- SAML.
- Self-hosting by schools on their own hardware: the workstation build stays as it is, but it is not developed further.

## 12. Build order

Steps 1 and 2 use the two Kaggle GPU sessions in parallel. Step 3 runs alongside them on CPU.

| # | Step | Files | Done when | Who |
|---|---|---|---|---|
| 0 | Read the OpenMDW-1.1, MMPose/RTMW and GRW licences | `notes/SOURCES.md` | Each allowed or blocked for hosted commercial use, quoted | Opus inline |
| 1 | ASR bake-off on Kaggle: Cohere 2.0 (and Nano), Parakeet v3 with and without boosting, and Whisper turbo on AMI, Earnings-22 and TED-LIUM test. Measure WER with intervals, T4 speed, timestamp consistency and glossary-term recall. | `ml/kaggle/asr/*`, `ml/results/asr_gpu.jsonl` | Table of WER, timestamp error and term recall with intervals | `builder` (Sonnet) |
| 2a | Build the 300-pair in-domain claim test, plus validation, from public lecture transcripts | `ml/kaggle/nli/test300.json` | Two-pass labels; agreement reported | Opus plus `builder` |
| 2b | QLoRA of Gemma 4 12B on a Kaggle T4 for `claim`; DeBERTa-v3-large baseline | `ml/kaggle/text/*` | Trains in fp16 without divergence; one logged look at the test; decision recorded | `builder`, Opus reviews |
| 3 | Postgres schema, Alembic migrations, RLS, job queue with leases, object-store abstraction (MinIO in dev), presigned upload, contract test against `ui/api.ts` | `service/db/*`, `service/queue.py`, `service/storage.py`, `service/main.py`, `tests/` | Invariants 1, 2, 3, 6 and 10 pass in CI | `builder` with `model: "opus"`, then `reviewer` (concurrency, auth) |
| 4 | Inference services: vLLM configs for ASR and text, ONNX vision server, the internal API wrappers. Measure memory and throughput on one rented H100 (owner's yes on cost first). | `deploy/inference/*`, `service/clients/*` | Section 9 estimates replaced with measured numbers | `builder` |
| 5 | Orchestrator: stage graph, resume, model pinning, backoff, glossary-skip under backlog | `service/orchestrator.py`, `tests/` | Kill-a-worker and delete-mid-job tests pass | `builder` with `model: "opus"`, `reviewer` |
| 6 | OIDC sign-in, tenants, roles, audit log; hosted check-in | `service/auth/*`, `service/checkin.py`, `ui/` | Two-tenant isolation suite passes; check-in works from a phone on mobile data | `builder` with `model: "opus"`, `reviewer` at xhigh |
| 7 | Grammar and tone adapters; RTMW and the gesture classifier; calibration files | `ml/kaggle/*`, `ml/calibration/*` | Section 8 gates pass or the task keeps its current model | `builder`, Opus reviews |
| 8 | Infrastructure as code, CI/CD, observability, egress lockdown, load test at 2× peak | `deploy/terraform/*`, `.github/workflows/*` | Invariant 5 passes; p95 for a 60-minute lesson is 10 minutes or less at 2× load | `builder`, owner approves spend |
| 9 | Security review, data processing agreement, retention settings, pilot with consented evaluation lessons | `notes/*` | External review closed; pilot evaluation set labelled | Owner, Opus, `reviewer` |
