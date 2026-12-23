# Cadence | Feature and architecture guide

[Open the studio](http://127.0.0.1:8764/) · [Research and experiments](../Cadence-research.pdf) · [Installation and operations](../README.md)

Cadence helps a teacher find a passage that deserves another explanation. You can review the video on its own. To know how the class responded, collect replies and ask learners to apply the concept.

## A five-minute tour

The animated strand in the header is decorative. **Pause animation** stops it along with the other ambient effects. Use the three tracks under the recording for actual teaching evidence. The list of terms underneath is interactive. Choose a word to play its first use.


1. In **Studio**, open the sample lesson *Surface tension in space*. The recording is real. The 12 replies are simulated. The sample is separate from your account.
2. In **Coach**, select the first vocabulary note. Click **00:29**. The first mention is at 29.62 seconds. Three terms whose familiarity is unconfirmed appear close together. Four replies ask to revisit surface tension.
3. Open **Signals** and inspect the concept. Its first mention occurs in a passage of about 134 words per minute. The measured pitch drops 3.6 semitones relative to nearby speech. A hand appears in all 15 samples over the next three seconds. The teacher can replay that moment to check what the gesture meant.
4. Open **Transcript** and search for “molecules”. Play the passage to see how the teacher defines the idea. Select **Simplify my explanation**. At 00:36, compare the original with the shorter explanation of why a water drop stays round.
5. Under **Class pulse**, first explore **Simulation**. Then select **Demo replies**. In that separate example, 8 of 12 rate the lesson clear and 9 of 12 answer correctly. Two respondents give a high clarity rating and choose the wrong answer. This group may benefit from a second example even though the explanation felt easy to follow.
6. In **Rehearse**, use the class phrase “skin on water” as a starting point. Ask whether there is a separate layer to peel off. Explain how water molecules attract one another. Ask learners what might happen when two water drops meet.

## Working with your own lessons

| Control | What it does |
|---|---|
| Account | Create a local teacher account, sign in or sign out. The sample opens without a login. |
| New lesson | Upload an authorized English MP4, MOV or WebM. The app accepts up to 90 minutes, 2 GiB and 9 megapixels per frame. These limits have not been load-tested at maximum size. |
| Reuse a class profile | Carry forward subject, course, camera area and class materials. Choose a new title and question. |
| Teaching area | Analyze the full frame or the left, center or right 60%. Skip gestures for slides. The setting applies during processing. |
| Class settings | Supply definitions as one term = meaning per line, familiar words, de-identified learner language and approved course notes. Set one optional question with three choices and one correct answer. Clear replies before changing a live question. |
| Studio player | Play, pause, skip five seconds, seek, change speed, mute, toggle captions or use fullscreen. The pitch, hand and term tracks share a playhead. |
| Coach | Filter notes by Voice, Hands, Vocabulary or Practice. Inspect the reason, jump to the recording, review the suggested change and vote on usefulness. |
| Signals | Inspect pitch range, speech rate, possible questions, hand visibility, movement, sustained poses and concept evidence. Review alerts when a signal is unavailable. |
| Transcript | Search the recording, jump to a time, or choose **Follow video** to return to playback. **Show timing** reveals speaking speed and pauses. **Save text** exports the original transcript. |
| [Simplify my explanation](http://127.0.0.1:8764/?view=simplify) | **Words** explains terms and suggests shorter phrases. **Clarity** breaks up crowded passages or adds thinking time. **Grammar** suggests small changes to spoken English. **Accuracy** flags possible disagreements with related notes or definitions. **Save notes** keeps the suggestions separate from the recording. |
| Understanding | Choose the term your class question checks before sharing the form. Without a link, Cadence uses the correct choice only if it exactly matches a lesson term. See correct answers out of attempts, requests for another explanation and learners who say they could explain the term. One question cannot establish mastery. |
| Class pulse · Simulation | Compare simulated ratings for new, mixed and experienced classes. Select a learner, inspect the evidence, replay a passage and download the simulation. |
| [QR check-in](http://127.0.0.1:8764/?view=checkin) | Select the Wi-Fi adapter and start the session. Show a larger QR code or copy the link. Students can send feedback from a phone on the same trusted Wi-Fi. The sample opens a preview. End the check-in to close access. See [the operating guide](../README.md) for network and privacy constraints. |
| Class pulse · Class replies | See live classroom ratings, quiz responses, feelings and comments. For offline use, download an HTML form. Students return JSON files through a channel you arrange. Import up to 250 files per batch or add replies manually. The app checks form versions and duplicate reply IDs. It cannot verify one submission per person. |
| Student language | Review terms learners want repeated, their suggested wording, comments and experimental tone labels. Learners can report Interested, Unsure, Frustrated or Neutral. |
| Learning check | See counts by answer. Clarity counts ratings of 4 or 5 out of 5. Correctness excludes skipped answers. The mismatch count includes only high ratings paired with a wrong answer. |
| Rehearse and Export | Insert up to five vocabulary prompts into an editable transcript. Download the script, a teaching report as text or captions as WebVTT. Script edits affect the download. |
| Lessons | Find recordings by title, class or subject. Reopen a report, monitor a job, retry a failure or remove a lesson. Removal also cancels running work. Clear replies separately if needed. |
| Progress | Compare completed lessons by words per minute, pitch range, hand visibility, clarity and correctness. Compare similar topics with questions of similar difficulty. |
| Research | Open the evidence review, product comparisons, model evaluation and proposed classroom trial. |

## How the student agents work

[Simulation](http://127.0.0.1:8764/?view=pulse) uses 12 fictional profiles defined in [swarm.ts](../ui/swarm.ts). [SwarmPanel.tsx](../ui/SwarmPanel.tsx) displays their ratings. The browser runs the rules locally on the timed transcript and concept evidence. Opening this view requires no model download or external request. Changing the class experience or editing the lesson refreshes the simulation.

Each profile has a target pace, tolerance for new terms, time to consider a question and five weights. Each learner reviews passages lasting at least a second with four or more words and no transcription warning. For terms, pace, pauses, pitch and wrist movement, the profile combines the strongest concern (38%) with the mean (62%). Deductions use each category’s share of the profile’s total weight. The agent subtracts up to four points from five and rounds to the nearest whole rating. No observation incurs no deduction, so check coverage when interpreting high ratings. The displayed class average uses all 12 independent ratings.

Agents nominate their strongest concern above a threshold. Each then reviews those nominations and may cast a single vote, with a small bonus for peer support. An agent can abstain. Other votes never change the original ratings. The leading passage comes with a teaching suggestion and a playback link. These are repeatable scenarios based on chosen rules. They have no calibration against student outcomes. They never enter the replies table, learning checks, coaching preferences, normal report or Progress. Only the separate simulation export includes these ratings.

## Architecture for developers

The browser communicates with one Python application on the same Windows computer. A background worker starts a child process for each recording. The browser can close while the server continues processing.

~~~text
Teacher browser                         Offline learner form
React, TypeScript, Motion               JSON returned by the learner
          |                                    |
          +------ teacher imports replies -----+
          |
     FastAPI on 127.0.0.1:8764
          |--- Temporary classroom listener on a private address receives phone replies
          |--- SQLite stores accounts, sessions, jobs, reports, votes and replies
          |--- Local folders hold media and temporary processing files
          |--- Worker claims a queued lesson and starts a Python child process
          |       |--- FFmpeg prepares playback video, audio and frames
          |       |--- Praat estimates pitch
          |       |--- Whisper transcribes English speech and rechecks uncertain passages
          |       +--- MediaPipe tracks hands
          |
          |--- Concept matching joins timed evidence to class materials
          |--- Comment classifier estimates tone when replies arrive
          +--- Coaching rules rank suggestions for the current teacher
~~~

### Source map and data flow

| File | Responsibility |
|---|---|
| [run.py](../run.py) and [provision.py](../provision.py) | Check the model files against SHA-256 digests, start Uvicorn and open the browser. Setup downloads the weights. |
| [ui/main.tsx](../ui/main.tsx), [Player.tsx](../ui/Player.tsx), [forms.tsx](../ui/forms.tsx), [api.ts](../ui/api.ts) | Render screens and synchronized playback, send requests, build the offline ticket and prepare downloads. |
| [service/live.py](../service/live.py) and [ui/Live.tsx](../ui/Live.tsx) | Open a temporary room for the signed-in teacher. Serve a separate student form and receive replies. Display the QR code, monitor the count and refresh the affected lesson. |
| [service/main.py](../service/main.py) | Handle local sessions, validate input, check lesson ownership, stream recordings, protect edits with revision numbers and return updated reports. |
| [service/data.py](../service/data.py) | Manage SQLite transactions, job state, interruption recovery and queued deletion. One job runs at a time. The upload route checks for eight active or queued jobs. |
| [service/signals.py](../service/signals.py) | Validate media, convert it to H.264 playback video, extract mono audio at 16 kHz and compute timed measurements. |
| [service/coach.py](../service/coach.py) | Match vocabulary, find context and score each suggested action. |
| [service/explain.py](../service/explain.py) and [service/language.py](../service/language.py) | Group speech into passages, run grammar and reference checks locally, build rehearsal wording and count responses by term. |
| [ui/Simplify.tsx](../ui/Simplify.tsx) | Request more passages while the view is open, filter by concern, jump to the recording and export notes. |
| [service/text.py](../service/text.py) | Run local ONNX language models for matching notes and classifying feedback. |
| [ml/kaggle/tone/train.py](../ml/kaggle/tone/train.py) and [ml/kaggle/grammar/tagger.py](../ml/kaggle/grammar/tagger.py) | Train the comment tone classifier and the grammar tagger on Kaggle, separately from normal use. Teacher uploads do not retrain the models. |
| [tests/test_studio.py](../tests/test_studio.py) and [tests/browser.cjs](../tests/browser.cjs) | Check application behavior, model output and the browser workflow. |

### What the coaching rules look for

- **Voice.** Praat estimates pitch every 10 milliseconds. The graph groups observations into 200-millisecond intervals. The range covers the 10th through 90th percentiles of voiced pitch. A change below 1.4 semitones in magnitude can trigger an emphasis prompt. A change of at least 7 can trigger a request to check a jump. These thresholds are review prompts. Music and other speakers can distort the estimate.
- **Hands.** MediaPipe tracks up to two hands at five samples per second. A named pose needs at least three detections. Wrist movement is measured relative to hand size. A camera move can resemble a gesture. The model cannot establish the intended object.
- **Language.** Course definitions take precedence over a small built-in subject glossary. Repeated acronyms and word endings suggest additional candidates. A phrase such as “for example” near the first mention counts as a potential explanation. MiniLM looks for a related passage among up to 64 approved notes. A match does not verify conceptual accuracy.
- **Practice.** The rules look for the fastest substantial passage, short gaps after possible questions and missed answers. Transcript punctuation and silence can be misleading.
- **Preference.** A category receives a ranking adjustment of 0.5 × (useful votes − unhelpful votes) ÷ (total votes + 6). The adjustment stays below half a point in magnitude. A student's request to revisit a term carries more weight. A teacher can inspect the original passage before acting.
- **Sentiment.** A DeBERTa-v3 classifier fine-tuned on DynaSent and synthetic lesson comments reads each written reply. It withholds a label for fewer than three normalized words, for confidence below 0.75 and for Neutral. The [model card](../ml/MODEL_CARD.md) reports its results on test comments that were written by Claude models. Performance on real student replies is unknown.

### Operational boundaries

The default state folder contains a SQLite database and local videos. After successful processing, Cadence removes the input copy and keeps the converted recording. Passwords use Argon2 hashing. Session cookies expire after 12 hours. The app does not encrypt stored media, responses or downloaded reports. Keep them on a protected device.

The current version assumes a single dominant English speaker. It cannot reliably separate speakers, infer understanding from faces or determine whether advice caused better learning. One application question provides limited evidence. A later question on a new example gives the teacher a stronger basis for deciding whether to move on.
