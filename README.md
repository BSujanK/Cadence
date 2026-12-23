# Cadence · Windows teaching studio

Use a short explanation to decide what to try in the next lesson. The first screen contains a real recorded demonstration with simulated student replies. Its results are separate from your library.

## Open the application

On the prepared computer, double-click **Start Cadence.cmd**. The browser opens [the studio](http://127.0.0.1:8764/). To stop a foreground session press Ctrl+C in its terminal. Closing the browser leaves the service running. Starting it twice opens the existing session.

On another Windows x64 computer extract the entire ZIP to a writable, private folder outside sync services. Install Python 3.13 x64 with pip on PATH. Run **Setup.cmd** from that folder, then **Start Cadence.cmd**. Before you run Setup, copy Cadence's own tone and grammar models into the folder (see [Models and licences](#models-and-licences)). Setup requires internet for packages and about 1.45 GB of model files. Reserve several GB for installation plus working space for recordings. Use a current Chrome or Edge browser. Node is only needed to rebuild the UI. Once installed the analysis runs locally on CPU. If setup is interrupted, rerun Setup.cmd. It checks downloaded model digests against models.lock. Setup installs packages with pip `--require-hashes`, so every package in requirements.txt must match its recorded hash. The MediaPipe gesture model comes from a Google URL that is not pinned to a content version, so its digest in models.lock is the only protection. If Google replaces the file, Setup fails until models.lock is deliberately updated.

## Models and licences

Setup downloads the speech, statement-comparison, sentence-embedding and gesture models. The comment tone classifier and the grammar tagger were trained for Cadence and are not published anywhere, so copy their files into these folders by hand:

| Folder | Files | Base model and training data |
|---|---|---|
| `weights/tone` | `config.json`, `tokenizer.json`, `model_quantized.onnx` | deberta-v3-base (MIT); DynaSent round 2 (CC BY 4.0) and synthetic comments written by Gemma 4 |
| `weights/tagger` | `config.json`, `tokenizer.json`, `tagger_quantized.onnx` | electra-base-discriminator (Apache 2.0); AMI Meeting Corpus transcripts (CC BY 4.0, the AMI Consortium) |

models.lock holds the SHA-256 of every file. Setup and Start Cadence stop if one is missing or differs. Results and limits are in [the model card](ml/MODEL_CARD.md), and the licence of every source is quoted in [the source notes](notes/SOURCES.md). The licence texts and attributions for the two models and their training data are in the `notices` folder. Keep them with any copy of the weights. The tone estimate comes from text a student wrote. It is separate from the feeling the student reports and from quiz outcomes.

## Studio controls

Use **Pause animation** in the top bar to stop the wave, moving terms and interactive footer. The choice is saved in this browser. The studio also respects the system setting for reduced motion. The colorful wave is an illustration. Look under the recording for the measured pitch, hand visibility and terminology.

Choose a term on the moving strip to play its first appearance. The strip pauses while you point to it. In **Class pulse**, choose a simulated student or swipe the displayed comment to move between profiles. Open any drop-down by clicking or tapping it, or use Enter or Space. Use arrow keys, type the start of a choice or press Home or End, then press Enter. Escape closes the menu.

## Review an explanation

1. Choose **New lesson**. Create a local account with a unique password of at least 12 characters. Keep it in a password manager. There is no email recovery.
2. Pick an authorized teacher-focused English video, ideally 2–5 minutes for a first run. Use MP4, MOV or WebM with a known duration, up to 90 minutes, 2 GiB and 9 megapixels per frame. Leave at least 4 GiB plus the input size free after upload. These are acceptance limits. Long recordings have not been load-tested.
3. Specify the class, subject and where the teacher is in frame. Disable hand analysis if several people are visible in that region. Aim for a single clear speaker. Add the terms and definitions you teach, words the class knows, approved examples of student wording and your lesson notes. Include a short application question with plausible wrong answers.
4. Open the [transcript](http://127.0.0.1:8764/?view=transcript) to search, play a passage or **Save text**. On new uploads Cadence listens again to unclear speech automatically. Older transcripts stay as recorded. Select [Simplify my explanation](http://127.0.0.1:8764/?view=simplify) to see simpler wording, possible grammar slips and statements that may conflict with your notes or glossary. Select a time to hear the original. **Save notes** downloads suggestions separately. The first analysis can take time on CPU. Reopening the lesson resumes work from saved passages.
5. Open [Class pulse](http://127.0.0.1:8764/?view=pulse) for a simulated review by 12 student agents. Change the class experience and select any avatar to see the rating breakdown and replay a flagged moment. **Save simulation** downloads a separate report. These are rule-based rehearsal scenarios. No student participated in this simulation.
6. For actual feedback, open [QR check-in](http://127.0.0.1:8764/?view=checkin) in an uploaded lesson. On the sample you can [preview the student form](http://127.0.0.1:8764/checkin.html#preview) without saving anything. To run a live session, follow the steps below.
7. In **Simplify my explanation → Understanding**, compare what learners say with answers to a question linked to one term. Set that term in Class settings before collecting replies. Skipped questions are excluded. For example, if most learners say “clear” but miss the application question, inspect the wrong choices, reteach the distinction and try a new question later. Check any student analogy for scientific accuracy. Use **Rehearse**, export a teaching report and compare a later recording under **Progress**.

## Run a QR check-in

1. Put your computer and the students’ phones on the same trusted classroom Wi-Fi. Finish any edits to your question and vocabulary first. Use a lesson title suitable for students and leave personal details out of the form.
2. Select **QR check-in**, check the Wi-Fi adapter, then **Start check-in**. Choose **Larger code** for projection or **Copy link** to share privately. Anyone with the link who can reach this computer can respond. No account or student name is required. The link uses local, unencrypted HTTP. Keep this to low-stakes, non-sensitive feedback.
3. Students scan the code with a phone camera. Each student chooses a rating and a feeling. The question, wording suggestions, comments and term choices are optional. **Send feedback** saves directly to the lesson. The student sees a receipt.
4. Stop projecting before you select **See replies**, since comments are private to the teacher. The code shows the current session count. **Class pulse → Class replies** includes all the lesson's replies, including earlier check-ins and offline imports. The studio checks for new replies every two seconds during collection. A retry with the same response ID counts once. Different browsers and cleared storage can permit additional responses.
5. **End check-in** closes the link and retains the replies. Closing the dialog lets collection continue. A room ends after 30 minutes at most, when the hosting session ends, when the lesson or its replies are removed, or when the service stops. Only one check-in runs per computer. Start a new one for a fresh code.

If the page cannot load, check that the phone is on the correct Wi-Fi, the computer is awake and the selected adapter is reachable. School networks or firewalls can prevent connections between devices. Follow school IT policy. The existing **Class replies → Check-in form** still works offline. Send the downloaded HTML form through an approved channel, collect the JSON files and use **Import**. Files and comments can identify learners even without names.

## Data and operation

This release targets one private workstation. Use an encrypted disk, a separate Windows profile and trusted local media. The teacher studio binds to 127.0.0.1. Starting a QR check-in opens a separate student-only listener on the chosen private IPv4 address and a temporary port. Do not expose it through a tunnel or reverse proxy. The local sign-in is an application boundary. Anyone who can read the state folder can access recordings and responses. App files are not encrypted at rest. Sessions last up to 12 hours. Sign out when finished.

The default state folder is **state** next to run.py. Set CADENCE_HOME to a private absolute path before startup to override it. Stop the server before copying the entire folder for backup or restore. Protect backups and exported reports separately. Remove lessons from the library to queue deletion, or remove replies separately. Keep the service running until deletion completes. File removal does not wipe external copies or guarantee forensic erasure. Check school policy and recording permissions before use.

One analysis runs at a time. A job whose worker stops is picked up again once its two-minute lease runs out, starting from the upload in object storage, up to three attempts. For a failed job check disk space, run Setup.cmd to restore dependencies and weights, then retry. If a recording cannot be decoded, export a standard MP4 with H.264 video and AAC audio. A missing channel is flagged. Review available evidence and try a clearer recording. The system cannot identify who spoke or whose hands were visible. It does not measure understanding from facial expressions, pitch or student sentiment.

## Database and storage

The studio keeps accounts, lessons and jobs in Postgres 17 and recordings in an S3-compatible bucket. For development, Docker Compose runs Postgres and MinIO on loopback ports. Copy .env.example to .env, change the passwords, then

~~~powershell
docker compose up -d --wait postgres minio
docker compose run --rm bucket
Get-Content .env | Where-Object { $_ -match '^\w+=' } | ForEach-Object { $n, $v = $_ -split '=', 2; Set-Item "env:$n" $v }
.venv/Scripts/alembic.exe -c service/db/alembic.ini upgrade head
.venv/Scripts/python.exe run.py
~~~

Alembic connects as the table owner (CADENCE_ADMIN_URL). The studio connects as CADENCE_APP_ROLE, which owns no tables and cannot bypass row-level security, so each request sees only its own tenant's rows. Set CADENCE_STORAGE=local to keep objects in CADENCE_HOME/objects instead of the bucket. The tests create and drop their own database on the same server and read missing settings from .env.

## Reproduce checks

From PowerShell in the extracted directory after setup

~~~powershell
.venv/Scripts/python.exe run.py --verify-only
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m tests.gestures
.venv/Scripts/ruff.exe check service tests ml run.py provision.py package_release.py
npm.cmd --prefix ui ci
npm.cmd --prefix ui run build
~~~

The pose smoke test uses public fixtures. For the browser test install Chrome and Node with Playwright available to require(). In a separate PowerShell window from the project root start an isolated service

~~~powershell
$env:CADENCE_HOME = "$PWD/work/qa"
.venv/Scripts/python.exe run.py --no-browser --port 8937
~~~

In the first window run

~~~powershell
.venv/Scripts/python.exe -c "import imageio_ffmpeg as f,subprocess;subprocess.run([f.get_ffmpeg_exe(),'-y','-loglevel','error','-ss','25','-i','assets/example.mp4','-t','18','-c:v','libx264','-c:a','aac','work/fixture.mp4'],check=True)"
node tests/browser.cjs
node tests/controls.cjs
# On a trusted network, with CADENCE_HOME set to work/qa on the isolated server
node tests/live.cjs
# Node 24, with the normal local studio running on port 8764
node --test tests/swarm.cjs
node tests/pulse.cjs
node tests/transcript.cjs
~~~

The [feature guide](notes/WALKTHROUGH.md) describes the current build. The original research PDF predates automatic second listens, the explanation tools and the current tone and grammar models. Read [the research brief](Cadence-research.pdf), [source notes](notes/SOURCES.md) and [design decisions](notes/DECISIONS.md). The comment tone classifier and the grammar tagger, their evidence and their limits are described in [the model card](ml/MODEL_CARD.md). Measurements of the speech and NLI models and the trials to improve them are in [the model work note](notes/MODEL-WORK-2026-12-16.md); its grammar section describes the earlier tagger. Run python package_release.py after rebuilding to create a checked ZIP. The ZIP holds no model files. Never package the state or work folders.

## Release boundary

Treat this as a private pilot. Before broader use, test the target accents, subjects, lighting and recording durations with consent. Check accessibility with teachers. Validate the recommendation rules and comment labels independently. Use a controlled delayed transfer assessment before claiming learning gains. Hosted use needs a separate security, privacy, retention, operational and institutional review.