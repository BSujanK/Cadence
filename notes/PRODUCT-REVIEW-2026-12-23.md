# Product-readiness review, 2026-12-23

A fresh-context Opus review asked one question of branch `production-architecture` at db6ee16: what would stop a school paying for Cadence today? It reviewed from code and the measured documents and did not run the app, because free RAM was 2.0 GB. The lead spot-checked findings 6 and 8 in the code. The owner ruled out billing work on 2026-12-23; the goal is a product worth paying for.

## Findings, most sale-blocking first

| # | Finding | Evidence | Planned fix | Where |
|---|---|---|---|---|
| 1 | Shipped grammar tagger is CC BY-NC-SA; tone head fitted on GPL-3.0 data | `notes/SOURCES.md:7`, `ml/MODEL_CARD.md:50` | Retrain both on commercially usable data | research running, then Kaggle |
| 2 | Single Windows PC install only | README, `main.py:126-128` | Build steps 3 and 6 | step 3 running |
| 3 | No workspace, roles, audit log or retention | `data.py:46` | Tenants and roles (step 3), audit table, retention setting, delete account and all data | after step 3 merge |
| 4 | No password change or recovery | `forms.tsx:87-90` | Change endpoint, recovery code at sign-up, admin reset | after step 3 merge |
| 5 | Data at rest unencrypted; consent is one unrecorded checkbox | README, `forms.tsx:391-395` | Store consent text and time on the lesson; encryption at rest in the hosted design | after step 3 merge |
| 6 | Live check-in needs a finished analysis | `live.py:346` | Check-in-only lesson created before the recording | after step 3 merge |
| 7 | About 19 min for a 30-min lesson, opaque wait | RTF 0.624; `main.tsx:985-1011` | ETA, tab title, notification (UI now); transcript-first publish and parallel stages (orchestrator, step 5) | UI running |
| 8 | Every failure shows the same message; Retry repeats deterministic failures | `data.py:212`, `data.py:144` | Probe at upload, store the child's reason, hide Retry when it cannot help | after step 3 merge |
| 9 | Accuracy flags show no strength and cannot be dismissed | `explain.py:357-367` | Strength band (UI now), DeBERTa-v3-large model (Kaggle now), "Not a conflict" control | partly running |
| 10 | Transcript cannot be corrected; uncertain words not shown | `coach.py:156` reads `edited`, nothing writes it | Underline low-confidence words, segment edit with `rev`, re-run enrich | after step 3 merge |
| 11 | Coaching list is noisy (13 cards on a 100 s demo) | `coach.py:285-363` | Dedupe, merge per term, top 5 | running |
| 12 | Class pulse opens on a simulated "clarity 3.x / 5" | `SwarmPanel.tsx:216-231` | Open on real replies, drop the number | UI running |
| 13 | Progress is a table, not a trend | `main.tsx:1271-1325` | Per-class trend and a pinned suggestion | later |
| 14 | Nothing to hand a mentor except .txt | `main.tsx:1531-1571` | Printable one-page summary, share a moment | later |
| 15 | Setup is heavy typing; 8 fixed subjects | `forms.tsx:299-390`, `main.py:217` | Notes import, free-text subject | after step 3 merge |
| 16 | One failed poll stops updates | `main.tsx:333-337` | Backoff | UI running |
| 17 | Laptop must stay awake | `main.tsx:1002` | Hosted processing | step 3 onward |
| 18 | Hz and semitones mean nothing to teachers | `main.tsx:1076-1081` | Plain observations | UI running |
| 19 | Timeline unusable for 90-min lessons | `Player.tsx:33-44` | Zoom or 5-minute chapters | later |
| 20 | Accessibility gaps | `Player.tsx`, icon buttons | aria-valuetext, labels, focus styles, signal table | UI running |
| 21 | Copy mixes "I" and "we" | `coach.py:297, 402` | One voice | running |
| 22 | Playful motion on by default | `Playful.tsx` | Reduced motion by default | UI running |
| 23 | No accuracy figures on classroom audio | §10.1 of the architecture | Consented 20-lesson pilot evaluation | owner |

## Features that would most raise what a school pays

1. A hosted school workspace with Google or Microsoft sign-in, an admin console, retention and an audit log.
2. Sharing a moment with a mentor, with comments and a printable summary.
3. A per-class progress loop: pin a suggestion, see whether the next lesson's quiz and student requests moved.
4. A check-in that works anywhere over HTTPS, before any recording is analysed.
5. Transcript first in under 10 minutes for an hour of video, an editable transcript, and notes import.
