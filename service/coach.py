"""Concept-linked observations. Scores order review tasks, never rate people."""

import math
import re
import statistics
from collections import Counter

from .text import embed

MOTION = 0.38
LEXICON = {
    "Physics": {
        "surface tension": "the tendency of a liquid surface to shrink, like a stretched film",
        "cohesion": "the attraction between molecules of the same substance",
        "microgravity": "a condition in which objects seem nearly weightless as they fall together",
        "gravity": "the attraction between objects with mass",
        "velocity": "how fast something moves and in which direction",
        "acceleration": "the rate at which velocity changes, even when only direction changes",
        "inertia": "the tendency to keep the same velocity unless a net external force acts",
        "momentum": "mass multiplied by velocity in ordinary mechanics",
        "work": "energy transferred when a force acts along a displacement",
        "frequency": "the number of cycles in a unit of time",
        "refraction": "a change in wave direction that can occur when its speed changes",
        "displacement": "the change in position from start to finish, including direction",
    },
    "Chemistry": {
        "molecule": "a group of atoms bonded together as a unit",
        "polar": "having separated regions of positive and negative charge",
        "ion": "a particle with a net electric charge",
        "catalyst": "a substance that increases reaction rate and is regenerated in the process",
        "equilibrium": "the state in which forward and reverse reaction rates are equal",
    },
    "Mathematics": {
        "derivative": "the instantaneous rate of change at a point",
        "integral": "a quantity that accumulates many small contributions",
        "variable": "a symbol standing for a value",
        "function": "a rule assigning exactly one output to each allowed input",
        "denominator": "the bottom number, which tells how many equal pieces make one whole",
        "numerator": "the top number that counts the parts taken",
        "slope": "the change in height per unit of horizontal change on a line",
        "probability": "a number from zero to one describing how likely an event is",
        "hypotenuse": "the side opposite a right angle in a right triangle",
        "matrix": "a rectangular arrangement of entries in rows and columns",
    },
    "Biology": {
        "photosynthesis": "the process by which plants use light to make sugars from water and carbon dioxide",
        "adaptation": "an inherited feature that helps survival or reproduction in a particular environment",
        "cell": "the basic unit of living things",
        "enzyme": "a biological catalyst that speeds up a reaction",
        "diffusion": "net movement of particles down a concentration gradient",
        "osmosis": "net movement of water across a selective membrane toward lower water potential",
        "mitosis": "division of a cell nucleus into two genetically matching nuclei",
    },
    "Computer science": {
        "recursion": "solving a problem by calling the same procedure on simpler versions",
        "algorithm": "a precise sequence of steps for solving a problem",
        "variable": "a name that refers to a value",
        "loop": "a set of instructions that can repeat",
        "array": "a collection indexed by position",
        "function": "a reusable unit of code that may accept inputs and return a value",
        "abstraction": "showing essential features while hiding unnecessary detail",
        "overfitting": "learning quirks of training examples that do not generalize well",
    },
    "Economics": {
        "inflation": "a rise in the general price level over time",
        "opportunity cost": "the value of the best alternative you give up",
        "elasticity": "how strongly one quantity responds to a change in another, in percentage terms",
    },
    "English": {
        "metaphor": "describing one thing as another to suggest a similarity",
        "adjective": "a word describing a noun or pronoun",
        "alliteration": "a repeated initial consonant sound in nearby words",
    },
    "Other": {},
}


def pattern(term):
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)


def nonzero(a):
    return [v for v in a if v > 0]


def glossary(text):
    """The teacher's "term = meaning" lines."""
    terms = {}
    for entry in text.splitlines():
        term, _, meaning = entry.partition("=")
        if term.strip():
            terms[term.strip().lower()] = meaning.strip()
    return terms


def enrich(d, profile):
    lines = d["segments"]
    subject = profile["subject"]
    custom = glossary(profile["glossary"])
    vocab = {**LEXICON.get(subject, {}), **custom}
    whole = " ".join(s["text"] for s in lines)
    candidates = Counter(
        w.lower()
        for w in re.findall(r"\b[A-Za-z]{3,}\b", whole)
        if (w.isupper() and len(w) <= 8)
        or re.search(
            r"(?:tion|ics|ism|ity|logy|graph|sis|ence|ment|tive|ance|meter|morph|atic|gen|osis|ular|ous)$",
            w.lower(),
        )
        and len(w) > 6
    )
    for w, n in candidates.most_common(24):
        if (
            n >= 2
            and w
            not in {
                "station",
                "environment",
                "attention",
                "something",
                "information",
                "moment",
                "question",
                "different",
                "example",
                "important",
                "direction",
                "statement",
                "section",
                "situation",
                "explanation",
            }
            and w not in vocab
            and not any(w in v for v in vocab)
        ):
            vocab[w] = ""
    known = {s.strip().lower() for s in re.split("[,\n]", profile["familiar"])}
    track = d["voice"]["track"]
    own = d["voice"].get("median")
    vis = d["gestures"]["visible"]
    motion = d["gestures"]["motion"]
    start = [s["t"] for s in lines]
    for j, s in enumerate(lines):
        sec = max(0.25, s["end"] - s["t"])
        s["gap"] = round(
            max(0, (start[j + 1] if j + 1 < len(lines) else d["duration"]) - s["end"]),
            2,
        )
        s["rate"] = round(60 * len(s["text"].split()) / sec)
        s["question"] = "?" in s["text"]
    terms = []
    for term, hint in vocab.items():
        rx = pattern(term)
        hits = [
            (i, m.start()) for i, s in enumerate(lines) for m in rx.finditer(s["text"])
        ]
        if not hits:
            continue
        j, pos = hits[0]
        s = lines[j]
        t = s["t"]
        if s.get("words") and not s.get("edited"):
            index = len(s["text"][:pos].split())
            if index < len(s["words"]):
                t = s["words"][index][0]
        a = max(0, int(t * 5))
        b = int((t + 3) * 5)
        around = nonzero(track[max(0, a - 2) : a + 5])
        before = nonzero(track[max(0, a - 15) : max(0, a - 2)])
        solid = len(around) >= 5 and len(before) >= 8
        delta = (
            round(
                12 * math.log2(statistics.median(around) / statistics.median(before)), 1
            )
            if solid
            else None
        )
        shift = (
            round(12 * math.log2(statistics.median(around) / own), 1)
            if solid and own
            else None
        )
        frame = vis[a:b]
        exhibit = sum(bool(v) for v in frame)
        cue = " ".join(x["text"] for x in lines[j : j + 3] if x["t"] < t + 13)
        scaffold = bool(
            re.search(
                r"\b(i\.?e|like a|imagine|for example|for instance|means|refers to|we call|think of|in other words|defined as|is when|is called|such as|that is)\b",
                cue,
                re.IGNORECASE,
            )
        )
        terms.append(
            {
                "term": term,
                "hint": hint,
                "t": t,
                "index": j,
                "count": len(hits),
                "known": term in known,
                "source": "Course"
                if term in custom
                else "Subject"
                if hint
                else "Candidate",
                "exposure": len(rx.findall(profile["samples"])),
                "cue": scaffold,
                "delta": delta,
                "shift": shift,
                "visible": exhibit,
                "samples": len(frame),
                "motion": sum(v > MOTION for v in motion[a:b]),
                "gap": s["gap"],
                "rate": s["rate"],
            }
        )
    terms.sort(key=lambda x: x["t"])
    notes = [n.strip() for n in profile["notes"].splitlines() if len(n.strip()) >= 8][
        :64
    ]
    if notes and terms:
        vectors = embed(
            notes + [subject + " " + t["term"] + " " + t["hint"] for t in terms]
        )
        for item, row in zip(terms, vectors[len(notes) :] @ vectors[: len(notes)].T):
            i = int(row.argmax())
            if row[i] > 0.36:
                item["note"] = notes[i]
    for item in terms:
        item["cluster"] = sum(
            1
            for other in terms
            if abs(other["t"] - item["t"]) <= 10 and not other["known"]
        )
    total = sum(len(s["text"].split()) for s in lines)
    d.update(
        terms=terms,
        rate=round(total * 60 / d["duration"]) if total else None,
        wordCount=total or None,
        questions=sum(s["question"] for s in lines),
        visibility=round(100 * sum(bool(x) for x in vis) / len(vis)) if vis else None,
    )
    return d


def plan(d, profile, replies, prefs):
    """Empirical Bayes preference adjustment bounded by +/- 0.5 for each action type."""
    cards = []

    def add(kind, t, title, why, action, priority, term="", tag="", kinds=()):
        up, down = prefs.get(kind, (0, 0))
        pref = (up - down) / (up + down + 6) * 0.5
        key = f"{kind}-{t:.2f}-{term}{tag}"
        cards.append(
            {
                "id": key,
                "kind": kind,
                "kinds": list(kinds) or [kind],
                "t": t,
                "title": title,
                "why": why,
                "action": action,
                "term": term,
                "rank": round(priority + pref, 3),
            }
        )

    lines = d["segments"]
    for item in d["terms"]:
        name = item["term"]
        t = item["t"]
        hint = item["hint"]
        requests = [r for r in replies if r["term"].lower() == name]
        phrases = Counter(r["phrase"].strip() for r in requests if r["phrase"].strip())
        phrase = max(
            phrases,
            key=lambda w: phrases[w] + profile["samples"].lower().count(w.lower()),
            default="",
        )
        item.update(requests=len(requests), phrase=phrase)
        bridge = (
            f"Start with the class’s words, “{phrase}”. Ask where that comparison works and where it breaks down. "
            if phrase
            else ""
        )
        script = (
            f"“{name[:1].upper() + name[1:]} means {hint.rstrip('.')}.”"
            if hint
            else f"Show an example and ask, “What does {name} mean here?” Then explain it in your own words."
        )
        item["script"] = bridge + script
        # (priority, kind, title, why, action)
        found = []
        if requests or not (item["known"] or item["cue"]):
            why = []
            if requests:
                why.append(
                    f"{len(requests)} of {len(replies)} replies asked to hear about “{name}” again."
                )
            if item["cluster"] >= 3:
                why.append(
                    f"{item['cluster']} terms that may be new to the class came up close together."
                )
            if not item["cue"]:
                why.append(
                    "We couldn’t find an example or definition near this word. Check the transcript in case we missed one."
                )
            found.append(
                (
                    2
                    + min(4, len(requests) * 1.6)
                    + (0.6 if not item["cue"] else 0)
                    + min(3, item["cluster"]) * 0.18
                    + (0.25 if hint else 0)
                    - min(0.3, item["exposure"] * 0.1),
                    "Language",
                    f"{'Go over' if requests else 'Explain'} “{name}”",
                    " ".join(why),
                    bridge + ("Say, " if hint else "") + script,
                )
            )
        shift = item.get("shift")
        if (
            item["delta"] is not None
            and shift is not None
            and abs(item["delta"]) >= 7
            and abs(shift) >= 7
            and (item["delta"] > 0) == (shift > 0)
        ):
            found.append(
                (
                    1.7,
                    "Voice",
                    f"Listen to how you said “{name}”",
                    f"Your voice sounded much {'higher' if item['delta'] > 0 else 'lower'} on this word. Music or another voice can affect the estimate.",
                    f"Play it back. If the definition is hard to hear, say “{name}”, pause, then give one example.",
                )
            )
        if item["delta"] is not None and abs(item["delta"]) < 1.4:
            found.append(
                (
                    2.2,
                    "Voice",
                    f"Help “{name}” stand out",
                    "Your voice stayed at about the same pitch as you introduced this word. It may be easy to miss.",
                    f"Say “{name}” a little more slowly. Pause before you explain what it means.",
                )
            )
        if item["visible"] >= 4:
            moving = item["motion"] >= 3
            found.append(
                (
                    2.1,
                    "Gesture",
                    (
                        f"Hold still as you say “{name}”"
                        if moving
                        else f"Point out an example of “{name}”"
                    ),
                    (
                        f"There was a lot of movement just after “{name}”. Check whether the camera moved too."
                        if moving
                        else f"A hand was visible as you introduced “{name}”. Can students see what you’re referring to?"
                    ),
                    (
                        f"Point to the example and hold your hand there while you say “{name}”. Leave the diagram in view."
                        if moving
                        else f"Point to one example as you say “{name}”. If you’re sharing a screen, use your cursor."
                    ),
                )
            )
        if found:
            # Ranked before preferences, so a vote never changes which id the card has.
            found.sort(key=lambda o: -o[0])
            priority, kind, title = found[0][:3]
            add(
                kind,
                t,
                title,
                " ".join(o[3] for o in found),
                " ".join(o[4] for o in found),
                priority,
                name,
                kinds=[o[1] for o in found],
            )
    eligible = [
        s for s in lines if s["end"] - s["t"] > 2 and len(s["text"].split()) >= 6
    ]
    fast = max(eligible, key=lambda s: s["rate"], default=None)
    if fast and fast["rate"] > max(165, d["rate"] * 1.15):
        add(
            "Voice",
            fast["t"],
            "Slow down at this point",
            f"This was one of the fastest parts of the lesson. You said {len(fast['text'].split())} words in about {fast['end'] - fast['t']:.1f} seconds.",
            "Say the first idea, pause for a breath, then give an example before moving on.",
            2.4,
        )
    # The last segment's gap runs to the end of the recording, not to the next speech.
    gaps = [s for s in lines[:-1] if s["question"]]
    if gaps:
        q = min(gaps, key=lambda s: s["gap"])
        add(
            "Practice",
            q["t"],
            (
                "Give the class time to answer"
                if q["gap"] < 1
                else "Listen to the pause after this question"
            ),
            (
                "Someone spoke again almost immediately after this question."
                if q["gap"] < 1
                else f"The next words came about {q['gap']:.1f} seconds after the question. Check if someone had already answered."
            ),
            "If you want an answer, give everyone a moment to think before calling on someone.",
            2.6 if q["gap"] < 1 else 1.2,
        )
    elif lines and not any(s["question"] for s in lines):
        add(
            "Practice",
            lines[len(lines) // 2]["t"],
            "Check the idea before moving on",
            "We couldn’t spot a question in the transcript. We may have missed one.",
            "Show a new example and ask, “Which rule would you use here? How do you know?”",
            1.9,
        )
    if d["gestures"]["events"]:
        event = max(d["gestures"]["events"], key=lambda x: x["end"] - x["t"])
        add(
            "Gesture",
            event["t"],
            "Check that this gesture explains the idea",
            f"The video shows what looks like “{event['pose']}” for about {event['end'] - event['t']:.1f} seconds.",
            "Watch once with the sound off. Can you tell what you’re pointing to? Name it aloud as you point.",
            2.3,
        )
    elif d["visibility"]:
        motion = d["gestures"]["motion"]
        i = max(range(len(motion)), key=motion.__getitem__)
        if motion[i] > MOTION:
            add(
                "Gesture",
                max(0, i / 5 - 1),
                "Check what students can see",
                "The biggest hand movement appears here. Check whether the camera moved too.",
                "Point once and hold while you say the name. Make sure the object stays in view.",
                1.8,
            )
    missed = [
        r
        for r in replies
        if r["answer"] is not None and r["answer"] != profile["correct"]
    ]
    if missed:
        high = sum(r["clarity"] >= 4 for r in missed)
        add(
            "Practice",
            0,
            "Try the question with a new example",
            f"{len(missed)} {'reply had' if len(missed) == 1 else 'replies had'} the wrong answer."
            + (f" Of those, {high} rated the lesson clear." if high else ""),
            "Ask what made the wrong answer seem right. Work through a new example together and try another one tomorrow.",
            4.7,
            tag="missed",
        )
    cards.sort(key=lambda c: -c["rank"])
    for i, card in enumerate(cards):
        card["top"] = i < 5
    return cards
