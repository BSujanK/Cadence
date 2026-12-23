"""Evidence for coaching. Keep suggested wording separate from verbatim speech."""

import re
from difflib import SequenceMatcher

from . import language
from .coach import pattern

PLAIN = {
    "in order to": "to",
    "in conjunction with": "with",
    "in the majority of cases": "usually",
    "in close proximity to": "near",
    "has the ability to": "can",
    "have the ability to": "can",
    "in spite of the fact that": "although",
    "at the present time": "now",
    "is indicative of": "suggests",
    "make use of": "use",
    "makes use of": "uses",
    "commences": "starts",
    "commencing": "starting",
    "endeavor to": "try to",
    "a variety of different": "different",
    "due to the fact that": "because",
    "in the event that": "if",
    "in the absence of": "without",
    "in the vicinity of": "near",
    "for the purpose of": "for",
    "a large number of": "many",
    "a significant number of": "many",
    "prior to": "before",
    "subsequent to": "after",
    "at this point in time": "now",
    "as a consequence of": "because of",
    "in other words, in other words": "in other words",
    "utilize": "use",
    "utilizes": "uses",
    "utilizing": "using",
    "utilized": "used",
    "facilitate": "help with",
    "commence": "start",
    "approximately": "about",
    "demonstrate": "show",
    "demonstrates": "shows",
    "necessitates": "requires",
    "ascertain": "find out",
    "subsequently": "then",
    "consequently": "so",
    "therefore": "so",
    "nevertheless": "still",
    "comprehend": "understand",
    "numerous": "many",
    "predominantly": "mostly",
    "exhibits": "shows",
    "constitutes": "forms",
}
SWAP = re.compile(
    r"(?:\b(?P<art>an?)(?P<gap>\s+))?\b(?P<phrase>"
    + "|".join(re.escape(p) for p in sorted(PLAIN, key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)
ABILITY = {"has the ability to", "have the ability to"}
AFTER_VERB = re.compile(
    r"\b(?:to|will|would|can|could|may|might|must|shall|should)\s+$", re.IGNORECASE
)
VERB = re.compile(
    r"\b(?:is|are|was|were|be|been|has|have|had|do|does|did|can|could|will|would|shall|should|may|might|must)\b"
    r"|\w{3,}ed\b|\b(?:we|you|they|it|he|she|i)\s+\w+",
    re.IGNORECASE,
)
STOP = {
    "which",
    "there",
    "their",
    "would",
    "means",
    "these",
    "about",
    "could",
    "because",
    "every",
    "where",
    "those",
    "using",
}
SENTENCE = re.compile(r"(?<=[.!?;])\s+")
CLAUSE = re.compile(
    r"[.!?;]+(?:\s+|$)|,\s+but\s+|,?\s+(?:while|whereas|although)\s+", re.IGNORECASE
)
EXAMPLES = {
    "recursion": "Think of a folder that contains more folders. To count the files, count the files in each smaller folder the same way. Stop when there are no more folders inside.",
    "surface tension": "Why does a small drop of water stay round?",
    "velocity": "A car moving east at 30 km/h and a car moving west at 30 km/h have the same speed but different velocities.",
    "acceleration": "When a car turns a corner at a steady speed, its direction changes. That is acceleration too.",
    "algorithm": "Think of the steps you follow to sort a pile of cards.",
    "molecules": "A water molecule has two hydrogen atoms and one oxygen atom.",
    "microgravity": "Inside a spacecraft in orbit, the crew and their equipment fall together. That’s why they seem to float.",
    "photosynthesis": "A leaf uses light to make sugar from water and carbon dioxide.",
    "denominator": "In three quarters, the 4 tells us the whole was split into four equal parts.",
    "slope": "If a line rises two squares for each square to the right, its slope is two.",
}
WORD = re.compile(r"[\w’'-]+")


def units(report):
    result = []
    for i, s in enumerate(report["segments"]):
        prev = result[-1] if result else None
        text = s["text"].strip()
        verify = s.get("verify", False)
        if (
            prev
            and s["t"] - prev["end"] < 1.5
            and s["end"] - prev["t"] < 22
            and i - prev["index"] < 5
            and len(prev["text"]) + len(s["text"]) < 350
            and not re.search(r'[.?!…]["’”)]?$', prev["text"])
        ):
            start = len(prev["text"]) + 1
            prev["text"] += " " + text
            prev["end"] = s["end"]
            prev["uncertain"] |= verify
            if not verify:
                clear = prev["clear"]
                if clear and clear[-1][1] == start - 1:
                    clear[-1][1] = len(prev["text"])
                else:
                    clear.append([start, len(prev["text"])])
        else:
            result.append(
                {
                    "index": i,
                    "t": s["t"],
                    "end": s["end"],
                    "text": text,
                    "uncertain": verify,
                    # Stretches of the text that came from segments heard clearly.
                    "clear": [] if verify else [[0, len(text)]],
                }
            )
    return result


def grammar_edit(original, proposed):
    # Accept a single short, grammatical change. Reconstruct from the original so names,
    # numbers, punctuation, formulae and surrounding words cannot be rewritten.
    a = list(WORD.finditer(original))
    b = list(WORD.finditer(proposed))
    old = [m.group().lower() for m in a]
    new = [m.group().lower() for m in b]
    edits = [
        e
        for e in SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
        if e[0] != "equal"
    ]
    if len(edits) != 1:
        return None
    op, i, j, k, l = edits[0]
    if op != "replace" or j - i != 1 or l - k != 1:
        return None
    before, after = old[i], new[k]
    pairs = [
        {"am", "is", "are"},
        {"was", "were"},
        {"has", "have"},
        {"do", "does"},
        {"a", "an"},
        {"this", "these"},
        {"that", "those"},
    ]
    if any({before, after} <= p for p in pairs):
        reason = (
            "Choose the article that fits the next sound."
            if before in ("a", "an")
            else "Check which form goes with the person or thing you’re describing."
        )
    elif (
        before.isalpha()
        and after.isalpha()
        and min(len(before), len(after)) >= 2
        and (
            before in {after + "s", after + "es"}
            or after in {before + "s", before + "es"}
        )
    ):
        reason = "Check whether you mean one or more than one."
    else:
        return None
    token = a[i].group()
    replacement = b[k].group()
    if token[0].isupper():
        replacement = replacement[:1].upper() + replacement[1:]
    return original[: a[i].start()] + replacement + original[
        a[i].end() :
    ], f"Try “{replacement}” instead of “{token}”. {reason}"


def statement(text):
    return not re.search(
        r"\?|\b(?:wrong|false|mistake|misconception|suppose|imagine|if|some people|might think|incorrect|myth)\b",
        text,
        re.IGNORECASE,
    )


def content(text):
    return set(re.findall(r"[a-z]{5,}", text.lower())) - STOP


def clauses(text):
    return [c.strip() for c in CLAUSE.split(text) if len(c.split()) >= 4]


def references(text, terms, notes):
    # Only use a note with a shared teaching term or two content words. Each reference comes
    # with the subjects a clause must mention before it is compared with it.
    words = content(text)
    candidates = []
    for note in notes:
        overlap = len(words.intersection(re.findall("[a-z]{5,}", note.lower())))
        shared = [pattern(t["term"]) for t in terms if pattern(t["term"]).search(note)]
        if overlap >= 2 or shared:
            candidates.append((overlap, note, shared))
    if candidates:
        _, note, shared = max(candidates, key=lambda c: c[:2])
        yield "Your course notes", note, shared
    for term in terms:
        if term["hint"] and re.search(
            pattern(term["term"]).pattern
            + r"\s+(?:is|are|refers to|means|describes|equals|measures|does|has|represents|can be|will|cannot|never|always)\b",
            text,
            re.IGNORECASE,
        ):
            yield (
                ("Your glossary" if term["source"] == "Course" else "Subject glossary"),
                term["term"].capitalize() + " means " + term["hint"].rstrip(".") + ".",
                [pattern(term["term"])],
            )


def introduce(t, matched, profile):
    term = t["term"]
    hint = t["hint"].rstrip(".")
    context = {m["term"] for m in matched}
    if (
        profile["subject"] in {"Physics", "Chemistry"}
        and {"surface tension", "molecules"} <= context
        and term in {"surface tension", "molecules"}
    ):
        return "Think of a tiny drop of water. Its molecules pull on one another. That pull makes the surface tend to shrink, helping the drop stay round. We call this effect surface tension."
    if (
        term == "polar"
        and profile["subject"] == "Physics"
        and "positive" in hint
        and "negative" in hint
    ):
        return "One end of a water molecule is slightly positive. The other end is slightly negative. That’s what we mean when we say water is polar."
    example = EXAMPLES.get(term) if t["source"] == "Subject" else None
    definition = (
        (
            "Molecules are "
            if term == "molecules"
            else "“" + term[:1].upper() + term[1:] + "” means "
        )
        + hint
        + "."
    )
    return (example + " " if example else "") + definition


def simpler(text, protected):
    changes = []

    def replace(m):
        phrase = m.group("phrase")
        key = phrase.lower()
        if any(
            m.start("phrase") < end and m.end() > start for start, end in protected
        ) or (key in ABILITY and AFTER_VERB.search(m.string[: m.start("phrase")])):
            return m.group()
        word = PLAIN[key]
        changes.append("“" + phrase + "” → “" + word + "”")
        word = word.capitalize() if phrase[0].isupper() else word
        art = m.group("art")
        if not art:
            return word
        fixed = "an" if word[0].lower() in "aeiou" else "a"
        return (
            (fixed.capitalize() if art[0].isupper() else fixed) + m.group("gap") + word
        )

    return SWAP.sub(replace, text), list(dict.fromkeys(changes))


def break_up(text):
    # Keep cause, conditions and negation intact.
    for match in re.finditer(
        r"(?:;\s+|,\s+(?=(?:and |but |so |then |which means |because )\b))",
        text,
        re.IGNORECASE,
    ):
        a, b = text[: match.start()], text[match.end() :]
        if (
            min(len(a.split()), len(b.split())) < 4
            or re.search(r"^(if|unless|although|when|while)\b", a, re.IGNORECASE)
            or (match.group().startswith(",") and "," in a)
            or re.search(r"\bnot only\b", a, re.IGNORECASE)
            or not VERB.search(b)
        ):
            continue
        b = re.sub("^which means ", "that means ", b, flags=re.IGNORECASE)
        if b.lower().startswith("because "):
            continue
        return a + ". " + b[:1].upper() + b[1:]
    return text


def analyze(row, report, profile):
    text = row["text"]
    words = WORD.findall(text)
    matched = [t for t in report["terms"] if pattern(t["term"]).search(text)]
    teach = [t for t in matched if not t["known"] and t["hint"]]
    targets = [
        t for t in teach if t["index"] >= row["index"] and t["t"] <= row["end"] + 0.1
    ]
    reasons = {}
    reference = None
    source = None
    checked = False
    conflict = None
    corrected = text
    advice = []
    # Last stretch first, so a replacement does not move the ones still to be checked.
    for start, end in reversed(row["clear"]):
        part = text[start:end]
        if 3 <= len(WORD.findall(part)) <= 55 and not re.search(
            r"[={}<>]|https?://", part
        ):
            with language.inference:
                suggestion = grammar_edit(part, language.grammatical(part))
            if suggestion:
                corrected = corrected[:start] + suggestion[0] + corrected[end:]
                advice.insert(0, suggestion[1])
    if advice:
        reasons["Grammar"] = " ".join(dict.fromkeys(advice))
    if not row["uncertain"] and statement(text):
        notes = [
            n.strip()
            for line in profile["notes"].splitlines()
            for n in SENTENCE.split(line)
            if 8 <= len(n.strip()) <= 600
        ][:64]
        for src, ref, subjects in list(references(text, matched, notes))[:3]:
            contradiction = entailment = 0.0
            for clause in clauses(corrected):
                if not (
                    any(p.search(clause) for p in subjects)
                    if subjects
                    else len(content(clause) & content(ref)) >= 2
                ):
                    continue
                with language.inference:
                    scored = language.compare(ref, clause)
                if scored is None:
                    continue
                checked = True
                label, score = scored
                if label == "contradiction":
                    contradiction = max(contradiction, score)
                elif label == "entailment":
                    entailment = max(entailment, score)
            if contradiction >= 0.92:
                reasons["Accuracy"] = (
                    "This may disagree with "
                    + (
                        "the subject glossary"
                        if src == "Subject glossary"
                        else src.lower()
                    )
                    + ". Compare the two statements in context."
                )
                reference, source = ref, src
                conflict = contradiction
                break
            if entailment >= 0.9:
                reference, source = ref, src
                break
    protected = [
        match.span()
        for t in matched
        for match in pattern(t["term"]).finditer(corrected)
    ]
    simple, changes = simpler(corrected, protected)
    if changes:
        reasons["Words"] = "Use everyday wording. " + " · ".join(changes[:3])
    if targets:
        key = targets[0]["term"]
        reasons["Words"] = (
            reasons.get("Words", "")
            + " Introduce “"
            + key
            + "” with a familiar example."
        ).strip()
    splits = break_up(simple)
    if (
        len(words) >= 28
        or len(
            re.findall(
                r"\b(and|because|which|whereas|although|while|therefore|consequently)\b",
                text,
                re.IGNORECASE,
            )
        )
        >= 3
        or len(targets) >= 3
    ):
        reasons["Clarity"] = (
            "Several ideas arrive together. Give the class time to follow one before adding the next."
        )
    if not reasons:
        return None
    draft = corrected
    if targets and not changes and not reasons.get("Grammar"):
        draft = introduce(targets[0], matched, profile)
        if row["uncertain"]:
            draft += " Can you show me an example?"
    elif targets:
        draft = splits + " " + introduce(targets[0], matched, profile)
    elif "Clarity" in reasons and splits == simple and len(words) >= 12:
        # A rehearsal pause, not invented connective words.
        mid = len(simple.split()) // 2
        tokens = simple.split()
        breaks = [
            i
            for i, w in enumerate(tokens)
            if 4 < i < len(tokens) - 4
            and (
                w.lower()
                in {
                    "and",
                    "but",
                    "so",
                    "because",
                    "which",
                    "when",
                    "then",
                    "where",
                    "to",
                    "in",
                    "with",
                    "that",
                    "for",
                    "from",
                    "of",
                }
                or tokens[i - 1].endswith(",")
            )
        ]
        if breaks:
            cut = min(breaks, key=lambda i: abs(i - mid))
            draft = " ".join(tokens[:cut]) + " [pause] " + " ".join(tokens[cut:])
        else:
            draft = simple + " [pause] Which part would you like me to show again?"
    else:
        draft = splits
    if "Clarity" in reasons and draft == text:
        draft += " [pause] Which step should we go over together?"
    return {
        **row,
        "reasons": reasons,
        "draft": draft,
        "reference": reference,
        "source": source,
        "checked": checked,
        "conflict": conflict,
        "corrected": corrected if corrected != text else None,
    }


def evidence(doc):
    profile = doc["profile"]
    replies = doc["replies"]
    answer = [r for r in replies if r.get("answer") is not None]
    target = profile.get("checkTerm", "").strip().lower()
    if not target and profile.get("question"):
        choice = profile["choices"][profile["correct"]].strip().lower()
        if any(t["term"] == choice for t in doc["report"]["terms"]):
            target = choice
    terms = [t["term"] for t in doc["report"]["terms"]]
    if target and target not in terms:
        terms.append(target)
    return [
        {
            "term": t,
            "requests": sum(r["term"].lower() == t for r in replies),
            "confident": sum(t in r.get("understood", []) for r in replies),
            "linked": t == target,
            "answered": len(answer) if t == target else 0,
            "correct": sum(r["answer"] == profile["correct"] for r in answer)
            if t == target
            else 0,
        }
        for t in terms
    ]
