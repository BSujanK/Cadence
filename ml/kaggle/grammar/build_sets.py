"""Build the AMI grammar test and validation sets from the first-pass annotation below.

Run once from the checkout root after unpacking AMI (see ami.py):
  python ml/kaggle/grammar/build_sets.py work/data/ami/ami_manual.zip
Sentences are a seeded random sample (5-40 words, de-duplicated) of held-out meeting series: 50 per test
series, 37-38 per validation series. No series is used by more than one of test, validation and training.
REAL: sentences that already contain one error fixable by a single closed-class swap -> (old, new[, nth]).
OTHER: sentences with errors outside that class (informational; no edit is expected from the tagger).
CORRUPT: hand-chosen single closed-class errors added to correct sentences -> (old, new[, nth]).
Writes ml/kaggle/grammar/test300.json and validation150.json. label2, fix2, corrupted_check and resolution come
from the blind second labelling and are kept from the existing files when a rebuild finds the same sentence.
"""

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ami import sentences, series  # noqa: E402

HERE = Path(__file__).parent
TEST_SERIES = ["ES2004", "IS1003", "TS3003", "EN2005", "IB4005", "IN1013"]
VALID_SERIES = ["ES2009", "IS1006", "TS3010", "IN1007"]
WORD = re.compile(r"[\w’'-]+")

REAL = {
    "t051": ("point", "points"), "t079": ("shape", "shapes", 2), "t092": ("channel", "channels"),
    "t119": ("device", "devices"), "t155": ("requirement", "requirements"), "t203": ("month", "months"),
    "t226": ("uses", "use"), "t285": ("a", "an"),
    "t192": ("does", "do"), "t298": ("heaps", "heap"),
    "v096": ("cost", "costs"), "v116": ("that", "those"),
    "v144": ("a", "an"),
}
OTHER = {
    "t007", "t020", "t039", "t054", "t057", "t063", "t065", "t067", "t072", "t078", "t089", "t096", "t099",
    "t102", "t111", "t128", "t138", "t146", "t147", "t162", "t186", "t190", "t191", "t208", "t212", "t256",
    "t261", "t267", "t271", "t283",
    "v021", "v043", "v048", "v054", "v058", "v061", "v063", "v067", "v071", "v073", "v081", "v082", "v097",
    "v112", "v117", "v119", "v120", "v122", "v126", "v127", "v130", "v146", "v148",
}
CORRUPT = {
    "t001": ("Does", "Do"), "t002": ("are", "is"), "t003": ("does", "do"), "t004": ("is", "are"),
    "t005": ("minutes", "minute"), "t006": ("an", "a"), "t008": ("changes", "change"), "t009": ("things", "thing"),
    "t010": ("was", "were"), "t012": ("issues", "issue"), "t013": ("minutes", "minute"), "t015": ("are", "is"),
    "t016": ("a", "an"), "t021": ("an", "a"), "t022": ("things", "thing"), "t024": ("are", "is"),
    "t025": ("does", "do"), "t028": ("was", "were"), "t029": ("has", "have"), "t031": ("are", "is"),
    "t032": ("Is", "Are"), "t034": ("users", "user"), "t035": ("features", "feature"), "t037": ("a", "an"),
    "t038": ("is", "are"), "t040": ("symbols", "symbol"), "t042": ("a", "an"), "t044": ("a", "an"),
    "t048": ("things", "thing"), "t049": ("Do", "Does"), "t050": ("was", "were"), "t053": ("a", "an"),
    "t055": ("a", "an"), "t059": ("buttons", "button"), "t062": ("are", "is"), 
    "t075": ("have", "has"), "t076": ("a", "an"), "t084": ("is", "are"), 
    "t088": ("is", "are"), "t094": ("directions", "direction"), "t100": ("have", "has"), "t101": ("goes", "go"),
    "t103": ("an", "a"), "t104": ("are", "is"), "t105": ("a", "an"), "t106": ("an", "a"), "t107": ("stays", "stay"),
    "t109": ("a", "an"), "t110": ("Does", "Do"), "t117": ("were", "was"), "t120": ("a", "an"),
    "t123": ("starts", "start"), "t124": ("was", "were"), "t125": ("are", "is"), "t126": ("were", "was"),
    "t131": ("Have", "Has"), "t134": ("prefer", "prefers"), "t135": ("are", "is"),
    "t140": ("a", "an"), "t143": ("are", "is"), "t145": ("was", "were"),
    "t148": ("requirements", "requirement"), "t152": ("speakers", "speaker"), "t156": ("an", "a"),
    "t157": ("are", "is"), "t160": ("is", "are"), "t161": ("have", "has"), "t164": ("chunks", "chunk"),
    "t166": ("Have", "Has"), "t167": ("is", "are"), "t170": ("are", "is"),
    "t171": ("are", "is"), "t173": ("was", "were"), "t175": ("are", "is"), "t178": ("relations", "relation"),
    "t182": ("things", "thing"), "t188": ("others", "other"), "t189": ("are", "is"), "t193": ("features", "feature"),
    "t196": ("says", "say"), "t197": ("decisions", "decision"), "t198": ("years", "year"), 
    "t201": ("Is", "Are"), "t202": ("books", "book"), "t204": ("views", "view"), "t209": ("depends", "depend"),
    "t211": ("has", "have"), "t215": ("are", "is"), "t216": ("have", "has"), "t218": ("are", "is"),
    "t220": ("does", "do"), "t221": ("works", "work"), "t225": ("agree", "agrees"), "t227": ("have", "has"),
    "t230": ("is", "are"), "t231": ("is", "are"), "t232": ("differences", "difference"), "t234": ("is", "are"),
    "t235": ("are", "is"), "t236": ("is", "are"), "t237": ("problems", "problem"), 
    "t246": ("means", "mean"), "t249": ("students", "student"), "t251": ("are", "is"), "t258": ("are", "is"),
    "t260": ("is", "are"), "t266": ("a", "an"), "t270": ("were", "was"),
    "t273": ("are", "is"), "t274": ("knows", "know"), "t279": ("are", "is"), "t282": ("is", "are"),
    "t288": ("is", "are"), "t291": ("was", "were"), "t292": ("knows", "know"), "t293": ("coders", "coder"),
    "t294": ("bits", "bit"), "t295": ("is", "are"), "t300": ("problems", "problem"),
    "v001": ("a", "an"), "v002": ("a", "an"), "v003": ("a", "an"), "v006": ("types", "type"), "v008": ("ones", "one"),
    "v012": ("a", "an"), "v013": ("pensioners", "pensioner"), "v015": ("is", "are"), "v016": ("have", "has"),
    "v017": ("a", "an"), "v027": ("a", "an"), "v028": ("looks", "look"),
    "v033": ("needs", "need"), "v035": ("is", "are"), "v037": ("interfaces", "interface"),
    "v039": ("presentations", "presentation"), "v041": ("are", "is"), "v042": ("are", "is"),
    "v045": ("features", "feature"), "v049": ("is", "are"), "v051": ("like", "likes"), "v055": ("buttons", "button"),
    "v056": ("a", "an"), "v059": ("want", "wants"), "v060": ("are", "is"), "v062": ("is", "are"),
    "v065": ("is", "are"), "v068": ("have", "has"), "v075": ("seems", "seem"), "v076": ("settings", "setting"),
    "v079": ("is", "are"), "v080": ("have", "has"), "v084": ("was", "were"), "v086": ("minutes", "minute"),
    "v087": ("features", "feature"), "v088": ("a", "an"), "v090": ("is", "are"), "v091": ("a", "an"),
    "v093": ("has", "have"), "v095": ("do", "does"), "v098": ("have", "has"), "v101": ("a", "an"),
    "v103": ("is", "are"), "v104": ("is", "are"), "v105": ("is", "are"), "v106": ("have", "has"), "v108": ("a", "an"),
    "v109": ("have", "has"), "v115": ("is", "are"), "v118": ("a", "an"),
    "v123": ("a", "an"), "v125": ("are", "is"), "v128": ("are", "is"), "v129": ("is", "are"), "v133": ("have", "has"),
    "v135": ("times", "time"), "v137": ("is", "are"),
    "v138": ("have", "has"), "v140": ("is", "are"), "v141": ("have", "has"), "v142": ("a", "an"),
    "v150": ("was", "were"),
}


def pick(rows, ser, k):
    pool = [r for r in rows if series(r["meeting"]) == ser and 5 <= len(r["text"].split()) <= 40]
    random.shuffle(pool)
    out, seen = [], set()
    for r in pool:
        if r["text"].lower() not in seen:
            seen.add(r["text"].lower())
            out.append(r)
        if len(out) == k:
            return out
    raise ValueError(ser)


def replace(text, edit):
    old, new, nth = (*edit, 1) if len(edit) == 2 else edit
    hits = [m for m in WORD.finditer(text) if m.group() == old]
    m = hits[nth - 1]
    return text[: m.start()] + new + text[m.end():]


def build(sample, prefix):
    items = []
    for i, r in enumerate(sample, 1):
        rid = f"{prefix}{i:03d}"
        fix = replace(r["text"], REAL[rid]) if rid in REAL else None
        bad = replace(r["text"], CORRUPT[rid]) if rid in CORRUPT else None
        assert not (fix and bad), rid
        items.append({
            "id": rid, "meeting": r["meeting"], "speaker": r["speaker"], "text": r["text"],
            "label": "error" if fix else "ok", "fix": fix, "other_error": rid in OTHER,
            "corrupted": bad, "label2": None, "fix2": None, "corrupted_check": None, "resolution": None,
        })
    return items


if __name__ == "__main__":
    rows = list(sentences(sys.argv[1]))
    random.seed(2026)
    test = [r for s in TEST_SERIES for r in pick(rows, s, 50)]
    valid = [r for s, k in zip(VALID_SERIES, [38, 38, 37, 37]) for r in pick(rows, s, k)]
    for name, sample, prefix in (("test300.json", test, "t"), ("validation150.json", valid, "v")):
        path = HERE / name
        old = json.loads(path.read_text(encoding="utf8")) if path.exists() else None
        about = old["about"] if old else "pending second labelling"
        items = build(sample, prefix)
        second = {x["id"]: x for x in old["items"]} if old else {}
        for x in items:
            if x["id"] in second and second[x["id"]]["text"] == x["text"]:
                for key in ("label2", "fix2", "corrupted_check", "resolution"):
                    x[key] = second[x["id"]][key]
        path.write_text(json.dumps({"about": about, "items": items}, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf8")
        print(name, len(sample))
