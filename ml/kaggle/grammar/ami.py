"""Sentences from the AMI Meeting Corpus manual transcripts (CC BY 4.0), standard library only.

Source: https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip
(sha256 b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d). Each words/<meeting>.<speaker>.words.xml
file holds one speaker's words in time order; punctuation is a <w punc="true"> token. A sentence ends at
. ? ! or at a pause of more than two seconds. Hesitation fillers are dropped because the studio's speech
recogniser does not write them; everything else is kept as transcribed.
Meetings of one series (ES2002a-d, the same four people) share a split key, series(meeting).

Usage: python ml/kaggle/grammar/ami.py <zip> <out.jsonl>   writes {meeting, speaker, text} rows
"""

import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

FILLERS = {"um", "uh", "mm", "hmm", "mm-hmm", "uh-huh", "er", "erm", "ah", "eh", "uh-uh", "mm-mm", "huh"}
PAUSE_S = 2.0


def series(meeting):
    return meeting[:6]


def _flush(words, out):
    while words and words[0] in ",.?!":
        words.pop(0)
    text = ""
    for w in words:
        text += w if w in {",", ".", "?", "!"} or not text else " " + w
    text = re.sub(r"(?:,\s*)+([,.?!])", r"\1", text).strip(" ,")
    if text:
        out.append(text[0].upper() + text[1:])
    words.clear()


def speaker_sentences(xml_bytes):
    out, words, last_end = [], [], None
    for el in ET.fromstring(xml_bytes):
        if el.tag != "w" or el.text is None:
            continue
        token = el.text.strip()
        start, end = el.get("starttime"), el.get("endtime")
        if el.get("punc") == "true":
            if words:
                words.append(token)
                if token in ".?!":
                    _flush(words, out)
            continue
        if token.lower() in FILLERS:
            if words and words[-1] == ",":
                words.pop()
            continue
        if last_end is not None and start and float(start) - last_end > PAUSE_S and words:
            if words[-1] not in ".?!":
                words.append(".")
            _flush(words, out)
        words.append(token)
        if end:
            last_end = float(end)
    if words:
        _flush(words, out)
    return out


def sentences(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            m = re.fullmatch(r"words/(\w+)\.([A-Z])\.words\.xml", name)
            if m:
                for text in speaker_sentences(z.read(name)):
                    yield {"meeting": m.group(1), "speaker": m.group(2), "text": text}


if __name__ == "__main__":
    with open(sys.argv[2], "w", encoding="utf8") as f:
        for row in sentences(sys.argv[1]):
            f.write(json.dumps(row) + "\n")
