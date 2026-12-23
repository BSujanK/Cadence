"""Text from a teacher's lesson notes, read in its own process because the file is untrusted."""

import io
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from pypdf import PdfReader

SUFFIXES = (".txt", ".md", ".docx", ".pdf")
MAX_BYTES = 5_000_000
MAX_XML = 5_000_000
MAX_PAGES = 60
NOTES_CHARS = 16000
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

UNREADABLE = "We couldn’t read this file. Save it again, or paste the text."

ENTRY = re.compile(
    r"^(?:[-*•]\s+|\d{1,2}[.)]\s+)?([^\W\d_][^=:–—]{1,89}?)\s*(=|:|\s[-–—]\s)\s*(\S.*)$"
)
# "Homework: page 4" has the shape of a definition and is not one.
HEADING = re.compile(
    r"\b(activity|aims?|answer|chapter|class|date|examples?|grade|homework|lesson|name"
    r"|notes?|objectives?|questions?|remember|section|subject|summary|task|teacher|time"
    r"|tip|title|topic|unit|warning)\b"
)


class Refused(Exception):
    pass


def plain(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", "replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", "replace")
    if "\0" in text:
        raise Refused("This file is not plain text.")
    return text


def word(data):
    """The paragraphs of the document body. Macros, links and embedded objects are never opened."""
    with zipfile.ZipFile(io.BytesIO(data)) as z, z.open("word/document.xml") as f:
        xml = f.read(MAX_XML + 1)
    if len(xml) > MAX_XML:
        raise Refused(
            "This document holds too much text. Paste the part you need instead."
        )
    if b"<!DOCTYPE" in xml:
        raise Refused(UNREADABLE)
    marks = {WORD + "tab": " ", WORD + "br": "\n"}
    return "\n".join(
        "".join(
            (e.text or "") if e.tag == WORD + "t" else marks.get(e.tag, "")
            for e in paragraph.iter()
        )
        for paragraph in ElementTree.fromstring(xml).iter(WORD + "p")
    )


def pdf(data):
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise Refused("This PDF is locked. Save an unlocked copy and try again.")
    text = ""
    for page in reader.pages[:MAX_PAGES]:
        text += page.extract_text() + "\n"
        if len(text) > NOTES_CHARS:
            break
    return text


def entries(text):
    """The lines that read as "term = meaning", in the form the glossary box takes."""
    found = {}
    for line in text.splitlines():
        match = ENTRY.match(line.replace("**", "").replace("__", ""))
        if not match:
            continue
        term, mark, meaning = (part.strip() for part in match.groups())
        words = len(term.split())
        # A single letter is a symbol in a formula, not a word to teach.
        if len(term) < 2 or words > 8:
            continue
        # Without "=", a short label before a phrase is the only safe reading.
        if mark != "=" and (
            words > 4 or len(meaning.split()) < 2 or HEADING.search(term.lower())
        ):
            continue
        found.setdefault(term.lower(), f"{term} = {meaning}")
    return list(found.values())[:80]


def extract(path):
    reader = {".docx": word, ".pdf": pdf}.get(path.suffix.lower(), plain)
    text = reader(path.read_bytes())
    lines = (re.sub(r"[^\S\n]+|[\x00-\x1f]", " ", x).strip() for x in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if not text:
        raise Refused(
            "We found no text in this file. A scanned page or a picture has none."
        )
    return {
        "notes": text[:NOTES_CHARS],
        "glossary": entries(text),
        "cut": len(text) > NOTES_CHARS,
    }


if __name__ == "__main__":
    try:
        result = extract(Path(sys.argv[1]))
    except Refused as error:
        result = {"error": str(error)}
    print(json.dumps(result))
