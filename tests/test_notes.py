import io
import zipfile

import pytest
from pypdf import PdfWriter

from service import main, notes
from tests.test_studio import client, register  # noqa: F401

LINES = [
    "Surface tension = the pull that holds the water surface together",
    "- **Polar molecule**: a molecule with a charged side",
    "2) Cohesion – water sticking to itself",
    "F = ma",
    "Homework: read page four",
    "We looked at water today: it was fun.",
]
GLOSSARY = [
    "Surface tension = the pull that holds the water surface together",
    "Polar molecule = a molecule with a charged side",
    "Cohesion = water sticking to itself",
]


def docx(document):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", document)
    return out.getvalue()


def body(*paragraphs):
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    text = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    return f'<w:document xmlns:w="{ns}"><w:body>{text}</w:body></w:document>'


def pdf(*lines, password=None):
    """A one-page PDF that writes each line in Helvetica."""
    show = "".join(
        f"BT /F1 12 Tf 40 {700 - 20 * i} Td ({x}) Tj ET\n" for i, x in enumerate(lines)
    )
    parts = [
        "<</Type/Catalog/Pages 2 0 R>>",
        "<</Type/Pages/Kids[3 0 R]/Count 1>>",
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        f"<</Length {len(show)}>>stream\n{show}endstream",
        "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for n, part in enumerate(parts, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj{part}endobj\n".encode("latin-1")
    table = "".join(f"{at:010} 00000 n \n" for at in offsets)
    out += (
        f"xref\n0 6\n0000000000 65535 f \n{table}"
        f"trailer<</Size 6/Root 1 0 R>>\nstartxref\n{len(out)}\n%%EOF"
    ).encode()
    if password is None:
        return out
    writer = PdfWriter(clone_from=io.BytesIO(out))
    writer.encrypt(password, algorithm="RC4-128")
    locked = io.BytesIO()
    writer.write(locked)
    return locked.getvalue()


def send(c, name, data):
    return c.post("/api/notes", files={"file": (name, data)})


@pytest.mark.parametrize(
    "name,data",
    [
        ("Water.txt", "\n".join(LINES).encode()),
        ("water.md", "\r\n".join(["# Water: a first look", *LINES]).encode("utf-16")),
        ("water.docx", docx(body(*LINES))),
    ],
)
def test_notes_fill_the_glossary_from_term_lines(client, name, data):  # noqa: F811
    register(client)
    r = send(client, name, data)
    assert r.status_code == 200
    assert r.json()["glossary"] == GLOSSARY
    assert "Homework: read page four" in r.json()["notes"]
    assert r.json()["cut"] is False


def test_text_is_read_from_a_pdf(client):  # noqa: F811
    register(client)
    r = send(client, "water.pdf", pdf("Cohesion = water sticking to itself"))
    assert r.json() == {
        "notes": "Cohesion = water sticking to itself",
        "glossary": ["Cohesion = water sticking to itself"],
        "cut": False,
    }


def test_long_notes_are_cut_to_what_the_form_holds(client):  # noqa: F811
    register(client)
    r = send(client, "long.txt", b"water " * 4000).json()
    assert len(r["notes"]) == notes.NOTES_CHARS and r["cut"] is True


@pytest.mark.parametrize(
    "name,data,status,detail",
    [
        (
            "notes.docm",
            docx(body("Hello")),
            415,
            "Use a .txt, .md, .docx or .pdf file.",
        ),
        ("notes.docx", b"not a zip", 415, notes.UNREADABLE),
        ("notes.pdf", b"not a pdf", 415, notes.UNREADABLE),
        (
            "notes.docx",
            docx('<!DOCTYPE x [<!ENTITY a "b">]>' + body("&a;")),
            422,
            notes.UNREADABLE,
        ),
        (
            "notes.docx",
            docx(body("x" * notes.MAX_XML)),
            422,
            "This document holds too much text. Paste the part you need instead.",
        ),
        (
            "notes.pdf",
            pdf("Secret", password="open"),
            422,
            "This PDF is locked. Save an unlocked copy and try again.",
        ),
        (
            "scan.pdf",
            pdf(),
            422,
            "We found no text in this file. A scanned page or a picture has none.",
        ),
        ("photo.txt", b"\x89PNG\x00\x00", 422, "This file is not plain text."),
        ("big.txt", b"a" * (notes.MAX_BYTES + 1), 413, "Use a notes file up to 5 MB."),
    ],
)
def test_notes_that_cannot_be_used_are_refused(client, name, data, status, detail):  # noqa: F811
    register(client)
    r = send(client, name, data)
    assert (r.status_code, r.json()["detail"]) == (status, detail)


def test_only_a_signed_in_teacher_can_import_notes(client):  # noqa: F811
    assert send(client, "a.txt", b"hello").status_code == 401


@pytest.mark.parametrize("subject,status", [("Marine biology", 201), ("   ", 422)])
def test_a_teacher_may_name_any_subject(client, subject, status):  # noqa: F811
    register(client)
    r = client.post(
        "/api/checkins",
        headers={"Idempotency-Key": "own-subject-01"},
        json={**main.demo()["profile"], "subject": subject},
    )
    assert r.status_code == status
