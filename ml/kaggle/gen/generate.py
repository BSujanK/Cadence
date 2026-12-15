"""Kaggle GPU: synthetic classroom data from Qwen2.5-7B-Instruct (public weights, no user data).

Writes /kaggle/working/
  concepts.json   subject -> concepts
  nli.json        {concept, subject, definition, statement, kind, intended, qwen{contradiction,entailment,neutral}}
  sentences.json  {concept, subject, text} spoken teacher sentences for grammar distillation
"""

import json
import random
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

random.seed(7)
NAME = "Qwen/Qwen2.5-7B-Instruct"
OUT = "/kaggle/working/"
SUBJECTS = [
    "physics", "chemistry", "biology", "earth science", "astronomy", "algebra", "geometry",
    "calculus", "statistics", "probability", "computer science", "programming", "data structures",
    "economics", "accounting", "business studies", "geography", "history", "civics", "psychology",
    "sociology", "philosophy", "English grammar", "literature", "linguistics", "music theory",
    "art history", "nutrition", "human anatomy", "ecology", "genetics", "electronics",
    "mechanical engineering", "civil engineering", "environmental science", "medicine",
    "law", "political science", "climate science", "machine learning",
]
PER_SUBJECT = 12

tok = AutoTokenizer.from_pretrained(NAME)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    NAME, torch_dtype=torch.float16, device_map="auto"
).eval()


def chat(prompts, max_new=700, temperature=0.8):
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for p in prompts
    ]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            pad_token_id=tok.eos_token_id,
        )
    return [tok.decode(o[enc.input_ids.shape[1] :], skip_special_tokens=True) for o in out]


def batched(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def parse_json(text):
    m = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
    try:
        return json.loads(m.group()) if m else None
    except json.JSONDecodeError:
        return None


t0 = time.time()
concepts = {}
for group in batched(SUBJECTS, 10):
    replies = chat(
        [
            f"List {PER_SUBJECT + 4} distinct key terms a teacher defines when teaching {s} "
            "to secondary or first-year university students. Return a JSON array of short strings only."
            for s in group
        ],
        max_new=300,
        temperature=0.7,
    )
    for s, r in zip(group, replies):
        items = parse_json(r) or []
        concepts[s] = [c for c in items if isinstance(c, str) and 2 < len(c) < 40][:PER_SUBJECT]
Path(OUT + "concepts.json").write_text(json.dumps(concepts, indent=1))
print("concepts", sum(map(len, concepts.values())), round(time.time() - t0), flush=True)

NLI_PROMPT = """You help build a test of whether a sentence agrees with a glossary definition.
Term: {c} (subject: {s})
Write a one-sentence glossary definition of the term. Then write statements a teacher might say aloud in class, in plain spoken English, each one sentence:
- "paraphrase": two statements that restate the definition in other words (they follow from it).
- "contrast": two TRUE statements that contrast the term with a related term, using a negation such as "not", "unlike" or "does not" (they must stay consistent with the definition).
- "related": one TRUE fact about the term that the definition does not state.
- "contradiction": two statements that conflict with the definition: one plainly, one subtly (swap a property, reverse a relation, or change a quantity).
Return JSON only: {{"definition": "...", "statements": [{{"kind": "paraphrase", "text": "..."}}, ...]}}"""

INTENDED = {
    "paraphrase": "entailment",
    "contrast": "neutral",
    "related": "neutral",
    "contradiction": "contradiction",
}
pairs = []
jobs = [(s, c) for s, cs in concepts.items() for c in cs]
for group in batched(jobs, 16):
    replies = chat([NLI_PROMPT.format(c=c, s=s) for s, c in group], max_new=450)
    for (s, c), r in zip(group, replies):
        d = parse_json(r)
        if not isinstance(d, dict) or not isinstance(d.get("definition"), str):
            continue
        for st in d.get("statements", []):
            if isinstance(st, dict) and st.get("kind") in INTENDED and isinstance(st.get("text"), str):
                pairs.append(
                    {
                        "subject": s,
                        "concept": c,
                        "definition": d["definition"].strip(),
                        "statement": st["text"].strip(),
                        "kind": st["kind"],
                        "intended": INTENDED[st["kind"]],
                    }
                )
print("nli pairs", len(pairs), round(time.time() - t0), flush=True)

JUDGE = (
    "Reference definition: {p}\n"
    "Teacher's statement: {h}\n\n"
    "Compare the statement with the definition only. Answer 'contradiction' if the statement "
    "says something the definition rules out, 'entailment' if the definition implies the statement, "
    "and 'neither' if the statement is consistent with the definition but not implied by it, "
    "for example when it adds other facts or contrasts the term with something else. "
    "Answer with one word."
)
ids = [tok.encode(w, add_special_tokens=False)[0] for w in ["contradiction", "entailment", "neither"]]
for group in batched(pairs, 16):
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": JUDGE.format(p=x["definition"], h=x["statement"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for x in group
    ]
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        prob = model(**enc).logits[:, -1, ids].float().softmax(-1).tolist()
    for x, p in zip(group, prob):
        x["qwen"] = dict(zip(["contradiction", "entailment", "neutral"], p))
Path(OUT + "nli.json").write_text(json.dumps(pairs, indent=1))
print("judged", round(time.time() - t0), flush=True)

SENT_PROMPT = (
    "Write 25 different sentences a teacher might say aloud while explaining {c} in a {s} class. "
    "Use natural spoken English: some short, some long with lists or 'because'/'which' clauses, "
    "a few questions to the class, a few contractions. No numbering, one sentence per line, nothing else."
)
sentences = []
for group in batched(jobs, 16):
    replies = chat([SENT_PROMPT.format(c=c, s=s) for s, c in group], max_new=900)
    for (s, c), r in zip(group, replies):
        for line in r.splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
            if 4 <= len(line.split()) <= 45:
                sentences.append({"subject": s, "concept": c, "text": line})
    Path(OUT + "sentences.json").write_text(json.dumps(sentences))
print("sentences", len(sentences), round(time.time() - t0), flush=True)
