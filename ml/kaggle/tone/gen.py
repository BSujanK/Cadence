"""Kaggle (T4): synthetic student comments about a lesson, written by google/gemma-4-12B-it (Apache 2.0).

Each prompt fixes one intended tone (positive / negative / neutral), one writing style, a subject, a learner
level and a length band, and asks for ten comments as a JSON array. A second pass asks Gemma to classify every
comment (softmax over the first-token logits of the three label words); a comment is kept for training only
when that classification agrees with the intended tone, so mislabelled generations are dropped.
No lesson data or real student comments enter this kernel. The test and validation comments are not here;
the overlap check against them runs locally and again in the training kernel.
Outputs in /kaggle/working/tone/: comments.json (all, with the judge's probabilities), report.json.
"""

import json
import os
import random
import re
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
START = time.time()
SMOKE = False
PER_LABEL = 6 if SMOKE else 330
BATCH = 16
GEN_LIMIT_S = 7 * 3600

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "bitsandbytes", "accelerate"], check=True)

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma4UnifiedForConditionalGeneration

print("torch", torch.__version__, "transformers", transformers.__version__, torch.cuda.get_device_name(0), flush=True)
random.seed(23)
OUT = "/kaggle/working/tone/"
os.makedirs(OUT, exist_ok=True)
GEMMA = "google/gemma-4-12B-it"
ORDER = ["negative", "positive", "neutral"]

SUBJECTS = [
    "algebra", "geometry", "calculus", "statistics", "physics", "chemistry", "biology", "earth science",
    "astronomy", "computer science", "Python programming", "web development", "economics", "accounting",
    "business studies", "marketing", "geography", "world history", "civics", "psychology", "sociology",
    "philosophy", "English grammar", "creative writing", "literature", "Spanish", "French", "music theory",
    "guitar", "art and drawing", "photography", "nutrition", "anatomy", "nursing", "ecology", "genetics",
    "electronics", "mechanical engineering", "law", "political science", "machine learning", "data analysis",
    "public speaking", "yoga", "cooking", "first aid", "Excel spreadsheets", "IELTS preparation",
    "SAT maths preparation", "driving theory",
]
LEVELS = [
    "a primary school pupil (age 9 to 11)", "a lower secondary student (age 12 to 14)",
    "an upper secondary student (age 15 to 18)", "a first-year university student",
    "a postgraduate student", "an adult evening-class learner", "a working professional on an online course",
    "a student learning in English as a second language",
]
LENGTHS = [
    "very short: two to five words each",
    "short: six to twelve words each",
    "medium: one or two sentences, thirteen to thirty words each",
    "a mix of lengths, from three words up to about thirty-five words",
]
STYLES = {
    "positive": [
        "plain and direct praise or thanks",
        "about the student's own progress or finally understanding something",
        "enthusiastic, maybe with an exclamation mark",
        "understated and calm, but clearly pleased",
        "casual, lowercase, texting style abbreviations such as 'thx', 'gr8', 'rly'",
        "written by a non-native English speaker, with small grammar mistakes",
        "with one or two spelling mistakes",
        "mostly positive but with one small reservation; the overall tone must stay clearly positive",
        "praising one specific thing: an example, a demo, the pace, the slides, the teacher's patience",
        "phrased as a question or a request that still shows clear appreciation, e.g. asking for more of the same",
    ],
    "negative": [
        "plain and direct complaint or criticism",
        "about the student's own confusion or feeling lost in this lesson",
        "frustrated or annoyed",
        "polite and mild, but clearly unhappy",
        "casual, lowercase, texting style abbreviations",
        "written by a non-native English speaker, with small grammar mistakes",
        "with one or two spelling mistakes",
        "sarcastic: sounds like praise on the surface but the real meaning is critical",
        "mostly negative but with one small positive; the overall tone must stay clearly negative",
        "a polite request for change that shows something went wrong (too fast, too quiet, unclear slides)",
        "bored or disengaged",
        "phrased as a rhetorical or exasperated question",
    ],
    "neutral": [
        "a factual remark about what was covered, with no opinion",
        "a logistics question about homework, deadlines, slides, recordings or the room",
        "a question about the subject content itself, with no opinion about the lesson",
        "a neutral request, such as asking for the slides or a reading list, with no complaint",
        "balanced: one good point and one bad point weighted equally, so no side dominates",
        "noting attendance or something off-topic, like 'I will be late next week'",
        "casual, lowercase, texting style, with no opinion",
        "written by a non-native English speaker, with small grammar mistakes, with no opinion",
        "a short acknowledgement with no evaluation, like 'ok noted' or 'seen'",
    ],
}
DEFINITION = {
    "positive": "the writer is, overall, pleased with the lesson, the teacher, the material or their own learning in it",
    "negative": "the writer is, overall, unhappy: a complaint, criticism, boredom, frustration, or confusion they feel in this lesson",
    "neutral": "the comment carries no clear evaluation of the lesson: facts, questions, logistics, neutral requests, "
               "or praise and criticism weighted about equally",
}
GEN_PROMPT = (
    "You are helping build training data for a tool that estimates the tone of short comments students "
    "leave after a lesson. Write 10 different comments that {who} might type after a {subject} lesson.\n"
    "Tone of every comment: {label} ({definition}).\n"
    "Style: {style}.\n"
    "Length: {length}.\n"
    "Make each comment sound like a different real person; vary the wording, openings and the detail "
    "mentioned. Do not number them and do not mention the word '{label}'.\n"
    "Return only a JSON array of 10 strings."
)
JUDGE_PROMPT = (
    "A student left this comment after a lesson:\n\"{text}\"\n\n"
    "What is the overall tone of the comment about the lesson? Answer 'positive' if the student is pleased, "
    "'negative' if the student is unhappy, confused or critical (including sarcasm), and 'neutral' if there is "
    "no clear evaluation or praise and criticism are balanced. Reply with one lowercase word: "
    "positive, negative or neutral."
)

jobs = []
for label in ORDER:
    for _ in range(PER_LABEL):
        jobs.append({"label": label, "style": random.choice(STYLES[label]), "subject": random.choice(SUBJECTS),
                     "who": random.choice(LEVELS), "length": random.choice(LENGTHS)})
random.shuffle(jobs)

tok = AutoTokenizer.from_pretrained(GEMMA)
tok.padding_side = "left"
model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
    GEMMA,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True),
    dtype=torch.float16,
    device_map={"": 0},
).eval()
print("loaded", round(time.time() - START), "s; gpu GB", round(torch.cuda.memory_allocated() / 2**30, 2), flush=True)


def render(prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def parse(reply):
    m = re.search(r"\[.*\]", reply, re.DOTALL)
    try:
        items = json.loads(m.group()) if m else []
    except json.JSONDecodeError:
        items = re.findall(r'"((?:[^"\\]|\\.)+)"', m.group()) if m else []
    return [" ".join(x.split()) for x in items if isinstance(x, str) and 1 <= len(x.split()) <= 60]


comments, failed, seen = [], 0, set()
report = {"model": GEMMA, "smoke": SMOKE, "prompts": len(jobs)}
torch.cuda.reset_peak_memory_stats()
for i in range(0, len(jobs), BATCH):
    if time.time() - START > GEN_LIMIT_S:
        report["stopped_early_at_prompt"] = i
        break
    group = jobs[i : i + BATCH]
    enc = tok([render(GEN_PROMPT.format(definition=DEFINITION[j["label"]], **j)) for j in group],
              add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=900, do_sample=True, temperature=1.0, top_p=0.95,
                             pad_token_id=tok.pad_token_id)
    for j, o in zip(group, out):
        reply = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)
        items = parse(reply)
        failed += not items
        for text in items:
            key = text.lower()
            if key not in seen:
                seen.add(key)
                comments.append({"text": text, "intended": j["label"], "style": j["style"], "subject": j["subject"],
                                 "who": j["who"], "length": j["length"]})
    if i % (BATCH * 10) == 0:
        print("prompt", i, "of", len(jobs), "comments", len(comments), "failed", failed,
              "elapsed", round(time.time() - START), "peak GB", round(torch.cuda.max_memory_allocated() / 2**30, 2),
              flush=True)
        if i == 0:
            print("sample reply", repr(reply[:600]), flush=True)
report["generated"] = len(comments)
report["unparsed_replies"] = failed
report["gen_seconds"] = round(time.time() - START)

LABEL_IDS = [tok(w, add_special_tokens=False)["input_ids"][0] for w in ORDER]
assert len(set(LABEL_IDS)) == 3, LABEL_IDS
order = sorted(range(len(comments)), key=lambda k: len(comments[k]["text"]))
for s in range(0, len(order), 32):
    idx = order[s : s + 32]
    enc = tok([render(JUDGE_PROMPT.format(text=comments[k]["text"])) for k in idx], add_special_tokens=False,
              return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, LABEL_IDS].float()
    for k, p in zip(idx, logits.softmax(-1).cpu().numpy()):
        comments[k]["judge"] = dict(zip(ORDER, np.round(p, 4).tolist()))
        comments[k]["keep"] = ORDER[int(p.argmax())] == comments[k]["intended"]
report["kept"] = {label: sum(c["keep"] for c in comments if c["intended"] == label) for label in ORDER}
report["generated_per_label"] = {label: sum(c["intended"] == label for c in comments) for label in ORDER}
report["total_seconds"] = round(time.time() - START)
with open(OUT + "comments.json", "w") as f:
    json.dump(comments, f, indent=0)
with open(OUT + "report.json", "w") as f:
    json.dump(report, f, indent=1)
print("done", json.dumps(report), flush=True)
