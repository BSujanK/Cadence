"""Turn the cadence-asr-bakeoff output into ml/results/asr_gpu.jsonl and ml/results/asr_gpu.md.

Run from the repo root: python -m ml.asr_report <rows.jsonl from the fetched kernel output>
Rows are one per model variant and dataset; failed variants keep their traceback in the jsonl and show as FAILED.
"""

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
DATASETS = [("tedlium", "TED-LIUM 3 test"), ("ami", "AMI IHM test"), ("earnings22", "Earnings-22 test")]


def pct(row, key="wer"):
    return f"{100 * row[key]:.2f}% [{100 * row[key + '_lo']:.2f}, {100 * row[key + '_hi']:.2f}]"


def table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def cell(rows, variant, dataset, fmt):
    row = rows.get((variant, dataset))
    if row is None:
        return "-"
    return "FAILED" if row["error"] else fmt(row)


def render(rows):
    by_key = {(r["variant"], r["dataset"]): r for r in rows}
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    names = dict(DATASETS)
    sections = [
        "WER, Whisper English normalizer, 95% bootstrap interval (1,000 resamples over recordings for TED-LIUM, utterances for AMI and Earnings-22):",
        table(
            ["Model"] + [names[d] for d, _ in DATASETS],
            [[v] + [cell(by_key, v, d, pct) for d, _ in DATASETS] for v in variants],
        ),
        "RTFx with word timestamps (audio seconds per wall second; higher is faster), and peak GPU memory in MiB (device total, CUDA context included):",
        table(
            ["Model"] + [names[d] + " RTFx / MiB" for d, _ in DATASETS] + ["TED RTFx without timestamps"],
            [
                [v]
                + [cell(by_key, v, d, lambda r: f"{r['rtfx']:.1f} / {r['peak_gpu_mib']:.0f}") for d, _ in DATASETS]
                + [cell(by_key, v, "tedlium", lambda r: "-" if r["nots_rtfx"] is None else f"{r['nots_rtfx']:.1f}")]
                for v in variants
            ],
        ),
        "TED-LIUM 3 test: word timestamps, start-time difference from Whisper-turbo on aligned matching words (a consistency check, not ground truth), and glossary-term recall (terms: reference words of 7+ letters outside the 20k most common, at most 3 occurrences in the talk; boost lists come from the reference, so boosted recall is optimistic):",
        table(
            ["Model", "Word timestamps", "Mean / median abs start diff (s)", "Term recall [95% CI]"],
            [
                [
                    v,
                    cell(by_key, v, "tedlium", lambda r: "yes" if r["word_timestamps"] else "no"),
                    cell(
                        by_key,
                        v,
                        "tedlium",
                        lambda r: f"{r['ts_mean_abs_diff_s']:.3f} / {r['ts_median_abs_diff_s']:.3f}"
                        if "ts_mean_abs_diff_s" in r
                        else "-",
                    ),
                    cell(
                        by_key,
                        v,
                        "tedlium",
                        lambda r: f"{100 * r['term_recall']:.1f}% [{100 * r['term_recall_lo']:.1f}, {100 * r['term_recall_hi']:.1f}]"
                        if r.get("term_recall") is not None
                        else "-",
                    ),
                ]
                for v in variants
            ],
        ),
    ]
    sizes = ", ".join(
        f"{names[d]}: {r['n_units']} units, {r['audio_s'] / 3600:.2f} h, {r['n_ref_words']} reference words"
        for d, _ in DATASETS
        for r in [next((x for x in rows if x["dataset"] == d and not x["error"]), None)]
        if r
    )
    return "\n\n".join(sections) + f"\n\nSample sizes: {sizes}.\n"


def main():
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf8").splitlines() if line.strip()]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "asr_gpu.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    text = render(rows)
    (RESULTS / "asr_gpu.md").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
