# Runs one model over the prepared manifest in its own process, so GPU memory and library versions
# stay isolated. bakeoff.py embeds this file and writes it to disk; keep it free of triple quotes.
# Usage: python worker.py <whisper|cohere-2b|cohere-nano|parakeet> <manifest.json> <out dir>
import json
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

MODEL, MANIFEST, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
ORDER = ["ami", "earnings22", "tedlium"]
SHORT_BATCH = 16
LONG_ROWS = 16
LONG_S = 30.0
BOOST_ALPHAS = [0.5, 1.0, 2.0]
SAMPLE_RATE = 16000


class GpuPeak:
    # Peak device memory used (MiB) while the block runs, polled from NVML. The context and weights count.
    def __enter__(self):
        self.peak_mib = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._nvml = None
            return self
        self._stop = threading.Event()
        self.peak_mib = 0.0

        def poll():
            while not self._stop.is_set():
                used = self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / 2**20
                self.peak_mib = max(self.peak_mib, used)
                time.sleep(0.05)

        self._thread = threading.Thread(target=poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._nvml is not None:
            self._stop.set()
            self._thread.join()


def load_audio(items):
    for it in items:
        it["audio"] = sf.read(it["wav"], dtype="float32")[0]


def whisper_factory():
    from faster_whisper import WhisperModel

    model = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    def transcribe(items, ts, opts):
        out = []
        for it in items:
            segments, _ = model.transcribe(
                it["audio"], language="en", beam_size=5, vad_filter=True, word_timestamps=ts
            )
            segments = list(segments)
            words = [[w.word.strip(), w.start, w.end] for s in segments for w in (s.words or [])] if ts else None
            out.append({"id": it["id"], "text": " ".join(s.text.strip() for s in segments), "words": words})
        return out

    return transcribe, None


def cohere_factory(repo):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    proc = AutoProcessor.from_pretrained(repo)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(repo, dtype=torch.float16, device_map="cuda")
    model.eval()
    hop = proc.feature_extractor.hop_length / proc.feature_extractor.sampling_rate

    def run_rows(inputs, ts):
        with torch.inference_mode():
            out = model.generate(**inputs, return_alignment_logits=True) if ts else model.generate(**inputs)
        sequences = out.sequences if ts else out
        texts = proc.decode(sequences, skip_special_tokens=True)
        timed = None
        if ts:
            timed = proc.align_word_timestamps(
                texts,
                out.alignment_logits,
                inputs["attention_mask"],
                language="en",
                audio_chunk_index=inputs["audio_chunk_index"],
            )
        return texts, timed

    def encode(arrays, mode):
        return proc.apply_transcription_request(arrays, language="en", transcript_mode=mode).to(
            model.device, dtype=model.dtype
        )

    def transcribe_long(it, ts, mode):
        inputs = encode([it["audio"]], mode)
        rows = len(inputs["input_features"])
        texts, words, offset = [], ([] if ts else None), 0.0
        for a in range(0, rows, LONG_ROWS):
            part = {k: v[a : a + LONG_ROWS] for k, v in inputs.items()}
            row_texts, timed = run_rows(part, ts)
            texts += [t for t in row_texts if t.strip()]
            if ts:
                words += [[c["text"], c["timestamp"][0] + offset, c["timestamp"][1] + offset] for c in timed[0]["chunks"]]
            offset += float((part["attention_mask"].sum(-1) * hop).sum())
        return {"id": it["id"], "text": " ".join(texts), "words": words}

    def transcribe(items, ts, opts):
        mode = opts["mode"]
        out = {}
        short = [it for it in items if len(it["audio"]) / SAMPLE_RATE <= LONG_S]
        for it in items:
            if len(it["audio"]) / SAMPLE_RATE > LONG_S:
                out[it["id"]] = transcribe_long(it, ts, mode)
        short.sort(key=lambda it: -len(it["audio"]))
        for a in range(0, len(short), SHORT_BATCH):
            batch = short[a : a + SHORT_BATCH]
            texts, timed = run_rows(encode([it["audio"] for it in batch], mode), ts)
            for i, it in enumerate(batch):
                words = [[c["text"], c["timestamp"][0], c["timestamp"][1]] for c in timed[i]["chunks"]] if ts else None
                out[it["id"]] = {"id": it["id"], "text": texts[i], "words": words}
        return [out[it["id"]] for it in items]

    return transcribe, None


def parakeet_factory():
    import nemo.collections.asr as nemo_asr
    import torch
    from omegaconf import open_dict

    model = nemo_asr.models.ASRModel.from_pretrained(model_name="nvidia/parakeet-tdt-0.6b-v3").to("cuda").eval()

    def set_decoding(ts, phrases=None, alpha=0.0):
        cfg = model.cfg.decoding
        with open_dict(cfg):
            cfg.strategy = "greedy_batch"
            cfg.compute_timestamps = ts
            cfg.greedy.boosting_tree = {
                "key_phrases_list": phrases,
                "context_score": 1.0,
                "depth_scaling": 2.0,
            }
            cfg.greedy.boosting_tree_alpha = alpha
        model.change_decoding_strategy(cfg, verbose=False)

    def use_local_attention():
        model.change_attention_model(self_attention_model="rel_pos_local_attn", att_context_size=[256, 256])

    def transcribe_files(wavs, ts, batch_size):
        with torch.autocast("cuda", dtype=torch.float16):
            result = model.transcribe(wavs, batch_size=batch_size, timestamps=ts, verbose=False)
        if isinstance(result, tuple):
            result = result[0]
        if len(result) != len(wavs):
            raise RuntimeError(f"expected {len(wavs)} transcripts, got {len(result)}")
        return result

    def transcribe(items, ts, opts):
        batch_size = 1 if opts["long"] else SHORT_BATCH
        if "alpha" in opts:
            # The boost list is per recording, so the tree is rebuilt for each one and that cost is timed.
            hyps = []
            for it in items:
                set_decoding(ts, boost_phrases(it), opts["alpha"])
                hyps += transcribe_files([it["wav"]], ts, 1)
        else:
            set_decoding(ts)
            hyps = transcribe_files([it["wav"] for it in items], ts, batch_size)
        out = []
        for it, hyp in zip(items, hyps):
            words = [[w["word"], w["start"], w["end"]] for w in hyp.timestamp["word"]] if ts else None
            out.append({"id": it["id"], "text": hyp.text, "words": words})
        return out

    return transcribe, use_local_attention


def boost_phrases(item):
    return item["terms"] + [t.capitalize() for t in item["terms"]]


def plan(model):
    if model == "whisper":
        return [{"name": "whisper-large-v3-turbo", "opts": {}, "nots": True, "datasets": ORDER}]
    if model in ("cohere-2b", "cohere-nano"):
        base = "cohere-transcribe-2.0" + ("-nano" if model == "cohere-nano" else "")
        return [
            {"name": base, "opts": {"mode": "clean"}, "nots": True, "datasets": ORDER},
            {"name": base + "-verbatim", "opts": {"mode": "verbatim"}, "nots": False, "datasets": ORDER},
        ]
    plain = {"name": "parakeet-tdt-0.6b-v3", "opts": {}, "nots": True, "datasets": ORDER}
    boosted = [
        {
            "name": f"parakeet-tdt-0.6b-v3+boost{a}",
            "opts": {"alpha": a},
            "nots": False,
            "datasets": ["tedlium"],
        }
        for a in BOOST_ALPHAS
    ]
    return [plain] + boosted


def timed_pass(transcribe, items, ts, opts):
    start = time.perf_counter()
    with GpuPeak() as gpu:
        results = transcribe(items, ts, opts)
    return results, time.perf_counter() - start, gpu.peak_mib


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if MODEL == "whisper":
        factory = whisper_factory
    elif MODEL == "parakeet":
        factory = parakeet_factory
    else:
        repo = "CohereLabs/cohere-transcribe-2.0" + ("-nano" if MODEL == "cohere-nano" else "")
        factory = lambda: cohere_factory(repo)
    transcribe, long_form_setup = factory()
    load_s = time.perf_counter() - started
    print(f"[{MODEL}] loaded in {load_s:.1f}s", flush=True)
    variants = plan(MODEL)
    for dataset in ORDER:
        items = manifest[dataset]
        load_audio(items)
        audio_s = sum(len(it["audio"]) for it in items) / SAMPLE_RATE
        long_form = dataset == "tedlium"
        if long_form and long_form_setup:
            long_form_setup()
        for variant in [v for v in variants if dataset in v["datasets"]]:
            name = variant["name"]
            opts = dict(variant["opts"], long=long_form)
            payload = {"variant": name, "dataset": dataset, "load_s": load_s, "audio_s": audio_s, "error": None}
            try:
                transcribe(items[:2], True, opts)
                results, wall_s, peak_mib = timed_pass(transcribe, items, True, opts)
                payload.update(wall_s=wall_s, peak_mib=peak_mib, items=results, nots=None)
                if variant["nots"]:
                    _, nots_wall_s, nots_peak = timed_pass(transcribe, items, False, opts)
                    payload["nots"] = {"wall_s": nots_wall_s, "peak_mib": nots_peak}
                print(
                    f"[{MODEL}] {name} {dataset}: {len(items)} units, {audio_s:.0f}s audio, "
                    f"{wall_s:.1f}s wall, RTFx {audio_s / wall_s:.1f}, peak {peak_mib} MiB",
                    flush=True,
                )
            except Exception:
                payload["error"] = traceback.format_exc()
                print(f"[{MODEL}] {name} {dataset} FAILED\n{payload['error']}", flush=True)
            (OUT / f"{name}__{dataset}.json").write_text(json.dumps(payload), encoding="utf8")
        for it in items:
            del it["audio"]


main()
