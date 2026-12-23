#!/usr/bin/env python
"""Deterministic acoustic concept extraction (phase 2).

Runs inside the isolated Praat/parselmouth environment
(.venv-f0/bin/python) and therefore depends only on stdlib + numpy + soundfile +
parselmouth. Reads a work CSV (utterance_id,path,audio_sha256,dataset) and writes
one JSONL row per utterance with all 20 operational acoustic reference quantities,
each with value / valid / reason / valid_frame_count.

Measurement rules are fixed in configs/concepts.yaml; no speaker-adaptive and no
practice-dependent parameters are fitted here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import soundfile as sf
import parselmouth

SR = 16000
FRAME_LEN_S = 0.025
FRAME_HOP_S = 0.010
N_FFT = 1024
ACTIVE_FLOOR_DBFS = -60.0
ACTIVE_BELOW_P95_DB = 35.0
F0_FLOOR = 50.0
F0_CEIL = 600.0
F0_MIN_VALID = 5
HNR_MIN_VALID = 10
HNR_FLOOR_DB = -200.0
LOW_BAND = (0.0, 1000.0)
HIGH_BAND = (1000.0, 8000.0)
EPS = 1e-12

ITEM_GROUPS = {
    "G1": ["f0_semitone_median", "f0_semitone_iqr", "f0_semitone_p90_p10",
           "f0_semitone_absdiff_median"],
    "G2": ["rms_dbfs_mean", "rms_dbfs_std", "rms_dbfs_p90_p10", "rms_absdiff_median"],
    "G3": ["spec_centroid_mean", "spec_centroid_std", "spec_rolloff85_mean",
           "spec_low_high_logratio_mean"],
    "G4": ["hnr_median", "hnr_iqr", "spec_flatness_mean", "spec_flatness_std"],
    "G5": ["active_frame_ratio", "voiced_over_active_ratio", "voiced_segment_dur_median",
           "voiced_segments_per_sec"],
}
ITEMS = [it for g in ("G1", "G2", "G3", "G4", "G5") for it in ITEM_GROUPS[g]]


def _result(value, valid, reason, n):
    return {"value": None if value is None or (isinstance(value, float) and not math.isfinite(value))
            else float(value),
            "valid": bool(valid), "reason": reason, "valid_frame_count": int(n)}


def _frame_grid(duration):
    """Frame centres with the full 25 ms window inside the signal: 0.0125 + k*0.01."""
    if duration < FRAME_LEN_S:
        return np.array([duration / 2.0]), 0.0
    t0 = FRAME_LEN_S / 2.0
    k = int(math.floor((duration - FRAME_LEN_S) / FRAME_HOP_S + 1e-9)) + 1
    return t0 + FRAME_HOP_S * np.arange(k), t0


def _frames(x, times):
    n = len(times)
    L = int(round(FRAME_LEN_S * SR))
    hop_times = np.round(times * SR).astype(np.int64)
    win = np.hanning(L).astype(np.float64)
    out = np.zeros((n, L), dtype=np.float64)
    for i, c in enumerate(hop_times):
        a = c - L // 2
        b = a + L
        if a < 0:
            out[i, -a:] = x[:b]
        elif b > len(x):
            out[i, :len(x) - a] = x[a:]
        else:
            out[i] = x[a:b]
    return out


def extract_one(path: str) -> tuple[dict, dict]:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"expected {SR} Hz, got {sr}")
    x = x.mean(axis=1).astype(np.float64) if x.shape[1] > 1 else x[:, 0].astype(np.float64)
    duration = len(x) / SR
    concepts = {}

    # ---------------- frame-domain (RMS / spectral) -------------------------
    times, t0 = _frame_grid(duration)
    F = _frames(x, times)
    win = np.hanning(F.shape[1])
    wpow = float(np.mean(win ** 2))
    rms = np.sqrt(np.mean((F * win) ** 2, axis=1) / wpow)
    rms_dbfs = 20.0 * np.log10(np.maximum(rms, EPS))

    # per-recording activity threshold: fixed formula, no speaker adaptation
    thr = max(ACTIVE_FLOOR_DBFS, float(np.percentile(rms_dbfs, 95)) - ACTIVE_BELOW_P95_DB)
    active = rms_dbfs > thr
    n_active = int(active.sum())

    S = np.abs(np.fft.rfft(F * win, n=N_FFT, axis=1)) ** 2
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / SR)
    fsum = S.sum(axis=1) + EPS
    centroid = (S * freqs).sum(axis=1) / fsum
    csum = np.cumsum(S, axis=1)
    roll85 = np.array([freqs[np.searchsorted(csum[i], 0.85 * csum[i, -1])] for i in range(len(times))])
    gmean = np.exp(np.mean(np.log(S + EPS), axis=1))
    flatness = gmean / (S.mean(axis=1) + EPS)
    lo = (freqs >= LOW_BAND[0]) & (freqs <= LOW_BAND[1])
    hi = (freqs >= HIGH_BAND[0]) & (freqs <= HIGH_BAND[1])
    band_ratio = 10.0 * np.log10((S[:, lo].sum(axis=1) + EPS) / (S[:, hi].sum(axis=1) + EPS))

    # ---------------- Praat autocorrelation F0 + HNR ------------------------
    snd = parselmouth.Sound(x, sr)
    pitch = snd.to_pitch_ac(time_step=FRAME_HOP_S, pitch_floor=F0_FLOOR, pitch_ceiling=F0_CEIL,
                            max_number_of_candidates=15, very_accurate=False,
                            silence_threshold=0.03, voicing_threshold=0.45,
                            octave_cost=0.01, octave_jump_cost=0.35, voiced_unvoiced_cost=0.14)
    f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    tf = pitch.xmin + np.arange(len(f0)) * pitch.dx
    voiced = f0 > 0
    n_voiced = int(voiced.sum())

    hnr_arr = parselmouth.praat.call(snd, "To Harmonicity (ac)", FRAME_HOP_S, F0_FLOOR, 0.1, 4.5)
    h = np.asarray(hnr_arr.values[0], dtype=np.float64)
    th = hnr_arr.xmin + np.arange(len(h)) * hnr_arr.dx
    # Praat saturates harmonicity at its -200 dB floor when no periodicity is detectable
    # (r ~ 1e-20); such frames are clipping markers, not measurements -> not valid
    # periodic frames. They are excluded and counted for auditability.
    h_floor = np.isclose(h, HNR_FLOOR_DB, atol=1e-6) | (h < HNR_FLOOR_DB + 0.1)
    h_finite = np.isfinite(h) & (~h_floor)

    # nearest-timestamp alignment between the RMS grid and the Praat pitch grid
    def nearest_rms_index(t):
        return int(np.clip(np.round((t - t0) / FRAME_HOP_S), 0, len(times) - 1)) if len(times) else 0

    voiced_on_rms = np.zeros(len(times), dtype=bool)
    for i in np.flatnonzero(voiced):
        voiced_on_rms[nearest_rms_index(tf[i])] = True

    # ---------------- G1: F0 / contour -------------------------------------
    if n_voiced >= F0_MIN_VALID:
        st = 12.0 * np.log2(f0[voiced] / 1.0)          # semitones, ref 1 Hz (unit recorded)
        concepts["f0_semitone_median"] = _result(np.median(st), True, "ok", n_voiced)
        q1, q3 = np.percentile(st, [25, 75])
        concepts["f0_semitone_iqr"] = _result(q3 - q1, True, "ok", n_voiced)
        p10, p90 = np.percentile(st, [10, 90])
        concepts["f0_semitone_p90_p10"] = _result(p90 - p10, True, "ok", n_voiced)
        d = np.abs(np.diff(st))
        if d.size:
            concepts["f0_semitone_absdiff_median"] = _result(np.median(d), True, "ok", int(d.size))
        else:
            concepts["f0_semitone_absdiff_median"] = _result(None, False, "no_adjacent_voiced_pair", 0)
    else:
        for it in ITEM_GROUPS["G1"]:
            concepts[it] = _result(None, False, "insufficient_voiced_frames", n_voiced)

    # ---------------- G2: amplitude / dynamics -----------------------------
    if n_active >= 1:
        a_db = rms_dbfs[active]
        concepts["rms_dbfs_mean"] = _result(a_db.mean(), True, "ok", n_active)
        concepts["rms_dbfs_std"] = _result(a_db.std(ddof=0), True, "ok", n_active)
        p10, p90 = np.percentile(a_db, [10, 90])
        concepts["rms_dbfs_p90_p10"] = _result(p90 - p10, True, "ok", n_active)
        if n_active >= 2:
            chain = np.diff(rms_dbfs)[active[:-1] & active[1:]]
            if chain.size:
                concepts["rms_absdiff_median"] = _result(np.median(np.abs(chain)), True, "ok", int(chain.size))
            else:
                concepts["rms_absdiff_median"] = _result(None, False, "no_adjacent_active_pair", 0)
        else:
            concepts["rms_absdiff_median"] = _result(None, False, "single_active_frame", n_active)
    else:
        for it in ITEM_GROUPS["G2"]:
            concepts[it] = _result(None, False, "no_active_frames", 0)

    # ---------------- G3: spectral distribution ----------------------------
    if n_active >= 1:
        concepts["spec_centroid_mean"] = _result(centroid[active].mean(), True, "ok", n_active)
        concepts["spec_centroid_std"] = _result(centroid[active].std(ddof=0), True, "ok", n_active)
        concepts["spec_rolloff85_mean"] = _result(roll85[active].mean(), True, "ok", n_active)
        concepts["spec_low_high_logratio_mean"] = _result(band_ratio[active].mean(), True, "ok", n_active)
    else:
        for it in ITEM_GROUPS["G3"]:
            concepts[it] = _result(None, False, "no_active_frames", 0)

    # ---------------- G4: periodicity / voice-quality proxies --------------
    n_h = int(h_finite.sum())
    n_h_floor = int(h_floor.sum())
    if n_h >= HNR_MIN_VALID:
        hv = h[h_finite]
        concepts["hnr_median"] = _result(np.median(hv), True, "ok", n_h)
        q1, q3 = np.percentile(hv, [25, 75])
        concepts["hnr_iqr"] = _result(q3 - q1, True, "ok", n_h)
    else:
        concepts["hnr_median"] = _result(None, False, "insufficient_valid_periodic_frames", n_h)
        concepts["hnr_iqr"] = _result(None, False, "insufficient_valid_periodic_frames", n_h)
    if n_active >= 1:
        concepts["spec_flatness_mean"] = _result(flatness[active].mean(), True, "ok", n_active)
        concepts["spec_flatness_std"] = _result(flatness[active].std(ddof=0), True, "ok", n_active)
    else:
        concepts["spec_flatness_mean"] = _result(None, False, "no_active_frames", 0)
        concepts["spec_flatness_std"] = _result(None, False, "no_active_frames", 0)

    # ---------------- G5: rhythm / phonation -------------------------------
    n_frames = len(times)
    if n_frames >= 1:
        concepts["active_frame_ratio"] = _result(n_active / n_frames, True, "ok", n_frames)
    else:
        concepts["active_frame_ratio"] = _result(None, False, "no_frames", 0)
    if n_active >= 1:
        va = int((active & voiced_on_rms).sum())
        concepts["voiced_over_active_ratio"] = _result(va / n_active, True, "ok", n_active)
    else:
        concepts["voiced_over_active_ratio"] = _result(None, False, "no_active_frames", 0)
    segs = []
    if n_voiced >= 1:
        idx = np.flatnonzero(voiced)
        splits = np.flatnonzero(np.diff(idx) > 1)
        start = 0
        for s in list(splits) + [len(idx) - 1]:
            segs.append((idx[s] - idx[start] + 1) * FRAME_HOP_S)
            start = s + 1
    if segs:
        concepts["voiced_segment_dur_median"] = _result(float(np.median(segs)), True, "ok", len(segs))
        concepts["voiced_segments_per_sec"] = _result(len(segs) / duration, True, "ok", len(segs))
    else:
        concepts["voiced_segment_dur_median"] = _result(None, False, "no_voiced_segments", 0)
        concepts["voiced_segments_per_sec"] = _result(None, False, "no_voiced_segments", 0)

    meta = {
        "duration": duration, "sample_rate": sr, "n_samples": len(x),
        "n_rms_frames": n_frames, "n_active_frames": n_active, "n_pitch_frames": len(f0),
        "n_voiced_frames": n_voiced, "n_hnr_finite_frames": n_h,
        "n_hnr_floor_frames": n_h_floor, "n_hnr_defined_frames": n_h + n_h_floor,
        "active_threshold_dbfs": thr, "frame_t0_s": t0,
        "pitch_xmin_s": float(pitch.xmin), "pitch_dx_s": float(pitch.dx),
        "hnr_xmin_s": float(hnr_arr.xmin), "hnr_dx_s": float(hnr_arr.dx),
        "praat_version": str(parselmouth.VERSION),
    }
    return concepts, meta


def process(args):
    utt, path, audio_sha = args
    t0 = time.perf_counter()
    try:
        concepts, meta = extract_one(path)
        return {"utterance_id": utt, "path": path, "audio_sha256": audio_sha,
                "ok": True, "concepts": concepts, "meta": meta,
                "seconds": time.perf_counter() - t0}
    except Exception as exc:  # keep the failure, never silently drop
        return {"utterance_id": utt, "path": path, "audio_sha256": audio_sha, "ok": False,
                "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(),
                "seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="CSV with utterance_id,path,audio_sha256,dataset")
    ap.add_argument("--out", required=True, help="output JSONL")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rows = []
    with open(a.work) as fh:
        for r in csv.DictReader(fh):
            rows.append((r["utterance_id"], r["path"], r["audio_sha256"]))
    if a.limit:
        rows = rows[:a.limit]

    t0 = time.perf_counter()
    results = []
    if a.workers > 1:
        import multiprocessing as mp
        with mp.Pool(a.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(process, rows, chunksize=4)):
                results.append(res)
                if (i + 1) % 200 == 0:
                    print(f"  {i+1}/{len(rows)} in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        for r in rows:
            results.append(process(r))
    results.sort(key=lambda r: r["utterance_id"])
    with open(a.out + ".tmp", "w") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")
    os.replace(a.out + ".tmp", a.out)
    nfail = sum(1 for r in results if not r["ok"])
    dt = time.perf_counter() - t0
    print(f"done: {len(results)} files, {nfail} failed, {dt:.1f}s wall "
          f"({dt/max(1,len(results))*1000:.1f} ms/file), workers={a.workers}", flush=True)
    with open(a.out + ".timing.json", "w") as fh:
        json.dump({"n": len(results), "n_failed": nfail, "wall_s": dt,
                   "workers": a.workers, "ms_per_file": dt / max(1, len(results)) * 1000,
                   "praat_version": str(parselmouth.VERSION),
                   "numpy": np.__version__, "soundfile": sf.__version__}, fh, indent=2)


if __name__ == "__main__":
    main()
