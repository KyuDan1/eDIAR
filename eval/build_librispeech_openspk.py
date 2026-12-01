#!/usr/bin/env python
"""Rebuild the 18 LibriSpeech-OpenSpk conversations from eval/manifests/librispeech_openspk/manifest.json.

The manifest lists the exact utterance of every turn and its placement, so the result does not depend on
the order in which the file system enumerates the corpus (the original generator used an unsorted glob()).
Each turn is the utterance truncated to its first 4.5 s, added at the given start time.

usage: python eval/build_librispeech_openspk.py --librispeech /path/to/LibriSpeech/test-clean --out OUT_DIR
writes OUT_DIR/<session_id>.wav (16 kHz mono float32); references are in manifests/librispeech_openspk/ref_rttm/.
"""
import argparse, json, os
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
SR, MAX_TURN = 16000, int(4.5 * 16000)


def build_session(sess: dict, root: str) -> np.ndarray:
    wav = np.zeros(sess["n_samples"] + SR, dtype=np.float32)
    for t in sess["turns"]:
        w, sr = sf.read(os.path.join(root, t["utt"] + ".flac"))
        assert sr == SR
        w = (w.mean(axis=1) if w.ndim > 1 else w)[:MAX_TURN].astype(np.float32)
        i = int(round(t["start"] * SR))
        wav[i:i + len(w)] += w
    return wav[: sess["n_samples"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--librispeech", required=True, help="LibriSpeech test-clean directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=os.path.join(HERE, "manifests", "librispeech_openspk", "manifest.json"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for s in json.load(open(a.manifest))["sessions"]:
        sf.write(os.path.join(a.out, s["id"] + ".wav"), build_session(s, a.librispeech), SR)
        print("wrote", s["id"], f"{s['n_samples'] / SR:.1f}s, {s['K']} speakers")


if __name__ == "__main__":
    main()
