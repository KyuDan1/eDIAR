#!/usr/bin/env python
"""Score predicted RTTMs against reference RTTMs with the scorer used in the paper.

Uses the *unmodified* `score_diarization()` from src/pipeline_eval.py: DER with a 0.25 s collar,
overlapped speech scored, no UEM; hypotheses are merged across gaps shorter than 0.16 s; the
reported number is the arithmetic mean of per-recording DER.

Overlap pitfall: pyannote's `Annotation[segment] = label` writes to a default track, so two
speakers with the same segment overwrite each other. RTTM entries are therefore loaded with one
track per entry (`ann[segment, track] = label`), and `frames_to_annotation()` does the same.

usage: python eval/score_rttm.py --ref-dir REF_RTTMS --hyp-dir HYP_RTTMS [--per-recording]
Reference and hypothesis files are matched by file stem (<session_id>.rttm).
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pyannote.core import Annotation, Segment
from pipeline_eval import score_diarization


def load_rttm(path: str) -> Annotation:
    ann = Annotation()
    for n, line in enumerate(open(path)):
        p = line.split()
        if len(p) < 8 or p[0] != "SPEAKER":
            continue
        start, dur, spk = float(p[3]), float(p[4]), p[7]
        if dur > 0:
            ann[Segment(start, start + dur), f"t{n}"] = spk  # separate track per entry: overlap is kept
    return ann


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", required=True); ap.add_argument("--hyp-dir", required=True)
    ap.add_argument("--collar", type=float, default=0.25); ap.add_argument("--gap", type=float, default=0.16)
    ap.add_argument("--per-recording", action="store_true")
    a = ap.parse_args()
    stems = sorted(f[:-5] for f in os.listdir(a.ref_dir) if f.endswith(".rttm"))
    rows = []
    for s in stems:
        hp = os.path.join(a.hyp_dir, s + ".rttm")
        if not os.path.exists(hp):
            sys.exit(f"missing hypothesis for {s}")
        hyp = load_rttm(hp)
        hyp = hyp.support(collar=a.gap) if a.gap > 0 else hyp
        r = score_diarization(load_rttm(os.path.join(a.ref_dir, s + ".rttm")), hyp, collar=a.collar)
        rows.append((s, r))
        if a.per_recording:
            print(f"{s:28s} DER {r['DER']:6.2f}  Conf {r['Conf']:5.2f}  Miss {r['Miss']:5.2f}  FA {r['FA']:5.2f}  k {r['pred_k']}/{r['gt_k']}")
    print(f"{len(rows)} recordings | mean DER {np.mean([r['DER'] for _, r in rows]):.4f} | SCA {np.mean([r['SCA'] for _, r in rows]):.1f} | MAE {np.mean([r['MAE'] for _, r in rows]):.3f}")


if __name__ == "__main__":
    main()
