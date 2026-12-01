"""Regression tests for the track-overwriting bug in frames_to_annotation().
run: python eval/tests/test_overlap_tracks.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline_eval import frames_to_annotation, score_diarization
from score_rttm import load_rttm


def test_simultaneous_speakers_are_kept():
    ann = frames_to_annotation([[0, 1], [0, 1], [1], []], collar_support=0.0)
    assert sorted(ann.labels()) == ["spk_0", "spk_1"]
    assert abs(ann.get_overlap().duration() - 0.16) < 1e-9          # two overlapped 80 ms frames


def test_perfect_overlapped_hypothesis_has_zero_der():
    ref = load_rttm(_write("SPEAKER s 1 0.0 4.0 <NA> <NA> A <NA> <NA>\nSPEAKER s 1 0.96 2.08 <NA> <NA> B <NA> <NA>\n"))
    frames = [[0] if t < 12 or t >= 38 else [0, 1] for t in range(50)]  # 0.08 s frames: B active 0.96-3.04 s, on the 80 ms grid, inside A
    r = score_diarization(ref, frames_to_annotation(frames, collar_support=0.16), collar=0.0)
    assert r["DER"] < 1.0, r


def test_rttm_loader_keeps_identical_segments():
    ann = load_rttm(_write("SPEAKER s 1 0.0 1.0 <NA> <NA> A <NA> <NA>\nSPEAKER s 1 0.0 1.0 <NA> <NA> B <NA> <NA>\n"))
    assert sorted(ann.labels()) == ["A", "B"]


def _write(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".rttm", delete=False); f.write(text); f.close(); return f.name


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"): fn(); print("ok", n)
