# Evaluation

Everything here uses the scorer of the paper, `score_diarization()` in `src/pipeline_eval.py`, unchanged:
DER with a 0.25 s collar, overlapped speech scored, no UEM, hypotheses merged across gaps shorter than 0.16 s,
arithmetic mean of per-recording DER.

## Score RTTM files

```bash
python eval/score_rttm.py --ref-dir refs/ --hyp-dir hyps/ --per-recording
```

`hyps/<id>.rttm` come from `examples/diarize.py` (`--offline` for the non-streaming setting).

## Note on overlapped speech (fixed in `befc8f0`)

Before this fix, `frames_to_annotation()` assigned `hyp[Segment(t0, t1)] = label`, which writes to pyannote's default
track, so simultaneous speakers in the same frame overwrote each other and overlapped speech was dropped before scoring.
It now uses one track per speaker. This lowered the DER of every frame-level system. Thanks to Xiang for reporting it.
`eval/tests/test_overlap_tracks.py` is a regression test (it fails on the old code).

## Sessions

- `manifests/sessions.tsv`: the 93 sessions (44 VoxConverse, 16 AMI, 15 ICSI, 18 LibriSpeech-OpenSpk) with their number of
  reference speakers and the crop length in seconds (480 s VoxConverse, 420 s AMI/ICSI; none for LibriSpeech).
- `manifests/librispeech_openspk/`: the 18 LibriSpeech-OpenSpk conversations, with the exact utterance and position of every turn
  (`manifest.json`, including the word timestamps used for cpWER) and the reference RTTMs. The original generator listed the
  corpus with an unsorted `glob()`, so rebuilding it on another file system could pick other utterances; the manifest removes
  that dependence. Rebuild the audio (bit-identical to the original) with

```bash
python eval/build_librispeech_openspk.py --librispeech /path/to/LibriSpeech/test-clean --out libri_openspk_wavs/
```
