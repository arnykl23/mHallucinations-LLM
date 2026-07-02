# mHallucinations-LLM (pipeline & analysis fork)

This is a fork of [WorldHellow/mHallucinations-LLM](https://github.com/WorldHellow/mHallucinations-LLM),
the code and data release for the paper
[How Much Do LLMs Hallucinate across Languages?](https://arxiv.org/abs/2502.12769)
(Islam, Lauscher, and Glavaš, 2025).

The research, the datasets, and the original method are all theirs. The full
paper description, the pipeline figure, and the citation are kept in
[README.upstream.md](README.upstream.md); if you use the data or the method,
cite the original authors.

## What this fork adds

- **One place for data paths ([paths.py](paths.py)).** Committed source data
  is under `datasets/`; anything generated (translations, checkpoints, eval
  results, the analytics db) is saved to `artifacts/` and is gitignored. Both
  roots can be moved with the `MFAVA_DATA_ROOT` and `MFAVA_ARTIFACTS` env vars so
  the scripts run the same on a laptop or a cluster.

- **A SQLite analytics module ([scripts/analysis/](scripts/analysis/)).** Loads
  the detection and evaluation corpora into a normalized SQLite database, then
  runs a set of SQL queries (FAVA tag distribution, span lengths, response length
  vs. hallucination density, per-language reference coverage) into a Markdown
  report. See [scripts/analysis/README.md](scripts/analysis/README.md).

- **Translation fixes ([scripts/translation/](scripts/translation/)).** The
  translation step keeps the FAVA hallucination-span tags out of the NMT model so
  none get dropped, and writes append-only JSONL checkpoints instead of
  rewriting the whole growing file on every save. See
  [scripts/translation/README.md](scripts/translation/README.md).

- **A README per script stage** so each one says how to run it.

## Layout

```
datasets/       committed source data (matches the HuggingFace release)
scripts/
  translation/  translate the English detection data into other languages
  analysis/     load the corpora into SQLite and report on them
  preprocessing/ training/ inference/ LLM-Response/   (from upstream)
artifacts/      generated outputs, gitignored (see artifacts/README.md)
paths.py        shared data locations
```

## Original project

For the paper, the method, the pipeline figure, and the citation, see
[README.upstream.md](README.upstream.md).
