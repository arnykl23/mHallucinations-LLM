# Analysis

Loads the two corpora (the chat-format detection JSON and the 31 per-language
evaluation CSVs) into one SQLite database so they can be queried with SQL instead
of one-off pandas scripts.

## Files

- `build_db.py` builds the database from the source files.
- `queries.sql` holds the analysis queries.
- `analyze.py` runs those queries and writes a Markdown report.

## Running it

```bash
python scripts/analysis/build_db.py     # writes artifacts/analysis/mfava.db
python scripts/analysis/analyze.py      # writes artifacts/results/analysis_report.md
```

The db and the report both land under `artifacts/` and are gitignored; they
rebuild from `datasets/` plus the detection JSON. Paths come from `../../paths.py`
(set `MFAVA_ARTIFACTS` to move them). You can also run the queries by hand:

```bash
sqlite3 artifacts/analysis/mfava.db < scripts/analysis/queries.sql
```

## Tables

```
detection_example(id, split, ref_char_len, resp_char_len, n_spans)
hallucination_span(id, example_id, split, tag_type, ordinal, char_len, word_len)
eval_article(id, language, lang_code, category, title, url, n_references, n_queries)
eval_reference(id, article_id, language, ref_index, char_len, word_len)
```

`hallucination_span` rows come from the FAVA tags in the assistant turn
(`<entity>`, `<invented>`, `<relation>`, `<unverifiable>`, `<contradictory>`,
`<subjective>`, `<delete>`, `<mark>`). One thing to watch on the eval side: most
languages store references in `reference_1..5` columns, but Chinese packs them
into a single `references` column split by `###`. `extract_references` in
`build_db.py` handles both.

## Queries

`queries.sql` is split into blocks by `-- @query: <title>` lines so `analyze.py`
can run and table each one. There are seven: a detection-corpus overview, the
FAVA tag distribution across the train/test split, spans-per-example buckets,
span length (mean and median words) by tag, response length quartiles vs. span
count, the per-language eval corpus ranked by reference length, and reference
completeness per language.

## A few things the numbers show

Longer answers hallucinate more: mean spans per example go 2.24 / 3.09 / 3.71 /
4.65 across the four response-length quartiles. The train and test splits carry
almost the same tag mix (entity ~21%, relation ~19% in both), so the split didn't
skew the labels. Span length lines up with what each tag means: entity and
relation spans are about one word, while invented spans run ~19. Reference
coverage is all over the place by language, from Korean (88% of articles with all
5 references) down to Japanese and Cantonese (under 2%).

## Word counts and non-spaced scripts

`word_len` counts whitespace-separated tokens, which undercounts Chinese and
Japanese since they don't put spaces between words. Use `char_len` when comparing
lengths across languages; the word-based verbosity ranking only makes sense among
the space-separated ones.
