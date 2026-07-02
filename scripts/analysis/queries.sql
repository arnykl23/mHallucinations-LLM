-- Queries over mfava.db. analyze.py runs each block (split on the @query lines);
-- you can also just pipe this straight into sqlite3:
--     sqlite3 artifacts/analysis/mfava.db < scripts/analysis/queries.sql

-- @query: Detection corpus overview (per split)
SELECT
    split,
    COUNT(*)                                         AS examples,
    SUM(n_spans)                                     AS spans,
    ROUND(AVG(n_spans), 2)                           AS avg_spans_per_example,
    SUM(CASE WHEN n_spans = 0 THEN 1 ELSE 0 END)     AS clean_examples
FROM detection_example
GROUP BY split;

-- @query: FAVA tag-type distribution, train vs test
WITH counts AS (
    SELECT split, tag_type, COUNT(*) AS n
    FROM hallucination_span
    GROUP BY split, tag_type
)
SELECT
    tag_type,
    SUM(CASE WHEN split = 'train' THEN n END)                             AS train_n,
    ROUND(100.0 * SUM(CASE WHEN split = 'train' THEN n END)
                / SUM(SUM(CASE WHEN split = 'train' THEN n END)) OVER (), 1) AS train_pct,
    SUM(CASE WHEN split = 'test' THEN n END)                              AS test_n,
    ROUND(100.0 * SUM(CASE WHEN split = 'test' THEN n END)
                / SUM(SUM(CASE WHEN split = 'test' THEN n END)) OVER (), 1)  AS test_pct
FROM counts
GROUP BY tag_type
ORDER BY train_n DESC;

-- @query: Hallucination spans per example (train split)
WITH bucketed AS (
    SELECT
        CASE WHEN n_spans = 0 THEN '0'
             WHEN n_spans = 1 THEN '1'
             WHEN n_spans BETWEEN 2 AND 3 THEN '2-3'
             WHEN n_spans BETWEEN 4 AND 6 THEN '4-6'
             ELSE '7+' END AS bucket,
        CASE WHEN n_spans = 0 THEN 0
             WHEN n_spans = 1 THEN 1
             WHEN n_spans BETWEEN 2 AND 3 THEN 2
             WHEN n_spans BETWEEN 4 AND 6 THEN 3
             ELSE 4 END AS ord
    FROM detection_example
    WHERE split = 'train'
)
SELECT
    bucket,
    COUNT(*)                                            AS examples,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1)  AS pct
FROM bucketed
GROUP BY bucket, ord
ORDER BY ord;

-- @query: Span length by tag type (mean and median words)
-- No percentile() in sqlite, so pick the middle row(s) by row number.
WITH ranked AS (
    SELECT
        tag_type,
        word_len,
        ROW_NUMBER() OVER (PARTITION BY tag_type ORDER BY word_len) AS rn,
        COUNT(*)     OVER (PARTITION BY tag_type)                   AS cnt
    FROM hallucination_span
),
median AS (
    SELECT tag_type, AVG(word_len) AS median_words
    FROM ranked
    WHERE rn IN ((cnt + 1) / 2, (cnt + 2) / 2)
    GROUP BY tag_type
),
mean AS (
    SELECT tag_type, COUNT(*) AS spans, ROUND(AVG(word_len), 1) AS mean_words
    FROM hallucination_span
    GROUP BY tag_type
)
SELECT m.tag_type, m.spans, m.mean_words, md.median_words
FROM mean m
JOIN median md USING (tag_type)
ORDER BY m.spans DESC;

-- @query: Response length quartile vs hallucination density (test split)
WITH q AS (
    SELECT
        n_spans,
        resp_char_len,
        NTILE(4) OVER (ORDER BY resp_char_len) AS quartile
    FROM detection_example
    WHERE split = 'test'
)
SELECT
    quartile,
    COUNT(*)                        AS examples,
    ROUND(AVG(resp_char_len))       AS avg_response_chars,
    ROUND(AVG(n_spans), 2)          AS avg_spans
FROM q
GROUP BY quartile
ORDER BY quartile;

-- @query: Per-language evaluation corpus (verbosity ranked)
SELECT
    a.language,
    a.lang_code,
    COUNT(DISTINCT a.id)                                   AS articles,
    COUNT(r.id)                                            AS refs,
    ROUND(AVG(r.word_len), 1)                              AS avg_ref_words,
    RANK() OVER (ORDER BY AVG(r.word_len) DESC)            AS verbosity_rank
FROM eval_article a
LEFT JOIN eval_reference r ON r.article_id = a.id
GROUP BY a.language, a.lang_code
ORDER BY avg_ref_words DESC;

-- @query: Reference completeness by language
-- pct_full = articles with all 5 references, pct_sparse = 1 or fewer.
SELECT
    language,
    COUNT(*)                                                             AS articles,
    ROUND(AVG(n_references), 2)                                          AS avg_refs,
    ROUND(100.0 * SUM(CASE WHEN n_references = 5 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_full,
    ROUND(100.0 * SUM(CASE WHEN n_references <= 1 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_sparse
FROM eval_article
GROUP BY language
ORDER BY avg_refs;
