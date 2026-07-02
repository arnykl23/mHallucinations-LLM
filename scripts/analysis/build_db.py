import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import ROOT, DATA, ARTIFACTS, ANALYSIS


_TAG_NAMES = ['subjective', 'invented', 'unverifiable', 'entity',
              'relation', 'contradictory', 'delete', 'mark']

SPAN_RE = re.compile(r'<(' + '|'.join(_TAG_NAMES) + r')>(.*?)</\1>', re.DOTALL)


_DET_CANDIDATES = {
    'train': [ARTIFACTS / 'detection' / 'train_dataset_detection.json',
              ROOT / 'scripts' / 'translation' / 'train_dataset_detection.json'],
    'test':  [ARTIFACTS / 'detection' / 'test_dataset_detection.json',
              ROOT / 'scripts' / 'translation' / 'test_dataset_detection.json'],
}

EVAL_ROOT = DATA / 'hallucination_evaluation'
CSV_RE = re.compile(r'wiki_references_and_queries_([\w-]+)\.csv$')

SCHEMA = """
DROP TABLE IF EXISTS hallucination_span;
DROP TABLE IF EXISTS detection_example;
DROP TABLE IF EXISTS eval_reference;
DROP TABLE IF EXISTS eval_article;

CREATE TABLE detection_example (
    id              INTEGER PRIMARY KEY,
    split           TEXT NOT NULL,          -- train | test
    ref_char_len    INTEGER NOT NULL,
    resp_char_len   INTEGER NOT NULL,
    n_spans         INTEGER NOT NULL
);

CREATE TABLE hallucination_span (
    id              INTEGER PRIMARY KEY,
    example_id      INTEGER NOT NULL REFERENCES detection_example(id),
    split           TEXT NOT NULL,
    tag_type        TEXT NOT NULL,
    ordinal         INTEGER NOT NULL,       -- position within the response
    char_len        INTEGER NOT NULL,
    word_len        INTEGER NOT NULL
);

CREATE TABLE eval_article (
    id              INTEGER PRIMARY KEY,
    language        TEXT NOT NULL,          -- folder name
    lang_code       TEXT NOT NULL,          -- filename suffix
    category        TEXT,
    title           TEXT,
    url             TEXT,
    n_references    INTEGER NOT NULL,
    n_queries       INTEGER NOT NULL
);

CREATE TABLE eval_reference (
    id              INTEGER PRIMARY KEY,
    article_id      INTEGER NOT NULL REFERENCES eval_article(id),
    language        TEXT NOT NULL,
    ref_index       INTEGER NOT NULL,
    char_len        INTEGER NOT NULL,
    word_len        INTEGER NOT NULL
);

CREATE INDEX ix_span_type  ON hallucination_span(tag_type);
CREATE INDEX ix_span_split ON hallucination_span(split);
CREATE INDEX ix_ref_lang   ON eval_reference(language);
CREATE INDEX ix_art_lang   ON eval_article(language);
"""


def load_detection(conn):
    ex_rows, span_rows = [], []
    ex_id, span_id = 0, 0
    for split, candidates in _DET_CANDIDATES.items():
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            print(f"  [skip] {split}: no detection JSON found")
            continue
        data = json.load(open(path, encoding='utf-8'))
        for item in data:
            user = assistant = ""
            for msg in item.get('messages', []):
                if msg['role'] == 'user':
                    user = msg['content']
                elif msg['role'] == 'assistant':
                    assistant = msg['content']
            ex_id += 1
            spans = list(SPAN_RE.finditer(assistant))
            ex_rows.append((ex_id, split, len(user), len(assistant), len(spans)))
            for ordinal, m in enumerate(spans):
                span_id += 1
                inner = m.group(2)
                span_rows.append((span_id, ex_id, split, m.group(1),
                                  ordinal, len(inner), len(inner.split())))
        print(f"  {split}: {len(data)} examples")
    conn.executemany(
        "INSERT INTO detection_example VALUES (?,?,?,?,?)", ex_rows)
    conn.executemany(
        "INSERT INTO hallucination_span VALUES (?,?,?,?,?,?,?)", span_rows)
    print(f"  -> {len(ex_rows)} examples, {len(span_rows)} spans")


def extract_references(row):
    # Most languages use reference_1...reference_5 columns? but Chinese dumps
    # everything into one 'references' column split by '###'.
    if any(f'reference_{i}' in row for i in range(1, 6)):
        refs = [(i, (row.get(f'reference_{i}') or '').strip()) for i in range(1, 6)]
    elif (row.get('references') or '').strip():
        chunks = [c.strip() for c in row['references'].split('###')]
        refs = [(i, c) for i, c in enumerate(chunks, start=1) if c]
    else:
        refs = []
    return [(i, t) for i, t in refs if t]


def load_evaluation(conn):
    art_rows, ref_rows = [], []
    art_id, ref_id = 0, 0
    csv.field_size_limit(1 << 24)
    for csv_path in sorted(EVAL_ROOT.glob('*/wiki_references_and_queries_*.csv')):
        language = csv_path.parent.name
        lang_code = CSV_RE.search(csv_path.name).group(1)
        with open(csv_path, encoding='utf-8') as fh:
            for row in csv.DictReader(fh):
                refs = extract_references(row)
                n_queries = sum(
                    1 for k in ('query_1', 'query_2') if (row.get(k) or '').strip())
                art_id += 1
                art_rows.append((art_id, language, lang_code,
                                 (row.get('Category') or '').strip() or None,
                                 (row.get('Article Title') or '').strip() or None,
                                 (row.get('URL') or '').strip() or None,
                                 len(refs), n_queries))
                for i, text in refs:
                    ref_id += 1
                    ref_rows.append((ref_id, art_id, language, i,
                                     len(text), len(text.split())))
    conn.executemany(
        "INSERT INTO eval_article VALUES (?,?,?,?,?,?,?,?)", art_rows)
    conn.executemany(
        "INSERT INTO eval_reference VALUES (?,?,?,?,?,?)", ref_rows)
    langs = len({r[1] for r in art_rows})
    print(f"  {langs} languages, {len(art_rows)} articles, {len(ref_rows)} references")


def main():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    db_path = ANALYSIS / 'mfava.db'
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA)
        print("Loading detection corpus...")
        load_detection(conn)
        print("Loading evaluation corpus...")
        load_evaluation(conn)
        conn.commit()
    finally:
        conn.close()
    print(f"\nBuilt {db_path}")


if __name__ == "__main__":
    main()
