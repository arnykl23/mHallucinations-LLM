# artifacts/

Generated pipeline outputs. Everything here is gitignored and rebuilds from the
committed `datasets/` source plus the scripts. Locations are defined in
[`../paths.py`](../paths.py) and can be moved with `MFAVA_ARTIFACTS`.

| Subdir           | Produced by                        | Contents                                   |
|------------------|------------------------------------|--------------------------------------------|
| `translation/`   | `scripts/translation/translate.py` | `translated_*`, `temp_*` checkpoints       |
| `detection/`     | `scripts/preprocessing/`, training | tokenized/binary train/test + intermediates|
| `llm_responses/` | `scripts/LLM-Response/inference.py`| collected model responses                  |
| `results/`       | `scripts/inference/evaluation_script.py` | evaluation metrics/reports           |
| `models/`        | `scripts/training/training.py`     | trained checkpoints                        |
| `analysis/`      | `scripts/analysis/build_db.py`     | `mfava.db` SQLite analytics database       |
