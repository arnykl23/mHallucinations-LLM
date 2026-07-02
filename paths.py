import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MFAVA_DATA_ROOT", ROOT / "datasets"))
ARTIFACTS = Path(os.environ.get("MFAVA_ARTIFACTS", ROOT / "artifacts"))

TRANSLATION = ARTIFACTS / "translation"       # translated_*, temp_*
DETECTION = ARTIFACTS / "detection"           # train/test binary + preprocessing
LLM_RESPONSES = ARTIFACTS / "llm_responses"   # collected model responses
RESULTS = ARTIFACTS / "results"               # eval metrics/reports
MODELS = ARTIFACTS / "models"                 # training checkpoints
ANALYSIS = ARTIFACTS / "analysis"             # mfava.db

for _p in (TRANSLATION, DETECTION, LLM_RESPONSES, RESULTS, MODELS, ANALYSIS):
    _p.mkdir(parents=True, exist_ok=True)
