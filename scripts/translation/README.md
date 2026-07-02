# Translation

Machine-translates the English hallucination-detection datasets into other
languages so a detector can be trained and evaluated across languages. Each
example carries FAVA hallucination-span tags (`<entity>`, `<invented>`, and so
on); the tags are kept exactly and only the surrounding text is translated.

## What it does

`translate.py` reads the chat-format JSON datasets
(`{"messages": [{"role": ..., "content": ...}]}`), translates the `user` and
`assistant` content from English into the target language with Meta's
[NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-1.3B), and writes a
new JSON file with the same structure.

The content is split on the FAVA tags with a capturing regex, so the tags act as
separators and never get fed to the model. Only the text between them is
translated, then the pieces are joined back together with the original tags and
spacing. (An earlier version replaced the tags with ASCII placeholders and ran
those through NLLB, which mangled them and lost about 73% of the Chinese labels,
hence keeping them out of the model entirely.)

The tags it knows about: `subjective`, `invented`, `unverifiable`, `entity`,
`relation`, `contradictory`, `delete`, `mark`.

## Requirements

```bash
pip install ctranslate2 sentencepiece huggingface_hub nltk tqdm
python -c "import nltk; nltk.download('punkt')"
```

You need a CUDA GPU (the translator is built with `device="cuda"`) and the
SentencePiece model `flores200_sacrebleu_tokenizer_spm.model` in the working
directory. The CTranslate2 model (`arrayiterator/nllb-200-distilled-1.3B-ct2-int8`)
downloads from the Hugging Face Hub on the first run.

## Inputs

Run from this folder, which holds the two input files:

- `test_dataset_detection.json`
- `train_dataset_detection.json`

The script only takes the first 300 test examples and the first 10,000 train
examples to keep a run manageable.

## Usage

```bash
python translate.py --target_lang chinese
```

The source is always English. Supported targets:

| Value     | NLLB code   |
|-----------|-------------|
| `german`  | `deu_Latn`  |
| `arabic`  | `arb_Arab`  |
| `turkish` | `tur_Latn`  |
| `russian` | `rus_Cyrl`  |
| `chinese` | `zho_Hans`  |

## Outputs

For each input file:

- `translated_<lang>_<input>.json`, the finished translation.
- `temp_<lang>_<input>_{user,assistant,final}.json`, checkpoints written every 50
  messages so a long run can be recovered.
