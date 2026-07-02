import json
import re
from nltk.tokenize import sent_tokenize
import argparse
from tqdm import tqdm
import os
import sys
from pathlib import Path
import ctranslate2
import sentencepiece as spm
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import DATA, TRANSLATION

# FAVA hallucination-span tags. We split content on these and translate ONLY the
# text between them, keeping the tags verbatim -- the tags NEVER enter the NMT
# model. The previous approach swapped tags for ASCII placeholders and fed those
# through NLLB, which fragmented/dropped them; the exact-match revert then failed
# silently, losing ~73% of the Chinese labels. Keeping tags out of the model
# guarantees 100% tag survival and balanced open/close pairs.
_TAG_NAMES = ['subjective', 'invented', 'unverifiable', 'entity',
              'relation', 'contradictory', 'delete', 'mark']
TAG_RE = re.compile(r'(</?(?:' + '|'.join(_TAG_NAMES) + r')>)')

print(ctranslate2.__version__)

def tokenize_paragraphs(text):
    return sent_tokenize(text)

def run_inference_batch(translator, sp_processor, sentences, src_lang, tgt_lang, batch_size=128):
    translated_texts = []
    for batch_start in range(0, len(sentences), batch_size):
        batch = sentences[batch_start:batch_start+batch_size]
        source_sentences = [sent.strip() for sent in batch]
        source_sents_subworded = sp_processor.encode_as_pieces(source_sentences)
        source_sents_subworded = [[src_lang] + sent + ["</s>"] for sent in source_sents_subworded]
        target_prefix = [[tgt_lang]] * len(source_sents_subworded)
        
        translations_subworded = translator.translate_batch(
            source_sents_subworded, 
            batch_type="tokens", 
            max_batch_size=4096, 
            beam_size=4, 
            target_prefix=target_prefix
        )
        translations_subworded = [translation.hypotheses[0] for translation in translations_subworded]
        for translation in translations_subworded:
            if tgt_lang in translation:
                translation.remove(tgt_lang)
        translations = sp_processor.decode(translations_subworded)
        translated_texts.extend(translations)
    
    return ' '.join(translated_texts)

def translate_text_block(text, translator, sp_processor, src_lang, tgt_lang):
    """Translate a tag-free text block, preserving surrounding whitespace so tags
    stay correctly spaced against their neighbouring words after reassembly."""
    if not text.strip():
        return text  # whitespace-only / empty segment (e.g. between adjacent tags)
    lead = text[:len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    sentences = tokenize_paragraphs(text.strip())
    translated = run_inference_batch(translator, sp_processor, sentences, src_lang, tgt_lang)
    return lead + translated + trail

def translate_content(content, translator, sp_processor, src_lang, tgt_lang):
    # Split on hallucination tags, keeping them as verbatim separators. re.split with
    # a capturing group yields [text, tag, text, tag, ...] with tags at odd indices.
    # Only the text segments are translated; tags pass through untouched.
    parts = TAG_RE.split(content)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)  # a tag -> keep exactly
        else:
            out.append(translate_text_block(part, translator, sp_processor, src_lang, tgt_lang))
    return ''.join(out)

def translate_json_data(data, translator, sp_processor, src_lang, tgt_lang, temp_file_path):
    user_contents = []
    assistant_contents = []
    roles = []

    for item in tqdm(data, desc="Extracting messages"):
        if 'messages' in item:
            for message in item['messages']:
                role = message['role']
                content = message['content']
                roles.append(role)
                if role == 'user':
                    user_contents.append(content)
                elif role == 'assistant':
                    assistant_contents.append(content)

    translated_user_contents = []
    translated_assistant_contents = []

    init_checkpoints(temp_file_path)

    print("Translating user messages...")
    for content in tqdm(user_contents):
        translated = translate_content(content, translator, sp_processor, src_lang, tgt_lang)
        translated_user_contents.append(translated)
        append_checkpoint(temp_file_path, 'user', translated)

    print("Translating assistant messages...")
    for content in tqdm(assistant_contents):
        translated = translate_content(content, translator, sp_processor, src_lang, tgt_lang)
        translated_assistant_contents.append(translated)
        append_checkpoint(temp_file_path, 'assistant', translated)

    translated_data = []
    user_idx = 0
    assistant_idx = 0

    for item in tqdm(data, desc="Reconstructing translated messages"):
        if 'messages' in item:
            translated_item = {'messages': []}
            for message in item['messages']:
                role = message['role']
                if role == 'user':
                    translated_content = translated_user_contents[user_idx]
                    translated_item['messages'].append({'role': role, 'content': translated_content})
                    user_idx += 1
                elif role == 'assistant':
                    translated_content = translated_assistant_contents[assistant_idx]
                    translated_item['messages'].append({'role': role, 'content': translated_content})
                    assistant_idx += 1
            translated_data.append(translated_item)

    return translated_data

def init_checkpoints(temp_file_path):
    # Truncate the checkpoint logs so a fresh run doesn't append to old output.
    for role in ('user', 'assistant'):
        open(f"{temp_file_path}_{role}.jsonl", 'w', encoding='utf-8').close()

def append_checkpoint(temp_file_path, role, content):
    # One translated message per line. Appending keeps this O(1) per item instead
    # of rewriting the whole growing list on every checkpoint.
    with open(f"{temp_file_path}_{role}.jsonl", 'a', encoding='utf-8') as file:
        file.write(json.dumps(content, ensure_ascii=False) + '\n')

def process_files(file_list, src_lang, tgt_lang):
    # Load CTranslate2 model and SentencePiece processor
    print('Loading CTranslate2 model and SentencePiece processor.')
    ct_model_name = "arrayiterator/nllb-200-distilled-1.3B-ct2-int8"
    ct_model_path = snapshot_download(repo_id=ct_model_name)
    sp_model_name = "flores200_sacrebleu_tokenizer_spm.model"

    translator = ctranslate2.Translator(ct_model_path, device="cuda", compute_type="float32")
    sp_processor = spm.SentencePieceProcessor()
    sp_processor.load(sp_model_name)

    # Translate each file
    for file_path in file_list:
        print(f"\nTranslating file: {file_path}")
        base_name = os.path.basename(file_path)
        temp_file_path = str(TRANSLATION / f'temp_{tgt_lang}_{base_name}')
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        if 'test' in file_path:
            data = data[:300]
        elif 'train' in file_path:
            data = data[:10000]

        translated_data = translate_json_data(data, translator, sp_processor, src_lang, tgt_lang, temp_file_path)

        output_file_path = str(TRANSLATION / f'translated_{tgt_lang}_{base_name}')
        with open(output_file_path, 'w', encoding='utf-8') as file:
            json.dump(translated_data, file, ensure_ascii=False, indent=4)

        print(f"Translation completed and saved to {output_file_path}.")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target_lang",
        type=str,
        default=None,
        help="Choose language tag from German, Chinese, Turkish, Arabic, Russian.")
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()

    language_map = {
        'german': 'deu_Latn',
        'arabic': 'arb_Arab',
        'turkish': 'tur_Latn',
        'russian': 'rus_Cyrl',
        'chinese': 'zho_Hans'
    }

    if args.target_lang.lower() not in language_map:
        raise ValueError("Unsupported target language")

    language = language_map[args.target_lang.lower()]
    
    files_to_process = [
        str(DATA / 'hallucination_detection' / 'test_dataset_detection.json'),
        str(DATA / 'hallucination_detection' / 'train_dataset_detection.json'),
    ]
    process_files(files_to_process, 'eng_Latn', language)
