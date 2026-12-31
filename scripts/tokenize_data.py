#!/usr/bin/env python3
"""Convert prepared text into OLMo-style raw uint32 token shards."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
# Keep every downloaded asset/cache inside this learning project.
os.environ['HF_HOME'] = str(ROOT / '.cache/huggingface')

import numpy as np
from tokenizers import Tokenizer

TOKENIZER_ID = 'allenai/gpt-neox-olmo-dolma-v1_5'
TOKENIZER_DIR = ROOT / 'assets/tokenizer'
DTYPE = np.dtype('<u4')


def sha256(path):
    """Hash a file without loading it all into RAM."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_tokenizer():
    """Fetch only tokenizer.json at a resolved HF commit, or reuse it offline."""
    provenance_path = TOKENIZER_DIR / 'provenance.json'
    tokenizer_path = TOKENIZER_DIR / 'tokenizer.json'
    if not provenance_path.exists():
        from huggingface_hub import HfApi, hf_hub_download
        revision = HfApi().model_info(TOKENIZER_ID).sha
        cached = hf_hub_download(TOKENIZER_ID, 'tokenizer.json', revision=revision,
                                 cache_dir=ROOT / '.cache/huggingface/hub')
        TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, tokenizer_path)
        provenance = {'repository': TOKENIZER_ID, 'revision': revision,
                      'url': f'https://huggingface.co/{TOKENIZER_ID}/resolve/{revision}/tokenizer.json',
                      'sha256': sha256(tokenizer_path)}
        provenance_path.write_text(json.dumps(provenance, indent=2) + '\n')
    provenance = json.loads(provenance_path.read_text())
    if provenance['repository'] != TOKENIZER_ID or sha256(tokenizer_path) != provenance['sha256']:
        raise ValueError('Local tokenizer provenance/checksum mismatch')
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    # Match the explicit preset in OLMo-core/data/tokenizer.py, checking the asset.
    if tokenizer.token_to_id('<|endoftext|>') != 50279 or tokenizer.get_vocab_size() != 50280:
        raise ValueError('Downloaded tokenizer does not match the OLMo-core preset')
    return tokenizer, provenance


def write_split(input_path, destination, tokenizer, eos_id, shard_tokens):
    """Stream documents into bounded shards; retain offsets across shard boundaries."""
    if shard_tokens < 1:
        raise ValueError('shard_tokens must be positive')
    destination.mkdir(parents=True)
    shards, documents = [], []
    handle = None
    current_count = total = 0
    max_id = max(tokenizer.get_vocab().values())
    if not 0 <= eos_id <= max_id or max_id > np.iinfo(DTYPE).max:
        raise ValueError('Invalid vocabulary/EOS for uint32 storage')

    def finish_shard():
        nonlocal handle
        if handle is not None:
            handle.close()
            path = Path(handle.name)
            shards.append({'path': f'{destination.name}/{path.name}', 'tokens': current_count,
                           'bytes': path.stat().st_size, 'sha256': sha256(path)})
            handle = None

    try:
        with Path(input_path).open(encoding='utf-8') as source:
            for line_number, line in enumerate(source, 1):
                record = json.loads(line)
                text = record['text']
                if not isinstance(text, str) or not text:
                    raise ValueError(f'Empty/non-string text at line {line_number}')
                ids = tokenizer.encode(text, add_special_tokens=False).ids
                # Always append one boundary EOS, including when literal EOS occurs in text.
                ids.append(eos_id)
                if min(ids) < 0 or max(ids) > max_id:
                    raise ValueError('Token IDs outside vocabulary')
                documents.append({'id': record.get('id'), 'input_line': line_number,
                                  'start': total, 'end': total + len(ids),
                                  'text_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest()})
                offset = 0
                while offset < len(ids):
                    if handle is None:
                        handle = (destination / f'part-{len(shards):05d}.npy').open('wb')
                        current_count = 0
                    take = min(shard_tokens - current_count, len(ids) - offset)
                    handle.write(np.asarray(ids[offset:offset + take], dtype=DTYPE).tobytes())
                    offset += take
                    current_count += take
                    total += take
                    if current_count == shard_tokens:
                        finish_shard()
        finish_shard()
    finally:
        if handle is not None:
            handle.close()
    if not documents:
        raise ValueError(f'No documents in {input_path}')
    index = destination / 'documents.jsonl'
    index.write_text(''.join(json.dumps(doc) + '\n' for doc in documents), encoding='utf-8')
    return {'documents': len(documents), 'tokens': total,
            'input_sha256': sha256(input_path), 'shards': shards,
            'document_index': f'{destination.name}/{index.name}',
            'document_index_sha256': sha256(index)}


def verify_split(root, entry, input_path, tokenizer, eos_id):
    """Check every stored token against independent re-encoding of the source."""
    arrays = []
    for shard in entry['shards']:
        path = root / shard['path']
        if path.stat().st_size != shard['tokens'] * DTYPE.itemsize or sha256(path) != shard['sha256']:
            raise ValueError(f'Corrupt shard: {path}')
        arrays.append(np.memmap(path, dtype=DTYPE, mode='r'))
    # Deliberately tiny-corpus verification; the writer itself streams.
    actual = np.concatenate(arrays)
    docs = [json.loads(line) for line in (root / entry['document_index']).read_text().splitlines()]
    source = [json.loads(line) for line in Path(input_path).read_text().splitlines()]
    if len(docs) != len(source) or len(actual) != entry['tokens']:
        raise ValueError('Document/token count mismatch')
    for doc, record in zip(docs, source):
        expected = tokenizer.encode(record['text'], add_special_tokens=False).ids + [eos_id]
        if actual[doc['start']:doc['end']].tolist() != expected:
            raise ValueError(f'Token mismatch for input line {doc["input_line"]}')
    return {'documents_verified': len(docs), 'tokens_verified': len(actual),
            'checksums_and_exact_reencoding': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard-tokens', type=int, default=16384)
    args = parser.parse_args()
    if args.shard_tokens < 1:
        parser.error('--shard-tokens must be positive')
    output = ROOT / 'data/tokenized'
    if output.exists():
        raise FileExistsError(f'{output} already exists; remove explicitly before regenerating')
    tokenizer, provenance = load_tokenizer()
    eos_id = tokenizer.token_to_id('<|endoftext|>')
    stage = Path(tempfile.mkdtemp(prefix='.tokenized-', dir=ROOT / 'data'))
    try:
        manifest = {'format': 'raw headerless uint32; NOT np.save format', 'dtype': '<u4',
                    'byte_order': 'little', 'tokenizer': provenance,
                    'vocab_size': tokenizer.get_vocab_size(),
                    'minimum_embedding_rows': max(tokenizer.get_vocab().values()) + 1,
                    'eos_token_id': eos_id, 'pad_token_id': 1,
                    'add_bos': False, 'append_eos_per_document': True,
                    'padding': False, 'truncation': False, 'shard_tokens': args.shard_tokens,
                    'versions': {p: importlib.metadata.version(p)
                                 for p in ('numpy', 'tokenizers', 'huggingface-hub')},
                    'splits': {}}
        verification = {}
        for split in ('train', 'validation'):
            source = ROOT / f'data/processed/{split}.jsonl'
            entry = write_split(source, stage / split, tokenizer, eos_id, args.shard_tokens)
            manifest['splits'][split] = entry
            verification[split] = verify_split(stage, entry, source, tokenizer, eos_id)
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        stage.rename(output)
        report = {'output': 'data/tokenized', 'verification': verification}
        (ROOT / 'results/tokenization_report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == '__main__':
    main()
