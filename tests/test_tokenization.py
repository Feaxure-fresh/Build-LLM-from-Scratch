"""Check shard boundaries, EOS handling, and next-token targets offline."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from tokenize_data import write_split, verify_split
from read_pretraining_data import iter_examples


class TokenizationTests(unittest.TestCase):
    def test_shards_preserve_all_tokens_and_shift_across_boundaries(self):
        tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0, 'a': 1, 'b': 2, 'EOS': 3}, unk_token='[UNK]'))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            source = root / 'input.jsonl'
            source.write_text(json.dumps({'text': 'a b a b a'}) + '\n' +
                              json.dumps({'text': 'b a'}) + '\n')
            entry = write_split(source, root / 'train', tokenizer, 3, shard_tokens=3)
            self.assertEqual([s['tokens'] for s in entry['shards']], [3, 3, 3])
            arrays = [np.fromfile(root / s['path'], dtype='<u4') for s in entry['shards']]
            self.assertEqual(np.concatenate(arrays).tolist(), [1, 2, 1, 2, 1, 3, 2, 1, 3])
            self.assertTrue(verify_split(root, entry, source, tokenizer, 3)['checksums_and_exact_reencoding'])
            (root / 'manifest.json').write_text(json.dumps({'dtype': '<u4', 'splits': {'train': entry}}))
            examples = list(iter_examples(root, sequence_length=4))
            self.assertEqual(len(examples), 2)
            self.assertEqual(examples[0][0].tolist(), [1, 2, 1, 2])
            self.assertEqual(examples[0][1].tolist(), [2, 1, 2, 1])
            self.assertEqual(examples[1][0].tolist(), [1, 3, 2, 1])
            self.assertEqual(examples[1][1].tolist(), [3, 2, 1, 3])
            self.assertEqual(examples[0][0].dtype, np.int64)
            self.assertEqual(len(list(iter_examples(root, sequence_length=20))), 0)
            # A same-size corruption must fail checksum verification.
            path = root / entry['shards'][0]['path']
            path.write_bytes(b'\x00' * path.stat().st_size)
            with self.assertRaises(ValueError):
                verify_split(root, entry, source, tokenizer, 3)

    def test_uint32_preserves_large_ids_and_final_partial_shard(self):
        tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0, 'a': 70000, 'EOS': 100257}, unk_token='[UNK]'))
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            source = root / 'input.jsonl'
            source.write_text('{"text": "a"}\n')
            entry = write_split(source, root / 'train', tokenizer, 100257, shard_tokens=10)
            self.assertEqual(entry['shards'][0]['tokens'], 2)
            self.assertEqual(np.fromfile(root / entry['shards'][0]['path'], dtype='<u4').tolist(), [70000, 100257])


if __name__ == '__main__':
    unittest.main()
