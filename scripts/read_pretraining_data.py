#!/usr/bin/env python3
"""Read raw shards and demonstrate causal next-token training examples."""

import argparse
import json
from pathlib import Path

from pretrain_data import ShardedTokenDataset

ROOT = Path(__file__).resolve().parents[1]


def iter_examples(root, split='train', sequence_length=128):
    """Yield int64 inputs/labels, carrying tokens across shard boundaries.

    Each example advances by sequence_length tokens, retaining one token for
    the next example. Only the final incomplete example is omitted. This
    reader permits attention across document boundaries, as simple OLMo FSL
    concatenate-and-chunk training does. It does not apply document masks.
    """
    dataset = ShardedTokenDataset(root, split, sequence_length)
    for item in dataset:
        yield item["input_ids"].numpy(), item["labels"].numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['train', 'validation'], default='train')
    parser.add_argument('--sequence-length', type=int, default=128)
    args = parser.parse_args()
    examples = iter_examples(ROOT / 'data/tokenized', args.split, args.sequence_length)
    first = next(examples, None)
    if first is None:
        raise ValueError('Split too short for this sequence length')
    count = 1 + sum(1 for _ in examples)
    report = {'split': args.split, 'sequence_length': args.sequence_length,
              'full_examples': count, 'input_shape': list(first[0].shape),
              'label_shape': list(first[1].shape), 'dtype': str(first[0].dtype),
              'first_input_ids': first[0][:12].tolist(),
              'first_label_ids': first[1][:12].tolist()}
    (ROOT / f'results/{args.split}_reader_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
