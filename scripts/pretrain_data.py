#!/usr/bin/env python3
"""Shard-aware fixed-length dataset and deterministic pretraining loaders."""

from bisect import bisect_right
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class ShardedTokenDataset(Dataset):
    """View ordered binary shards as one continuous stream of token IDs.

    An item contains ``sequence_length + 1`` tokens. Its first ``T`` tokens are
    model inputs and its last ``T`` tokens are next-token targets. An item may
    span shard and document boundaries; EOS marks documents, while shards are
    only storage files.
    """

    def __init__(self, root, split="train", sequence_length=128):
        self.root = Path(root)
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        self.sequence_length = sequence_length
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        if split not in self.manifest["splits"]:
            raise ValueError(f"Unknown split: {split}")
        self.split = split
        self.dtype = np.dtype(self.manifest["dtype"])
        self.shards = []
        self.shard_ends = []
        total = 0
        for entry in self.manifest["splits"][split]["shards"]:
            path = self.root / entry["path"]
            expected_bytes = entry["tokens"] * self.dtype.itemsize
            if path.stat().st_size != expected_bytes:
                raise ValueError(f"Shard size mismatch: {path}")
            self.shards.append(np.memmap(path, dtype=self.dtype, mode="r"))
            total += entry["tokens"]
            self.shard_ends.append(total)
        if total != self.manifest["splits"][split]["tokens"]:
            raise ValueError("Manifest split token total does not match its shards")
        self.num_tokens = total

    def __len__(self):
        # Windows advance by T. Only the final incomplete next-token window is omitted.
        return max(0, (self.num_tokens - 1) // self.sequence_length)

    def _read(self, start, count):
        """Read a global token range, continuing across as many shards as needed."""
        if start < 0 or count < 0 or start + count > self.num_tokens:
            raise IndexError("Token range outside split")
        pieces = []
        position = start
        remaining = count
        while remaining:
            shard_index = bisect_right(self.shard_ends, position)
            shard_start = 0 if shard_index == 0 else self.shard_ends[shard_index - 1]
            local_start = position - shard_start
            take = min(remaining, len(self.shards[shard_index]) - local_start)
            pieces.append(np.asarray(
                self.shards[shard_index][local_start : local_start + take], dtype=np.int64
            ))
            position += take
            remaining -= take
        return np.concatenate(pieces) if len(pieces) > 1 else pieces[0].copy()

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.sequence_length
        window = self._read(start, self.sequence_length + 1)
        return {
            "input_ids": torch.from_numpy(window[:-1]),
            "labels": torch.from_numpy(window[1:]),
        }


class StatefulDistributedSampler(Sampler):
    """Deterministically shard indices and remember the current epoch/offset."""

    def __init__(self, dataset, *, rank=0, world_size=1, shuffle=True, seed=42):
        self.dataset = dataset
        self.rank, self.world_size = rank, world_size
        self.shuffle, self.seed = shuffle, seed
        self.epoch, self.offset = 0, 0

    def _indices(self):
        indices = torch.arange(len(self.dataset))
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = indices[torch.randperm(len(indices), generator=generator)]
        # Dropping the tail makes every data rank execute the same number of steps.
        usable = len(indices) - len(indices) % self.world_size
        return indices[:usable][self.rank:usable:self.world_size].tolist()

    def __iter__(self):
        indices = self._indices()
        start = min(self.offset, len(indices))
        for position in range(start, len(indices)):
            self.offset = position + 1
            yield indices[position]

    def __len__(self):
        return len(self.dataset) // self.world_size

    def next_epoch(self):
        self.epoch += 1
        self.offset = 0

    def state_dict(self):
        return {"epoch": self.epoch, "offset": self.offset}

    def load_state_dict(self, state):
        self.epoch = int(state["epoch"])
        self.offset = int(state["offset"])


class DocumentTokenDataset(ShardedTokenDataset):
    """Pack document slices into fixed-size examples without loading the corpus.

    References are built from the existing document index; only requested token
    slices are read. Long documents may span examples. EOS is retained, and
    targets crossing document boundaries or padding are ignored.
    """

    def __init__(self, root, split="train", sequence_length=128, *, packing=False,
                 seed=42):
        super().__init__(root, split, sequence_length)
        index = self.root / split / "documents.jsonl"
        self.documents = [json.loads(line) for line in index.read_text().splitlines() if line]
        cursor = 0
        for doc in self.documents:
            if doc["start"] != cursor or doc["end"] <= cursor:
                raise ValueError("Document index must cover the stream contiguously")
            cursor = doc["end"]
        if cursor != self.num_tokens:
            raise ValueError("Document index does not cover all tokens")
        self.ends = np.array([d["end"] for d in self.documents])
        self.packing = packing
        self.bins = []
        if packing:
            order = np.random.default_rng(seed).permutation(len(self.documents))
            current, available = [], sequence_length
            for doc_id in order:
                doc = self.documents[int(doc_id)]
                start = doc["start"]
                while start < doc["end"]:
                    count = min(available, doc["end"] - start)
                    current.append((int(doc_id), start, count))
                    start += count
                    available -= count
                    if not available:
                        self.bins.append(current)
                        current, available = [], sequence_length
            if current:
                self.bins.append(current)

    def __len__(self):
        return len(self.bins) if self.packing else super().__len__()

    def __getitem__(self, index):
        if not self.packing:
            item = super().__getitem__(index)
            if index < 0:
                index += len(self)
            positions = np.arange(index * self.sequence_length,
                                  (index + 1) * self.sequence_length + 1)
            ids = torch.from_numpy(np.searchsorted(self.ends, positions, side="right"))
            item["document_ids"] = ids[:-1]
            item["labels"][ids[:-1] != ids[1:]] = -100
            return item
        segments = self.bins[index]
        inputs = torch.full((self.sequence_length,), self.manifest.get("pad_token_id", 0),
                            dtype=torch.long)
        labels = torch.full_like(inputs, -100)
        doc_ids = torch.full_like(inputs, -1)
        offset = 0
        for doc_id, start, count in segments:
            inputs[offset:offset + count] = torch.from_numpy(self._read(start, count))
            target_count = min(count, self.documents[doc_id]["end"] - start - 1)
            if target_count:
                labels[offset:offset + target_count] = torch.from_numpy(
                    self._read(start + 1, target_count))
            doc_ids[offset:offset + count] = doc_id
            offset += count
        return {"input_ids": inputs, "labels": labels, "document_ids": doc_ids}


def build_dataloader(root, split, sequence_length, batch_size, *, shuffle, seed=42,
                     rank=0, world_size=1, document_packing=False,
                     intra_document_masking=False):
    """Build a reproducible, resumable loader for one data-parallel rank."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    dataset = (DocumentTokenDataset(root, split, sequence_length,
                                   packing=document_packing, seed=seed)
               if document_packing or intra_document_masking else
               ShardedTokenDataset(root, split, sequence_length))
    if len(dataset) < world_size:
        raise ValueError("Not enough training sequences for the data-parallel world size")
    sampler = StatefulDistributedSampler(
        dataset, rank=rank, world_size=world_size, shuffle=shuffle, seed=seed
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        drop_last=False,
    )
