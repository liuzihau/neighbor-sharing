"""Token data: builders (OWT, LM1B, import of the old BD3 validation set) and the
deterministic training stream.

On-disk format (``data/<name>/``)
--------------------------------
* ``train.bin`` / ``valid.bin``: flat ``uint16`` token ids, a whole number of
  ``seq_len`` blocks (row r is ``tokens[r*L:(r+1)*L]``).
* ``meta.json``: seq_len, rows per split, vocab, special ids, source and
  revision, tokenizer, and a SHA-256 of the first 64 MiB of each file.
* ``unigram.npy``: float64 training unigram counts (used by the G probes).

OWT follows BD3 ``get_dataset(wrap=True, insert_special_tokens=False)``:
GPT-2 tokens of each document, EOS (50256) appended to every document, all
documents concatenated, cut into 1024-token rows; the last 100k documents are
the validation split. ``valid.bin`` keeps the EOS separators (BD3's default,
and the training distribution); ``valid-noeos.bin`` drops them, which is the
convention of the record's validation set (the old adapter set
``insert_valid_eos=False``; checked token by token on server 4). One documented deviation: BD3 concatenates within each
1000-document ``map`` batch (so its rows depend on ``num_proc``); we
concatenate globally, which only changes which remainder tokens are dropped.

LM1B follows BD3 (``bert-base-uncased``, ``lm1b_detokenizer``, wrapped rows of
``[CLS] + 126 tokens + [SEP]``).

The stream (``TrainStream``) is a pure function of (seed, update): epoch e uses
``numpy.random.default_rng(mix(seed, e)).permutation(rows)`` and update n
reads the next ``global_batch`` rows of that order, so every arm sees the same
sequences in the same order and a resumed run is bit-identical.
"""
import hashlib
import json
import os
import queue
import re
import threading
from pathlib import Path

import numpy as np
import torch

OWT_REPO = "Skylion007/openwebtext"
OWT_REVISION = "79d93d786212f7344586290adb811d4ae6a1762c"
OWT_SHARDS = 80
OWT_VALID_DOCS = 100_000
LM1B_REPO = "dvruette/lm1b"


# ----------------------------------------------------------------------------
# helpers
def file_digest(path, limit=64 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read(limit))
    return digest.hexdigest()


def write_meta(root, **meta):
    root = Path(root)
    for split in ("train", "valid"):
        path = root / f"{split}.bin"
        if path.exists():
            meta.setdefault("sha256_64MiB", {})[split] = file_digest(path)
    with open(root / "meta.json", "w") as handle:
        json.dump(meta, handle, indent=2)


def read_meta(root):
    with open(Path(root) / "meta.json") as handle:
        return json.load(handle)


class BlockWriter:
    """Accumulates token ids and writes whole rows of ``seq_len`` to a uint16 file."""

    def __init__(self, path, seq_len, row_prefix=(), row_suffix=()):
        self.path, self.seq_len = Path(path), int(seq_len)
        self.prefix, self.suffix = list(row_prefix), list(row_suffix)
        self.body = self.seq_len - len(self.prefix) - len(self.suffix)
        self.buffer = np.empty(0, dtype=np.int64)
        self.rows = 0
        self.tokens_dropped = 0
        self.handle = open(self.path.with_suffix(".bin.partial"), "wb")
        self.counts = None

    def add(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= 65535):
            raise ValueError("token id outside uint16")
        self.buffer = np.concatenate([self.buffer, ids])
        full = (self.buffer.size // self.body) * self.body
        if full:
            body = self.buffer[:full].reshape(-1, self.body)
            parts = []
            if self.prefix:
                parts.append(np.broadcast_to(np.array(self.prefix), (body.shape[0], len(self.prefix))))
            parts.append(body)
            if self.suffix:
                parts.append(np.broadcast_to(np.array(self.suffix), (body.shape[0], len(self.suffix))))
            rows = np.concatenate(parts, axis=1).astype(np.uint16)
            self.handle.write(rows.tobytes())
            if self.counts is not None:
                self.counts += np.bincount(rows.reshape(-1), minlength=self.counts.size)
            self.rows += rows.shape[0]
            self.buffer = self.buffer[full:]

    def close(self):
        self.tokens_dropped = int(self.buffer.size)
        self.handle.close()
        os.replace(self.path.with_suffix(".bin.partial"), self.path)
        return self.rows


def _tokenize_batches(texts, tokenizer, batch=1000, eos=None, detokenizer=None):
    """Yield token-id lists (one per document) in order."""
    for start in range(0, len(texts), batch):
        chunk = texts[start:start + batch]
        if detokenizer is not None:
            chunk = [detokenizer(text) for text in chunk]
        encoded = tokenizer(chunk, add_special_tokens=False, return_attention_mask=False,
                            return_token_type_ids=False)["input_ids"]
        for ids in encoded:
            yield ids + [eos] if eos is not None else ids


# ----------------------------------------------------------------------------
# OWT
def build_owt(root, cache_dir=None, workers=16, seq_len=1024, revision=OWT_REVISION, shards_dir=None):
    """Download (pinned revision) and tokenize OpenWebText into ``root``.

    ``shards_dir`` may point at an existing copy of ``plain_text/*.parquet``.
    Tokenization runs shard by shard in a process pool; the order of documents
    is the shard order then the row order, as in the HF ``train`` split.
    """
    import pyarrow.parquet as pq
    from concurrent.futures import ProcessPoolExecutor

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if shards_dir is None:
        from huggingface_hub import snapshot_download
        local = snapshot_download(OWT_REPO, repo_type="dataset", revision=revision, cache_dir=cache_dir,
                                  allow_patterns=["plain_text/*.parquet"])
        shards_dir = Path(local) / "plain_text"
    shards = sorted(Path(shards_dir).glob("train-*-of-*.parquet"))
    if len(shards) != OWT_SHARDS:
        raise RuntimeError(f"expected {OWT_SHARDS} OWT shards in {shards_dir}, found {len(shards)}")
    doc_counts = [pq.ParquetFile(path).metadata.num_rows for path in shards]
    total_docs = sum(doc_counts)
    first_valid = total_docs - OWT_VALID_DOCS
    print(f"[owt] {total_docs} documents; train = first {first_valid}, valid = last {OWT_VALID_DOCS}", flush=True)

    tmp = root / "tokens"
    tmp.mkdir(exist_ok=True)
    jobs = [(str(path), str(tmp / f"{index:05d}.npy")) for index, path in enumerate(shards)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, _ in enumerate(pool.map(_owt_shard, jobs)):
            print(f"[owt] tokenized shard {done + 1}/{len(jobs)}", flush=True)

    train = BlockWriter(root / "train.bin", seq_len)
    valid = BlockWriter(root / "valid.bin", seq_len)
    valid_noeos = BlockWriter(root / "valid-noeos.bin", seq_len)
    train.counts = np.zeros(65536, dtype=np.int64)
    seen = 0
    for index, count in enumerate(doc_counts):
        data = np.load(tmp / f"{index:05d}.npy", allow_pickle=False)
        offsets = np.load(tmp / f"{index:05d}.offsets.npy", allow_pickle=False)
        split = min(max(first_valid - seen, 0), count)          # documents of this shard in train
        cut = int(offsets[split])
        if cut:
            train.add(data[:cut])
        if cut < data.size:
            valid.add(data[cut:])
            valid_noeos.add(data[cut:][data[cut:] != 50256])
        seen += count
    rows_train, rows_valid = train.close(), valid.close()
    rows_noeos = valid_noeos.close()
    np.save(root / "unigram.npy", train.counts[:50259].astype(np.float64))
    write_meta(root, name="owt", seq_len=seq_len,
               rows={"train": rows_train, "valid": rows_valid, "valid-noeos": rows_noeos},
               documents={"train": first_valid, "valid": OWT_VALID_DOCS}, vocab_size=50259, mask_id=50258,
               pad_id=50257, eos_id=50256, tokenizer="gpt2", source=OWT_REPO, revision=revision,
               dropped_tail_tokens={"train": train.tokens_dropped, "valid": valid.tokens_dropped},
               note="EOS appended per document; global concatenation; no BOS/EOS per row. "
                    "valid-noeos.bin: the record's convention (old adapter set insert_valid_eos=False)")
    for path in tmp.glob("*.npy"):
        path.unlink()
    tmp.rmdir()
    print(f"[owt] train rows {rows_train}, valid rows {rows_valid}", flush=True)


def _owt_shard(job):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    source, target = job
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    texts = pq.read_table(source, columns=["text"]).column("text").to_pylist()
    pieces, lengths = [], []
    for ids in _tokenize_batches(texts, tokenizer, eos=50256):
        pieces.append(np.asarray(ids, dtype=np.uint16))
        lengths.append(len(ids))
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    np.save(target, np.concatenate(pieces) if pieces else np.zeros(0, np.uint16), allow_pickle=False)
    np.save(target.replace(".npy", ".offsets.npy"), offsets, allow_pickle=False)
    return target


# ----------------------------------------------------------------------------
# LM1B
def lm1b_detokenizer(x):
    """BD3 ``dataloader.lm1b_detokenizer`` (verbatim logic)."""
    x = x.replace('http : / / ', 'http://')
    x = x.replace('https : / / ', 'https://')
    x = re.sub(r' \'(\w+)', r"'\1", x)
    x = re.sub(r' (\w+) \. ', r' \1. ', x)
    x = re.sub(r' (\w+) \.$', r' \1.', x)
    x = x.replace(' ? ', '? ')
    x = re.sub(r' \?$', '?', x)
    x = x.replace(' ! ', '! ')
    x = re.sub(r' \!$', '!', x)
    x = x.replace(' , ', ', ')
    x = x.replace(' : ', ': ')
    x = x.replace(' ; ', '; ')
    x = x.replace(' / ', '/')
    x = re.sub(r'\" ([^\"]+) \"', r'"\1"', x)
    x = re.sub(r'\' ([^\']+) \'', r"'\1'", x)
    x = re.sub(r'\( ([^\(\)]+) \)', r"(\1)", x)
    x = re.sub(r'\[ ([^\[\]]+) \]', r"[\1]", x)
    x = x.replace('$ ', '$')
    x = x.replace('£ ', '£')
    return x


def build_lm1b(root, cache_dir=None, seq_len=128, revision=None):
    """LM1B as in BD3 (wrapped, [CLS] + 126 + [SEP] rows, SEP after each sentence)."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    local = Path(snapshot_download(LM1B_REPO, repo_type="dataset", revision=revision, cache_dir=cache_dir,
                                   allow_patterns=["data/*.parquet", "*.json", "*.md"]))
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    rows = {}
    for split, pattern in (("train", "train"), ("valid", "test")):
        files = sorted((local / "data").glob(f"{pattern}*.parquet"))
        if not files:
            raise RuntimeError(f"no {pattern} parquet files in {local / 'data'}")
        writer = BlockWriter(root / f"{split}.bin", seq_len, row_prefix=[cls_id], row_suffix=[sep_id])
        if split == "train":
            writer.counts = np.zeros(65536, dtype=np.int64)
        for path in files:
            texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
            for ids in _tokenize_batches(texts, tokenizer, eos=sep_id, detokenizer=lm1b_detokenizer):
                writer.add(ids)
        rows[split] = writer.close()
        if split == "train":
            np.save(root / "unigram.npy", writer.counts[:tokenizer.vocab_size].astype(np.float64))
    write_meta(root, name="lm1b", seq_len=seq_len, rows=rows, vocab_size=tokenizer.vocab_size,
               mask_id=tokenizer.mask_token_id, pad_id=tokenizer.pad_token_id, tokenizer="bert-base-uncased",
               source=LM1B_REPO, revision=revision, note="BD3 wrapped LM1B: [CLS] + 126 + [SEP]; SEP per sentence")
    print(f"[lm1b] rows {rows}", flush=True)


# ----------------------------------------------------------------------------
# import of the old BD3 validation set (exact comparability with the record)
def import_bd3_valid(arrow_dir, root, seq_len=1024):
    """Copy ``input_ids`` of an HF ``save_to_disk`` dataset into ``valid.bin``.

    Used on the old server to evaluate converted checkpoints on the exact
    validation rows of the record (110,143 rows of 1024 tokens).
    """
    from datasets import load_from_disk

    dataset = load_from_disk(str(arrow_dir)).with_format("numpy", columns=["input_ids"])
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    writer = BlockWriter(root / "valid.bin", seq_len)
    for start in range(0, len(dataset), 4096):
        block = np.asarray(dataset[start:start + 4096]["input_ids"], dtype=np.int64)
        if block.shape[1] != seq_len:
            raise ValueError(f"rows have length {block.shape[1]}, expected {seq_len}")
        writer.add(block.reshape(-1))
    rows = writer.close()
    meta = {}
    if (root / "meta.json").exists():
        meta = read_meta(root)
    meta.setdefault("rows", {})["valid"] = rows
    meta.update(valid_source=f"bd3 arrow import: {arrow_dir}")
    write_meta(root, **meta)
    return rows


# ----------------------------------------------------------------------------
# reading
class TokenFile:
    def __init__(self, path, seq_len):
        self.path, self.seq_len = Path(path), int(seq_len)
        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        if self.tokens.size % self.seq_len:
            raise ValueError(f"{path}: size is not a multiple of seq_len={seq_len}")
        self.rows = self.tokens.size // self.seq_len

    def get(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        out = np.empty((rows.size, self.seq_len), dtype=np.int64)
        for k, row in enumerate(rows):
            out[k] = self.tokens[row * self.seq_len:(row + 1) * self.seq_len]
        return out


def mix(*parts):
    from .diffusion import mix_seed
    return mix_seed(*parts)


class TrainStream:
    """Rows for update n: a pure function of (seed, n)."""

    def __init__(self, path, seq_len, global_batch, seed):
        self.file = TokenFile(path, seq_len)
        self.global_batch, self.seed = int(global_batch), int(seed)
        self.per_epoch = self.file.rows // self.global_batch
        if self.per_epoch == 0:
            raise ValueError("fewer rows than one global batch")
        self._epoch, self._order = None, None

    def rows_for(self, update):
        epoch, index = divmod(int(update), self.per_epoch)
        if epoch != self._epoch:
            self._order = np.random.default_rng(mix(self.seed, "epoch", epoch)).permutation(self.file.rows)
            self._epoch = epoch
        return self._order[index * self.global_batch:(index + 1) * self.global_batch]

    def batch(self, update):
        return torch.from_numpy(self.file.get(self.rows_for(update)))


class Prefetcher:
    """Background thread that reads update n+1.. while update n trains."""

    def __init__(self, stream, start, stop, depth=2):
        self.stream, self.queue = stream, queue.Queue(maxsize=depth)
        self.thread = threading.Thread(target=self._run, args=(start, stop), daemon=True)
        self.thread.start()

    def _run(self, start, stop):
        for update in range(start, stop):
            self.queue.put((update, self.stream.batch(update).pin_memory()
                            if torch.cuda.is_available() else self.stream.batch(update)))
        self.queue.put(None)

    def __iter__(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            yield item


def validation_rows(path, seq_len, examples, seed=2026):
    """A fixed subset of validation rows (the first ``examples`` rows of a seeded permutation)."""
    file = TokenFile(path, seq_len)
    if examples >= file.rows:
        return file.get(np.arange(file.rows))
    order = np.random.default_rng(mix(seed, "valid")).permutation(file.rows)[:examples]
    return file.get(np.sort(order))


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Build token data (see module docstring).")
    sub = parser.add_subparsers(dest="command", required=True)
    owt = sub.add_parser("owt")
    owt.add_argument("--root", default="data/owt")
    owt.add_argument("--cache-dir", default=None)
    owt.add_argument("--shards-dir", default=None, help="existing plain_text/*.parquet (skips the download)")
    owt.add_argument("--workers", type=int, default=16)
    lm1b = sub.add_parser("lm1b")
    lm1b.add_argument("--root", default="data/lm1b")
    lm1b.add_argument("--cache-dir", default=None)
    lm1b.add_argument("--revision", default=None)
    old = sub.add_parser("import-bd3-valid")
    old.add_argument("arrow_dir")
    old.add_argument("--root", default="data/owt-bd3valid")
    sample = sub.add_parser("owt-sample", help="small train/valid from one parquet shard (smoke tests only)")
    sample.add_argument("parquet")
    sample.add_argument("--root", default="data/owt-sample")
    sample.add_argument("--valid-docs", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.command == "owt":
        build_owt(args.root, args.cache_dir, args.workers, shards_dir=args.shards_dir)
    elif args.command == "lm1b":
        build_lm1b(args.root, args.cache_dir, revision=args.revision)
    elif args.command == "import-bd3-valid":
        print(import_bd3_valid(args.arrow_dir, args.root))
    else:
        build_owt_sample(args.parquet, args.root, args.valid_docs)


def build_owt_sample(parquet, root, valid_docs=2000, seq_len=1024):
    """Tokenize one OWT parquet shard: last ``valid_docs`` documents are validation."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    texts = pq.read_table(parquet, columns=["text"]).column("text").to_pylist()
    split = len(texts) - valid_docs
    train, valid = BlockWriter(root / "train.bin", seq_len), BlockWriter(root / "valid.bin", seq_len)
    valid_noeos = BlockWriter(root / "valid-noeos.bin", seq_len)
    train.counts = np.zeros(65536, dtype=np.int64)
    for k, ids in enumerate(_tokenize_batches(texts, tokenizer, eos=50256)):
        if k < split:
            train.add(ids)
        else:
            valid.add(ids)
            valid_noeos.add(ids[:-1])
    rows = {"train": train.close(), "valid": valid.close(), "valid-noeos": valid_noeos.close()}
    np.save(root / "unigram.npy", train.counts[:50259].astype(np.float64))
    write_meta(root, name="owt-sample", seq_len=seq_len, rows=rows, vocab_size=50259, mask_id=50258, pad_id=50257,
               eos_id=50256, tokenizer="gpt2", source=str(parquet), note="smoke-test sample, not for results")
    print(f"[owt-sample] {rows}")


if __name__ == "__main__":
    main()
