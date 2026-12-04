#!/usr/bin/env python3
"""Download and tokenize OpenWebText (stanford-cs336/owt-sample) into uint16 memmap binary files.

Usage:
    # Download + tokenize with GPT-2 BPE (requires tiktoken or transformers)
    python scripts/prepare_owt.py --data_dir data/owt --download --tokenizer gpt2

    # Tokenize already downloaded owt_train.txt / owt_valid.txt
    python scripts/prepare_owt.py --data_dir data/owt --tokenizer gpt2 --num_workers 16
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np
from tqdm import tqdm

OWT_BASE_URL = "https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main"
EOT_STR = "<|endoftext|>"

_WORKER_ENC = None
_WORKER_MODE = None


def _init_worker(tokenizer_name: str):
    global _WORKER_ENC, _WORKER_MODE
    _WORKER_MODE = tokenizer_name
    if tokenizer_name == "gpt2":
        try:
            import tiktoken

            _WORKER_ENC = tiktoken.get_encoding("gpt2")
        except ImportError:
            from transformers import AutoTokenizer

            _WORKER_ENC = AutoTokenizer.from_pretrained("gpt2")
            _WORKER_MODE = "hf_gpt2"
    elif tokenizer_name == "byte":
        _WORKER_ENC = None
    else:
        from transformers import AutoTokenizer

        _WORKER_ENC = AutoTokenizer.from_pretrained(tokenizer_name)
        _WORKER_MODE = "hf"


def _encode_chunk(text: str) -> np.ndarray:
    if _WORKER_MODE == "gpt2":
        tokens = _WORKER_ENC.encode(text, allowed_special={EOT_STR})
        return np.asarray(tokens, dtype=np.uint16)
    elif _WORKER_MODE in ("hf_gpt2", "hf"):
        tokens = _WORKER_ENC.encode(text, add_special_tokens=False)
        dtype = np.uint16 if _WORKER_ENC.vocab_size < 65535 else np.uint32
        return np.asarray(tokens, dtype=dtype)
    elif _WORKER_MODE == "byte":
        return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.uint16)
    else:
        raise ValueError(f"Unknown tokenizer mode: {_WORKER_MODE}")


def download_and_extract(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in ("owt_train.txt", "owt_valid.txt"):
        txt_path = data_dir / split
        gz_path = data_dir / f"{split}.gz"
        if txt_path.exists():
            print(f"[prepare_owt] Already exists: {txt_path}")
            continue
        url = f"{OWT_BASE_URL}/{split}.gz"
        print(f"[prepare_owt] Downloading {url} -> {gz_path}")
        urllib.request.urlretrieve(url, gz_path)
        print(f"[prepare_owt] Extracting {gz_path} -> {txt_path}")
        with gzip.open(gz_path, "rb") as f_in, open(txt_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        gz_path.unlink()


def _iter_text_chunks(path: Path, chunk_bytes: int = 4 * 1024 * 1024):
    """Yield ~chunk_bytes pieces aligned to line boundaries to avoid splitting words/tokens."""
    with open(path, encoding="utf-8", errors="replace") as f:
        buf: list[str] = []
        cur = 0
        for line in f:
            buf.append(line)
            cur += len(line)
            if cur >= chunk_bytes:
                yield "".join(buf)
                buf.clear()
                cur = 0
        if buf:
            yield "".join(buf)


def tokenize_file(
    src_path: Path,
    dst_path: Path,
    tokenizer_name: str,
    num_workers: int,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> tuple[int, str]:
    file_size = src_path.stat().st_size
    est_chunks = max(1, file_size // chunk_bytes + 1)
    total_tokens = 0
    dtype_str = "uint16"

    with (
        mp.Pool(processes=num_workers, initializer=_init_worker, initargs=(tokenizer_name,)) as pool,
        open(dst_path, "wb") as f_out,
    ):
        for arr in tqdm(
            pool.imap(_encode_chunk, _iter_text_chunks(src_path, chunk_bytes), chunksize=1),
            total=est_chunks,
            desc=f"Tokenizing {src_path.name}",
        ):
            dtype_str = str(arr.dtype)
            f_out.write(arr.tobytes())
            total_tokens += len(arr)

    print(f"[prepare_owt] Wrote {total_tokens:,} tokens ({dtype_str}) -> {dst_path}")
    return total_tokens, dtype_str


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare OpenWebText binary token datasets.")
    parser.add_argument("--data_dir", type=str, default="/data/owt", help="Directory containing raw owt_train.txt / owt_valid.txt.")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory for tokenized .bin and meta.json (defaults to --data_dir; set to /mnt/mnt/zjdx/data/intermediate/$USER/owt_bin on read-only /data/owt).",
    )
    parser.add_argument("--download", action="store_true", help="Download owt_train.txt.gz and owt_valid.txt.gz.")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="gpt2",
        help="Tokenizer to use: 'gpt2' (tiktoken/HF, vocab=50257), 'byte' (vocab=256), or any HF tokenizer ID.",
    )
    parser.add_argument("--num_workers", type=int, default=min(16, os.cpu_count() or 4))
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.download:
        download_and_extract(data_dir)

    if args.tokenizer == "gpt2":
        vocab_size = 50257
    elif args.tokenizer == "byte":
        vocab_size = 256
    else:
        from transformers import AutoTokenizer

        vocab_size = AutoTokenizer.from_pretrained(args.tokenizer).vocab_size

    meta = {"tokenizer": args.tokenizer, "vocab_size": vocab_size}
    for split in ("train", "valid"):
        src = data_dir / f"owt_{split}.txt"
        dst = out_dir / f"owt_{split}.bin"
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}. Pass --download or place owt_{split}.txt in {data_dir}.")
        n_tokens, dtype_str = tokenize_file(src, dst, args.tokenizer, args.num_workers)
        meta[f"num_{split}_tokens"] = n_tokens
        meta["dtype"] = dtype_str

    meta_path = out_dir / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[prepare_owt] Saved metadata to {meta_path}: {meta}")


if __name__ == "__main__":
    main()
