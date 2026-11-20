"""Prepare a deterministic held-out WikiText-2 token stream for latency tests."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer


def prepare(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    candidates = sorted(args.datasets.glob("Salesforce___wikitext/**/wikitext-test.arrow"))
    if not candidates:
        raise FileNotFoundError("Cached WikiText-2 test Arrow file is required")
    dataset = Dataset.from_file(str(candidates[-1]))
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218",
        local_files_only=True,
    )
    tokens = tokenizer.encode("\n\n".join(dataset["text"]), add_special_tokens=False, verbose=False)
    if len(tokens) < args.length:
        raise ValueError("Insufficient held-out tokens")
    offset = random.Random(1373).randrange(len(tokens) - args.length + 1)
    result = tokens[offset:offset + args.length]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")
    metadata = {"dataset": "WikiText-2", "split": "test", "seed": 1373,
                "arrow": str(candidates[-1]), "offset": offset, "length": args.length,
                "token_sha256": hashlib.sha256(json.dumps(result).encode()).hexdigest()}
    args.output.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length", type=int, default=65536)
    prepare(parser.parse_args())
