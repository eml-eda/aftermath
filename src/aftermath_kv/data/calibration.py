import os
import random

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from aftermath_kv.environment import get_env


def get_cache_dirs(cache_dir):
    """Return separate cache directories for datasets and aftermath_kv.models."""
    if cache_dir is None:
        return None, None
    datasets_cache = os.path.join(os.path.dirname(cache_dir), "datasets")
    return datasets_cache, cache_dir


def load_wikitext_dataset(config_name, **kwargs):
    """Load the canonical Hub dataset, retaining compatibility with legacy offline caches."""
    if get_env("WIKITEXT_REVISION"):
        kwargs.setdefault("revision", get_env("WIKITEXT_REVISION"))
    try:
        return load_dataset("Salesforce/wikitext", config_name, **kwargs)
    except (ConnectionError, FileNotFoundError, OSError, ValueError):
        return load_dataset("wikitext", config_name, **kwargs)


def get_wikitext2(nsamples, seed, seqlen, model, cache_dir=None, revision=None):
    print("get_wikitext2")
    datasets_cache, models_cache = get_cache_dirs(cache_dir)
    traindata = load_wikitext_dataset('wikitext-2-raw-v1', split='train', cache_dir=datasets_cache)
    testdata = load_wikitext_dataset('wikitext-2-raw-v1', split='test', cache_dir=datasets_cache)
    if 'mpt' in model.lower():
        tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True, cache_dir=models_cache, revision=revision)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False, cache_dir=models_cache, revision=revision)

    trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc


def get_c4(nsamples, seed, seqlen, model, cache_dir=None, revision=None):
    print("get_c4")
    datasets_cache, models_cache = get_cache_dirs(cache_dir)

    traindata = load_dataset(
        'allenai/c4',
        data_files={'train': 'en/c4-train.00000-of-01024.json.gz'},
        split='train',
        cache_dir=datasets_cache
    )
    valdata = load_dataset(
        'allenai/c4',
        data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
        split='validation',
        cache_dir=datasets_cache
    )

    if 'mpt' in model.lower():
        tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True, cache_dir=models_cache, revision=revision)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False, cache_dir=models_cache, revision=revision)

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    random.seed(0)
    valenc = []
    for _ in range(256):
        while True:
            i = random.randint(0, len(valdata) - 1)
            tmp = tokenizer(valdata[i]['text'], return_tensors='pt')
            if tmp.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        valenc.append(tmp.input_ids[:, i:j])
    valenc = torch.hstack(valenc)

    return trainloader, valenc

def get_c4_new(nsamples, seed, seqlen, model, cache_dir=None, revision=None):
    print("get_c4_new")
    datasets_cache, models_cache = get_cache_dirs(cache_dir)

    traindata = load_dataset(
        'allenai/c4',
        data_files={'train': 'en/c4-train.00000-of-01024.json.gz'},
        split='train',
        cache_dir=datasets_cache
    )
    valdata = load_dataset(
        'allenai/c4',
        data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
        split='validation',
        cache_dir=datasets_cache
    )

    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False, cache_dir=models_cache, revision=revision)

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]["text"], return_tensors="pt")
            if trainenc.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    valenc = tokenizer(" ".join(valdata[:1100]["text"]), return_tensors="pt")
    valenc = valenc.input_ids[:, : (256 * seqlen)]
    return trainloader, valenc


def get_loaders(
    name, nsamples=128, seed=0, seqlen=2048, model='', cache_dir=None, revision=None,
):
    if get_env("DATA_DIR"):
        import hashlib
        import json
        from pathlib import Path

        from aftermath_kv.artifacts import sha256_file
        from aftermath_kv.data.prepare import token_identity, token_key

        root = Path(get_env("DATA_DIR")).expanduser()
        identity = token_identity(name, nsamples, seed, seqlen, model, revision)
        records = json.loads((root / "data_manifest.json").read_text())["records"]
        record = next((r for r in records if r.get("identity") == identity), None)
        if record is None or record["file"] != f"{token_key(identity)}.pt":
            raise ValueError("Materialized data do not match this model, seed, split role or token budget")
        path = root / record["file"]
        if sha256_file(path) != record["sha256"]:
            raise ValueError("Materialized calibration/update tensor checksum mismatch")
        tokens = torch.load(path, weights_only=True, map_location="cpu")
        if tokens.dtype != torch.long or tuple(tokens.shape) != (nsamples, seqlen):
            raise ValueError("Materialized data have the wrong shape or dtype")
        if hashlib.sha256(tokens.contiguous().numpy().tobytes()).hexdigest() != record["tokens_sha256"]:
            raise ValueError("Materialized token hash mismatch")
        loader = []
        for row in tokens:
            inp = row.unsqueeze(0)
            target = inp.clone()
            target[:, :-1] = -100
            loader.append((inp, target))
        return loader, None
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, model, cache_dir=cache_dir, revision=revision)
    if 'c4' in name:
        if 'new' in name:
            return get_c4_new(nsamples, seed, seqlen, model, cache_dir=cache_dir, revision=revision)
        return get_c4(nsamples, seed, seqlen, model, cache_dir=cache_dir, revision=revision)
    raise ValueError(f"Unsupported calibration dataset: {name}")
