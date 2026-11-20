"""PALU-compatible LongBench prompting, truncation, generation, and scoring."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

NO_CHAT_TASKS = {
    "longbench_trec",
    "longbench_triviaqa",
    "longbench_samsum",
    "longbench_lsht",
    "longbench_lcc",
    "longbench_repobench-p",
}


def middle_truncate_prompt(tokenizer: Any, prompt: str, max_tokens: int) -> str:
    """Match PALU/LongBench middle truncation while preserving both prompt ends."""
    token_ids = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
    if token_ids.numel() <= max_tokens:
        return prompt
    left = max_tokens // 2
    right = max_tokens - left
    first = tokenizer.decode(token_ids[:left], skip_special_tokens=True)
    last = tokenizer.decode(token_ids[-right:], skip_special_tokens=True)
    return first + last


def apply_model_chat_template(
    tokenizer: Any, prompt: str, *, model_family: str, task_name: str
) -> str:
    """Apply PALU's task exclusions and an appropriate chat template when available."""
    if task_name in NO_CHAT_TASKS or not getattr(tokenizer, "chat_template", None):
        return prompt
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if model_family == "qwen":
        kwargs["enable_thinking"] = False
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def _standard_error(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def _generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    task_name: str,
    max_new_tokens: int,
    input_device: torch.device,
) -> str:
    inputs = tokenizer(prompt, truncation=False, return_tensors="pt").to(input_device)
    context_length = inputs.input_ids.shape[-1]
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "num_beams": 1,
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if task_name == "longbench_samsum":
        newline_id = tokenizer.encode("\n", add_special_tokens=False)[-1]
        kwargs["min_length"] = context_length + 1
        kwargs["eos_token_id"] = [tokenizer.eos_token_id, newline_id]
    with torch.inference_mode():
        output = model.generate(**inputs, **kwargs)[0, context_length:]
    return tokenizer.decode(output, skip_special_tokens=True)


def evaluate_longbench_palu(
    model: Any,
    tokenizer: Any,
    *,
    task_names: Iterable[str],
    model_family: str,
    input_device: torch.device,
    max_length: int,
    output_path: Path | None,
    limit: float | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate LongBench with PALU's direct-generation protocol and official metrics."""
    from lm_eval.tasks import TaskManager

    manager = TaskManager()
    loaded = manager.load(list(task_names))["tasks"]
    results: dict[str, dict[str, float]] = {}
    for task_name in task_names:
        task = loaded[task_name]
        docs = list(task.eval_docs)
        if limit is not None:
            count = int(limit * len(docs)) if 0 < limit < 1 else int(limit)
            docs = docs[: max(0, count)]
        max_new_tokens = int(task.config.generation_kwargs.get("max_gen_toks", 128))
        metric_items: dict[str, list[Any]] = defaultdict(list)
        predictions = []
        for index, doc in enumerate(tqdm(docs, desc=f"PALU LongBench {task_name}")):
            raw_prompt = task.doc_to_text(doc)
            prompt = middle_truncate_prompt(tokenizer, raw_prompt, max_length)
            prompt = apply_model_chat_template(
                tokenizer, prompt, model_family=model_family, task_name=task_name
            )
            prediction = _generate(
                model,
                tokenizer,
                prompt,
                task_name=task_name,
                max_new_tokens=max_new_tokens,
                input_device=input_device,
            )
            sample_metrics = task.process_results(doc, [prediction])
            for metric, value in sample_metrics.items():
                metric_items[metric].append(value)
            predictions.append(
                {
                    "index": index,
                    "prediction": prediction,
                    "answers": doc.get("answers"),
                    "length": doc.get("length"),
                    "prompt_tokens_before_truncation": len(
                        tokenizer(raw_prompt, truncation=False).input_ids
                    ),
                }
            )
        aggregations = task.aggregation()
        task_results: dict[str, float] = {}
        for metric, values in metric_items.items():
            score = float(aggregations[metric](values))
            task_results[f"{metric},none"] = score
            if all(isinstance(value, int | float | np.number) for value in values):
                task_results[f"{metric}_stderr,none"] = _standard_error(
                    [float(value) for value in values]
                )
        results[task_name] = task_results
        if output_path is not None:
            output_path.mkdir(parents=True, exist_ok=True)
            prediction_file = output_path / f"predictions_{task_name}.jsonl"
            with prediction_file.open("w") as handle:
                for prediction in predictions:
                    handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    return results
