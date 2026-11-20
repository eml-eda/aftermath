"""Budget-matched Phi head grouping and independent development/update corpora."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from aftermath_kv.artifacts import sha256_file
from aftermath_kv.data.calibration import load_wikitext_dataset
from aftermath_kv.research.common import _save, development_gate
from aftermath_kv.research.phi_preservation import MODEL, REVISION

TOPICS = {
    "arithmetic": (
        "A workshop packs 17 screws into each of 24 boxes. How many screws are packed?",
        "A cyclist covers 84 kilometres in three and a half hours. Find the average speed.",
        "A jacket priced at 75 units is discounted by 12 percent. Calculate its new price.",
        "Solve 5x - 9 = 36, showing the essential steps.",
        "A tank is three fifths full and holds 450 litres at that level. Find its capacity.",
        "Two fair coins are tossed. What is the probability of exactly one head?",
        "Find the area of a triangle with base 13 centimetres and height 8 centimetres.",
        "A recipe for six people needs 420 grams of rice. How much is needed for ten people?",
    ),
    "logic": (
        "Every blue token is square. Some square tokens are wooden. Must a blue token be wooden? Explain.",
        "If a switch is on, a lamp lights. The lamp is dark. What follows if the rule has no exceptions?",
        "Nora is older than Ivo, and Ivo is older than Mei. Who is youngest?",
        "A sealed box is labelled 'red or green'. Can we conclude it contains a red object?",
        "Explain the difference between a necessary condition and a sufficient condition with an example.",
        "Three rooms each have two doors. Does this information determine the number of exterior doors?",
        "A report says all observed swans were white. Does that establish that every swan is white?",
        "If exactly one of statements A and B is true, and A is false, what can be said about B?",
    ),
    "science": (
        "Why does water evaporate from a wet cloth even below its boiling temperature?",
        "Explain the difference between mass and weight without using equations.",
        "What roles do roots and leaves play in a plant obtaining water and energy?",
        "Why does a metal spoon often feel colder than a wooden spoon in the same room?",
        "Explain why an electrical circuit needs a complete path for a steady current.",
        "Distinguish a chemical change from a physical change using two household examples.",
        "What is the relationship between a cell, a chromosome and DNA?",
        "Explain why the Moon can be visible during daytime.",
    ),
    "knowledge": (
        "Distinguish latitude from longitude and explain what the equator represents.",
        "What is the difference between a primary historical source and a secondary source?",
        "Explain how a dictionary and an encyclopedia serve different purposes.",
        "Why do maps usually include a scale and a legend?",
        "Compare the roles of a conductor and a composer in orchestral music.",
        "Explain the difference between a renewable resource and a nonrenewable resource.",
        "What distinguishes a fictional narrator from the author of a novel?",
        "Explain how a hypothesis differs from a scientific observation.",
    ),
    "language": (
        "Rewrite 'The team have finished its report' with consistent agreement.",
        "Rewrite 'Because the road was closed. We walked home.' as one grammatical sentence.",
        "Explain the ambiguity in 'I saw the person with the telescope' and give two interpretations.",
        "Convert 'The gardener planted the trees' into the passive voice without changing the tense.",
        "Summarize: A school opened its library earlier. Attendance rose, but staffing costs also increased.",
        "Rewrite 'Give me the file now' as a polite professional request.",
        "Explain the difference in meaning between 'few volunteers' and 'a few volunteers'.",
        "Identify the pronoun's likely referent: Lena thanked Rosa because Rosa had repaired the bicycle.",
    ),
    "structured": (
        "Return a JSON object with keys name and count for a basket called Orchard containing seven pears.",
        "Sort these words alphabetically and return a comma-separated list: cedar, amber, birch.",
        "Extract the location and time: The pottery lesson starts in Room C at 16:45.",
        "Put these steps in order: serve the soup, heat the ingredients, chop the vegetables.",
        "Classify 'The replacement part broke immediately' as positive, neutral or negative. Give one word.",
        "Write three bullet points, each naming a different geometric shape. Do not add an introduction.",
        "Return only the uppercase initials of these words: quiet river garden.",
        "Context: The silver badge is in the upper drawer; invoices are below. Where is the badge?",
    ),
    "code": (
        "What does a Python loop over range(3, 7) print if its body prints the loop variable?",
        "Explain the difference between a list and a set in Python, including duplicate elements.",
        "Write a short Python function that returns the larger of two numbers without sorting.",
        "Why can modifying a list while iterating over it cause surprising results?",
        "Explain the difference between assigning a list to another variable and copying the list.",
        "A nested loop visits nine rows and six columns per row. How many cells are visited?",
        "Describe how to check whether a string is a palindrome, ignoring spaces and case.",
        "Explain an off-by-one error using a small array-index example.",
    ),
    "reasoning": (
        "A museum is busiest at midday. Suggest a quieter visiting plan and explain the assumption.",
        "A study finds people carrying umbrellas are more often wet. Explain why this does not show umbrellas cause wetness.",
        "Two thermometers disagree. Suggest a controlled way to investigate without assuming either is correct.",
        "A bus arrives every 15 minutes, starting at 08:10. List the next three arrivals after 08:10.",
        "Explain why testing a program on one successful example is insufficient to establish correctness.",
        "A delivery is delayed, but the reason is unknown. Write a short message that states facts without inventing a cause.",
        "Compare using the mean and the median to describe a set containing one unusually large value.",
        "A machine stops working after several changes. Describe how changing one factor at a time helps diagnosis.",
    ),
}


def development_prompts() -> list[dict[str, str]]:
    return [{"group": f"instruction_{topic}", "prompt": prompt + suffix}
            for topic, prompts in TOPICS.items() for prompt in prompts
            for suffix in (" Answer briefly.", " Give a concise answer and explain the key point where appropriate.")]


def grouping_profile(source: dict, group_size: int) -> dict:
    if group_size not in {1, 2, 5}:
        raise ValueError("This controlled study supports head groups 1, 2 and 5")
    num_groups, group_dim = 10 // group_size, group_size * 128
    layers = source["layers"]
    budget = sum(sum(layer[kind]) for layer in layers for kind in ("k", "v"))
    total, remainder = divmod(budget, num_groups)
    if remainder:
        raise ValueError("Exact cache budget is not representable by shared group ranks")
    raw = [sum(layer[kind]) / num_groups for layer in layers for kind in ("k", "v")]
    ranks = [min(group_dim, max(1, math.floor(rank))) for rank in raw]
    while sum(ranks) < total:
        index = max((i for i, rank in enumerate(ranks) if rank < group_dim), key=lambda i: (raw[i] - ranks[i], -i))
        ranks[index] += 1
    while sum(ranks) > total:
        index = min((i for i, rank in enumerate(ranks) if rank > 1), key=lambda i: (raw[i] - ranks[i], i))
        ranks[index] -= 1
    result = copy.deepcopy(source)
    result["head_group_size"], result["rank_block_size"] = group_size, 1
    result["search"] = "matched_fisher_profile_head_grouping"
    result["layers"] = [{"k": [ranks[2*i]] * num_groups, "v": [ranks[2*i+1]] * num_groups}
                        for i in range(len(layers))]
    actual = sum(sum(layer[kind]) for layer in result["layers"] for kind in ("k", "v"))
    if actual != budget:
        raise AssertionError("Grouping changed cache storage")
    result["actual_ratio"] = actual / (len(layers) * 2 * 10 * 128)
    result["grouping_audit"] = {"cache_dimensions": actual, "rounding": "nearest profile with exact global budget",
                                "maximum_pathway_channel_rounding": max(abs(rank - target) * num_groups
                                    for rank, target in zip(ranks, raw, strict=True)),
                                "uses_benchmark_labels": False}
    return result


def macro_scores(scores: dict) -> dict:
    groups = [value for name, value in scores.items() if name.startswith("instruction_")]
    if len(groups) != len(TOPICS):
        raise ValueError("Expanded development requires all eight instruction categories")
    return {"wiki_validation": scores["wiki_validation"], "instruction_continuations": {
        key: sum(group[key] for group in groups) / len(groups) for key in ("kl", "nll", "top1_agreement")}}


def expanded_gate(candidate: dict, control: dict) -> tuple[bool, float]:
    accepted, score = development_gate(macro_scores(candidate), macro_scores(control))
    worst = max(candidate[name]["kl"] / max(control[name]["kl"], 1e-8)
                for name in control if name.startswith("instruction_"))
    return accepted and worst <= 1.15, score


def prepare_tokens(args: argparse.Namespace) -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=args.cache_dir, use_fast=False)
    dataset = load_wikitext_dataset("wikitext-2-raw-v1", split="train",
                                   cache_dir=str(Path(args.cache_dir).parent / "datasets"))
    ids = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt").input_ids[0]
    rng = random.Random(args.seed + 10000)
    starts = [rng.randint(0, len(ids) - args.sequence_length - 1) for _ in range(args.samples)]
    wiki = torch.stack([ids[start:start + args.sequence_length] for start in starts])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wiki_path = args.output_dir / "wiki.pt"
    if wiki_path.is_file():
        if not torch.equal(torch.load(wiki_path, weights_only=True), wiki):
            raise ValueError("Existing Wiki token cache differs from the fixed seed/budget")
    else:
        torch.save(wiki, wiki_path)
    if args.mixture:
        c4 = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
                          split="train", cache_dir=str(Path(args.cache_dir).parent / "datasets"))
        count = args.samples // 2
        rows, origins = [], []
        for _ in range(count):
            while True:
                index = rng.randrange(len(c4))
                tokens = tokenizer(c4[index]["text"], return_tensors="pt").input_ids[0]
                if len(tokens) > args.sequence_length:
                    break
            start = rng.randint(0, len(tokens) - args.sequence_length - 1)
            rows.append(tokens[start:start + args.sequence_length])
            origins.append({"document": index, "start": start})
        mixed = torch.cat((wiki[:args.samples-count], torch.stack(rows)))
        order = torch.randperm(args.samples, generator=torch.Generator().manual_seed(args.seed + 20000))
        torch.save(mixed[order], args.output_dir / "wiki_c4.pt")
        _save(args.output_dir / "mixture_sources.json", {"c4_split": "train", "c4_fingerprint": c4._fingerprint,
              "origins": origins, "permutation": order.tolist(), "c4_samples": count})
    _save(args.output_dir / "tokens_manifest.json", {"model": MODEL, "revision": REVISION,
          "seed": args.seed, "samples": args.samples, "length": args.sequence_length,
          "wiki_split": "train", "wiki_fingerprint": dataset._fingerprint, "wiki_starts": starts,
          "wiki_sha256": sha256_file(args.output_dir / "wiki.pt"),
          "mixture_sha256": sha256_file(args.output_dir / "wiki_c4.pt") if args.mixture else None})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", default=str(Path.home() / ".cache/huggingface/hub"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--mixture", action="store_true")
    parser.add_argument("--write-prompts", action="store_true")
    args = parser.parse_args()
    if args.write_prompts:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "prompts.json").write_text(json.dumps(development_prompts(), indent=2) + "\n")
    else:
        prepare_tokens(args)


if __name__ == "__main__":
    main()
