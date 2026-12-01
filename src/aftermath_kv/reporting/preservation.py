"""Validate and summarize complete local-preservation diagnostics; no rendering."""
import json
import math
from pathlib import Path

METRICS = ("attention_relative_frobenius", "decoder_relative_frobenius", "decoder_cosine")
ORDER = ("palu", "recalkv", "aftermath")

def read_results(source: Path) -> tuple[dict, list[dict]]:
    report = json.loads(source.read_text())
    if report["status"] != "succeeded":
        raise ValueError("Do not report incomplete diagnostics")
    protocol, rows = report["protocol"], report["rows"]
    indexed = {}
    for row in rows:
        key = row["method"], row["layer"]
        if key in indexed or row["method"] not in ORDER:
            raise ValueError("Duplicate layer or unknown method")
        if row["samples"] != protocol["nsamples"] or row["tokens"] != protocol["nsamples"] * protocol["seqlen"]:
            raise ValueError("Not all declared samples were measured")
        for metric in METRICS:
            value = row[metric]
            if not math.isfinite(value) or (metric != "decoder_cosine" and value < 0):
                raise ValueError("Invalid layer metric")
        if not -1.000001 <= row["decoder_cosine"] <= 1.000001:
            raise ValueError("Invalid cosine similarity")
        indexed[key] = row
    methods = {row["method"] for row in rows}
    if not {"palu", "aftermath"} <= methods:
        raise ValueError("The paired PALU/AfterMath control is required")
    for method in methods:
        if {row["layer"] for row in rows if row["method"] == method} != set(range(protocol["num_layers"])):
            raise ValueError("Incomplete layer coverage")
    return protocol, rows


def report(source: Path) -> None:
    from aftermath_kv.reporting.paper import _csv

    protocol, rows = read_results(source)
    summary = [{"method": method, "layers": protocol["num_layers"],
                **{metric: sum(row[metric] for row in rows if row["method"] == method)
                   / protocol["num_layers"] for metric in METRICS}}
               for method in ORDER if any(row["method"] == method for row in rows)]
    _csv(source.parent / "per_layer.csv", rows, list(rows[0]))
    _csv(source.parent / "summary.csv", summary, list(summary[0]))
