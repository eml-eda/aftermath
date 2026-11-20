"""Small synthetic checks suitable for either Blackwell workstation or B200."""

from __future__ import annotations

from pathlib import Path

import torch

from palu_vllm.benchmark import atomic_json
from palu_vllm.benchmark import software_hardware
from palu_vllm.validation import error_metrics


@torch.inference_mode()
def diagnose(output: Path) -> dict:
    from palu_vllm import kernels
    from palu_vllm import reference

    report = {"status": "running", "environment": software_hardware(), "cases": []}
    atomic_json(output, report)
    try:
        for dtype in (torch.float16, torch.bfloat16):
            for norm in (False, True):
                for query_len, context in ((1, 33), (17, 47), (1, 16385)):
                    torch.manual_seed(1373)
                    dim, rank_k, rank_v = 64, 40, 56
                    pages = (context + 15) // 16
                    permutation = torch.randperm(pages, device="cuda")
                    table = permutation.view(1, -1).int()
                    cache = torch.zeros(
                        pages, 1, 16, 2 * rank_k + rank_v, device="cuda", dtype=dtype
                    )
                    times = torch.arange(context, device="cuda")
                    slots = permutation[times // 16] * 16 + times % 16
                    keys = torch.randn(context, 2, rank_k, device="cuda", dtype=dtype) * 0.1
                    values = torch.randn(context, 1, rank_v, device="cuda", dtype=dtype)
                    kernels.write_cache(cache, keys, values, slots)
                    up = torch.randn(2, 128, rank_k, device="cuda", dtype=dtype) * 0.1
                    bias = torch.randn(2, 128, device="cuda", dtype=dtype) * 0.01
                    query = torch.randn(query_len, 8, dim, device="cuda", dtype=dtype)
                    freq = 1 / (10000 ** (torch.arange(0, dim, 2, device="cuda").float() / dim))
                    starts = torch.tensor([0, query_len], device="cuda", dtype=torch.int32)
                    lengths = torch.tensor([context], device="cuda", dtype=torch.int32)
                    options = dict(
                        kv_heads=4,
                        groups_v=1,
                        rank_v=rank_v,
                        bias=bias,
                        norm_weight=torch.ones(dim, device="cuda", dtype=dtype) if norm else None,
                    )
                    expected = reference.paged_attention(
                        query, cache, table, starts, lengths, up, freq, **options
                    )
                    actual = kernels.paged_attention(
                        query,
                        cache,
                        table,
                        starts,
                        lengths,
                        up,
                        freq,
                        max_query_len=query_len,
                        **options,
                    )
                    metrics = error_metrics(actual.flatten(1), expected.flatten(1))
                    # Test capture/replay using the same stable paged metadata.
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graphed = kernels.paged_attention(
                            query,
                            cache,
                            table,
                            starts,
                            lengths,
                            up,
                            freq,
                            max_query_len=query_len,
                            **options,
                        )
                    graph.replay()
                    torch.cuda.synchronize()
                    graph_error = error_metrics(graphed.flatten(1), actual.flatten(1))
                    report["cases"].append(
                        {
                            "dtype": str(dtype),
                            "k_norm": norm,
                            "query_length": query_len,
                            "context_length": context,
                            **metrics,
                            "graph_error": graph_error,
                        }
                    )
                    if (
                        not metrics["finite"]
                        or metrics["maximum_relative_l2"] > 1e-2
                        or graph_error["maximum_relative_l2"] > 1e-5
                    ):
                        raise RuntimeError("Synthetic paged attention correctness check failed")
        report["status"] = "passed"
        atomic_json(output, report)
        return report
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        atomic_json(output, report)
        raise
