"""Public method display name."""

METHOD_NAME = "AfterMath"


def method_label(method: str) -> str:
    """Human-readable names for tables, without importing visualization tools."""
    return {"aftermath": METHOD_NAME, "palu": "PALU", "recalkv": "ReCalKV",
            "baseline": "Baseline", "eigen": "Eigen", "mlp_qr": "MLP+QR",
            "direct_qr": "DirectQR", "matryoshka_kv": "MatryoshkaKV"}.get(method, method)
