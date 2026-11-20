"""Public method names, separate from immutable historical artifact identifiers."""

METHOD_NAME = "AfterMath"


def legacy_method_id(method: str) -> str:
    """Accept the public spelling without changing stored experiment paths."""
    return "palu_plus_plus" if method == "aftermath" else method
