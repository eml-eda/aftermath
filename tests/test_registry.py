import pytest

from aftermath_kv import methods as _methods  # noqa: F401
from aftermath_kv.registry import MethodSpec, get_method, list_methods, register_method


def test_builtin_methods_and_capabilities():
    methods = {method.method_id: method for method in list_methods()}

    assert set(methods) == {"baseline", "eigen", "matryoshka_kv", "palu", "recalkv", "learned_qr"}
    assert methods["baseline"].capabilities == ("evaluate",)
    assert set(methods["eigen"].capabilities) == {"fit", "build", "evaluate"}
    assert set(methods["learned_qr"].capabilities) == {"fit", "select", "build", "evaluate"}
    assert set(methods["palu"].capabilities) == {"fit", "select", "build", "evaluate"}
    assert set(methods["recalkv"].capabilities) == {"fit", "select", "build", "evaluate"}
    assert set(methods["matryoshka_kv"].capabilities) == {"fit", "select", "build", "evaluate"}


def test_unknown_method_has_actionable_error():
    with pytest.raises(ValueError, match="Available methods: baseline, eigen, learned_qr, matryoshka_kv, palu, recalkv"):
        get_method("missing")


def test_duplicate_registration_is_rejected():
    with pytest.raises(ValueError, match="already registered"):
        register_method(MethodSpec("baseline", "Duplicate", "", {}))

