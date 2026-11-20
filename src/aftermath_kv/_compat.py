"""Lazy legacy import aliases without executing modules or registries twice.

Only ``stief_attention`` names are intercepted. The canonical module objects are
shared, including their classes, so old imports and pickled class paths resolve
to the same implementations. ``python -m stief_attention.cli`` also remains valid.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import json
import sys
from importlib.resources import files


class _LegacyLoader(importlib.abc.Loader):
    def __init__(self, canonical: str, spec):
        self.canonical = canonical
        self.spec = spec

    def create_module(self, spec):
        return importlib.import_module(self.canonical)

    def exec_module(self, module):
        # create_module already imported the canonical object exactly once.
        pass

    def get_code(self, fullname):
        # runpy needs code under __main__, not a second import of the CLI.
        return self.spec.loader.get_code(self.canonical)

    def get_source(self, fullname):
        return self.spec.loader.get_source(self.canonical)

    def get_resource_reader(self, fullname):
        reader = getattr(self.spec.loader, "get_resource_reader", None)
        return reader(self.canonical) if reader else None


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        mapping = json.loads(files("aftermath_kv.resources").joinpath("source_modules.json").read_text())
        self.modules = {
            path.removesuffix(".py").replace("/", "."): module.removesuffix(".__init__")
            for path, module in mapping.items() if path.startswith("stief_attention/")
        }

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("stief_attention."):
            return None
        canonical = self.modules.get(fullname, fullname.replace("stief_attention.", "aftermath_kv.", 1))
        spec = importlib.util.find_spec(canonical)
        if spec is None:
            return None
        return importlib.util.spec_from_loader(
            fullname, _LegacyLoader(canonical, spec), origin=spec.origin,
            is_package=spec.submodule_search_locations is not None,
        )


def install_legacy_namespace() -> None:
    """Install lazy aliases only when the legacy namespace is explicitly used."""
    if not any(isinstance(finder, _LegacyFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _LegacyFinder())
    sys.modules["stief_attention"] = importlib.import_module("aftermath_kv")
