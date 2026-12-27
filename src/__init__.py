"""GoodMind application package."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType as _ModuleType

_COMPAT_MODULES = {
    "workspace_state": "workspace.state",
    "workspace_runtime": "workspace.runtime",
    "workspace_reducer": "workspace.reducer",
    "workspace_patches": "workspace.patches",
    "workspace_prompts": "workspace.prompts",
    "blackboard": "workspace.blackboard",
}


class _LazyCompatModule(_ModuleType):
    def __init__(self, old_name: str, new_name: str) -> None:
        super().__init__(old_name)
        self.__dict__["_new_name"] = new_name

    def _load(self) -> _ModuleType:
        module = importlib.import_module(f".{self.__dict__['_new_name']}", __name__)
        sys.modules[self.__name__] = module
        return module

    def __getattr__(self, name: str) -> object:
        return getattr(self._load(), name)


for _old_name, _new_name in _COMPAT_MODULES.items():
    _full_name = f"{__name__}.{_old_name}"
    sys.modules.setdefault(_full_name, _LazyCompatModule(_full_name, _new_name))


def __getattr__(name: str) -> object:
    if name in _COMPAT_MODULES:
        return importlib.import_module(f".{_COMPAT_MODULES[name]}", __name__)
    raise AttributeError(name)


del _old_name, _new_name, _full_name
