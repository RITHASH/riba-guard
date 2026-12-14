"""Windows compatibility shims for robosuite 1.4.x and LIBERO on native Windows."""

from __future__ import annotations

import ctypes
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Any

_APPLIED = False


def _ensure_libero_config() -> None:
    """Create default ~/.libero/config.yaml if absent so importing libero never prompts via input()."""
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero")))
    config_file = config_dir / "config.yaml"
    if config_file.exists():
        return

    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        return

    libero_pkg_root = Path(next(iter(spec.submodule_search_locations)))
    benchmark_root = libero_pkg_root / "libero"
    if not benchmark_root.exists():
        return

    import yaml

    config_dir.mkdir(parents=True, exist_ok=True)
    default_cfg = {
        "benchmark_root": str(benchmark_root),
        "bddl_files": str(benchmark_root / "bddl_files"),
        "init_states": str(benchmark_root / "init_files"),
        "datasets": str(libero_pkg_root / "datasets"),
        "assets": str(benchmark_root / "assets"),
    }
    config_file.write_text(yaml.safe_dump(default_cfg), encoding="utf-8")


def _patch_windll() -> None:
    """Redirect robosuite/utils/mujoco.dll WinDLL lookups to the installed mujoco package DLL."""
    if os.name != "nt":
        return

    orig_windll = ctypes.WinDLL
    if getattr(orig_windll, "_win_robosuite_compat", False):
        return

    import mujoco

    actual_mujoco_dll = str(Path(mujoco.__file__).resolve().parent / "mujoco.dll")

    class _CompatWinDLL(orig_windll):  # type: ignore[misc, valid-type]
        _win_robosuite_compat = True

        def __init__(self, name: Any, *args: Any, **kwargs: Any) -> None:
            if isinstance(name, (str, os.PathLike)):
                norm = os.fspath(name).replace("\\", "/").lower()
                if norm.endswith("robosuite/utils/mujoco.dll") and not os.path.exists(name):
                    name = actual_mujoco_dll
            super().__init__(name, *args, **kwargs)

    ctypes.WinDLL = _CompatWinDLL  # type: ignore[misc]


def _configure_macros_module(mod: Any) -> None:
    mod.MUJOCO_GPU_RENDERING = False
    mod.FILE_LOGGING_LEVEL = None


class _MacrosLoaderWrapper(importlib.abc.Loader):
    def __init__(self, wrapped: importlib.abc.Loader) -> None:
        self._wrapped = wrapped

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        create = getattr(self._wrapped, "create_module", None)
        return create(spec) if create is not None else None

    def exec_module(self, module: Any) -> None:
        self._wrapped.exec_module(module)
        _configure_macros_module(module)


class _RobosuiteMacrosFinder(importlib.abc.MetaPathFinder):
    """Intercepts robosuite.macros import before robosuite.__init__ configures logging/GL."""

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != "robosuite.macros" or self._in_find:
            return None
        self._in_find = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._in_find = False
        if spec is not None and spec.loader is not None and not isinstance(spec.loader, _MacrosLoaderWrapper):
            spec.loader = _MacrosLoaderWrapper(spec.loader)
        return spec


def _patch_tmp_file_handler() -> None:
    """Guard against /tmp/robosuite.log FileHandler failures if robosuite logging runs on Windows."""
    if os.name != "nt":
        return
    orig_fh = logging.FileHandler
    if getattr(orig_fh, "_win_robosuite_compat", False):
        return

    class _CompatFileHandler(orig_fh):  # type: ignore[misc, valid-type]
        _win_robosuite_compat = True

        def __new__(cls, filename: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(filename, (str, os.PathLike)):
                norm = os.fspath(filename).replace("\\", "/")
                if norm == "/tmp/robosuite.log" and not os.path.exists("/tmp"):
                    return logging.NullHandler()
            return super().__new__(cls)

    logging.FileHandler = _CompatFileHandler  # type: ignore[misc]


def apply() -> None:
    """Apply all Windows robosuite/LIBERO compatibility shims idempotently."""
    global _APPLIED
    if _APPLIED:
        return
    if os.name != "nt":
        _APPLIED = True
        return

    _patch_windll()
    _patch_tmp_file_handler()

    if "robosuite.macros" in sys.modules:
        _configure_macros_module(sys.modules["robosuite.macros"])
    elif not any(isinstance(f, _RobosuiteMacrosFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _RobosuiteMacrosFinder())

    _ensure_libero_config()
    _APPLIED = True
