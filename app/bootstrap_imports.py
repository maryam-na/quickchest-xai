from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _module_origin_candidates(mod: ModuleType) -> list[str]:
    origins: list[str] = []
    mod_file = getattr(mod, "__file__", None)
    if mod_file:
        origins.append(str(mod_file))
    mod_path = getattr(mod, "__path__", None)
    if mod_path is not None:
        origins.extend([str(p) for p in mod_path])
    return origins


def _is_module_from_dir(mod: ModuleType, root_dir: Path) -> bool:
    root_str = str(root_dir.resolve())
    for candidate in _module_origin_candidates(mod):
        try:
            if str(Path(candidate).resolve()).startswith(root_str):
                return True
        except Exception:
            continue
    return False


def ensure_project_root_and_src(project_root: Path) -> None:
    """
    Ensure this repository root is import-priority and bind `src` to local package.

    This avoids collisions with third-party packages also named `src`.
    """
    root = Path(project_root).resolve()
    root_str = str(root)

    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)

    src_dir = root / "src"
    src_init = src_dir / "__init__.py"
    if not src_dir.exists():
        return

    existing_src = sys.modules.get("src")
    if existing_src is not None and not _is_module_from_dir(existing_src, src_dir):
        for mod_name in list(sys.modules.keys()):
            if mod_name == "src" or mod_name.startswith("src."):
                del sys.modules[mod_name]

    existing_src = sys.modules.get("src")
    if existing_src is not None and _is_module_from_dir(existing_src, src_dir):
        return

    spec = importlib.util.spec_from_file_location(
        "src",
        str(src_init if src_init.exists() else src_dir),
        submodule_search_locations=[str(src_dir)],
    )
    if spec is None:
        return

    module = importlib.util.module_from_spec(spec)
    sys.modules["src"] = module
    if spec.loader is not None and src_init.exists():
        spec.loader.exec_module(module)
