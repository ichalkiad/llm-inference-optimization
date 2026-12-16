"""
Installs opt-in runtime patches in the server's processes. Python imports this file at start-up only when its folder is
on PYTHONPATH, which the launcher does only for a profile that sets LLMOPT_XQA_SPLIT.

A patch is installed when its module is first imported, so nothing heavy is loaded here, and the API server and the
engine process are patched the same way. An earlier sitecustomize (the distribution's) still runs.
"""

import importlib.abc
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HOOKS = {}                                        # module name -> function(module)


def _run_the_next_sitecustomize():
    """The sitecustomize this file hides, if any."""
    for folder in sys.path:
        file = os.path.join(folder or ".", "sitecustomize.py")
        if os.path.abspath(folder or ".") != HERE and os.path.isfile(file):
            spec = importlib.util.spec_from_file_location("_next_sitecustomize", file)
            try:
                spec.loader.exec_module(importlib.util.module_from_spec(spec))
            except Exception as error:
                print(f"[llmopt] {file} failed: {error!r}", file=sys.stderr)
            return


class PostImport(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in HOOKS:
            return None
        found = (f.find_spec(name, path, target) for f in sys.meta_path if f is not self and hasattr(f, "find_spec"))
        spec = next((s for s in found if s is not None), None)
        if spec is None or not hasattr(spec.loader, "exec_module"):
            return spec
        original = spec.loader.exec_module

        def exec_module(module):
            original(module)
            try:
                HOOKS[name](module)
            except Exception as error:
                print(f"[llmopt] patch of {name} failed: {error!r}", file=sys.stderr, flush=True)
        spec.loader.exec_module = exec_module     # this loader instance only
        return spec


def _split_attention(module):
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import llmopt_xqa_split
    llmopt_xqa_split.patch_module(module)


_run_the_next_sitecustomize()
if os.environ.get("LLMOPT_XQA_SPLIT", "").strip() not in ("", "off", "0"):
    HOOKS["flashinfer.decode"] = _split_attention
    sys.meta_path.insert(0, PostImport())
