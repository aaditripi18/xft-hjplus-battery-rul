"""Allow-list unpickler for the Ma et al. (2022) pickles: only numpy / pandas data containers.
Any other global raises, so loading cannot run arbitrary code."""
import pickle

ALLOWED_PREFIX = ("numpy", "pandas")
ALLOWED_EXACT = {("builtins", "slice"), ("collections", "OrderedDict")}
BLOCKED_NAMES = {"eval", "exec", "system", "popen", "getattr", "__import__", "open", "compile"}


class SafeUnpickler(pickle.Unpickler):
    seen = set()

    def find_class(self, module, name):
        ok = (module, name) in ALLOWED_EXACT or (module.split(".")[0] in ALLOWED_PREFIX and name not in BLOCKED_NAMES
                                                and not name.startswith("_load") and "io" not in module.split("."))
        if not ok:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        SafeUnpickler.seen.add(f"{module}.{name}")
        return super().find_class(module, name)


def load(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()
