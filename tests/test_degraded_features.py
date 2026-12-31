"""A degraded feature vector is reported and is not cached (issue #11).

Runs inside the service image, where rdkit, torch and dgllife are present.
It does not load the GIN checkpoint: the point here is what happens around the
embedding, so the transformer is stubbed and the failure is induced.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

from tdc_sota_integration import MolecularFeaturizer

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
FULL_WIDTH = 2874
failures = []


def check(name, condition, detail=""):
    print(f"  {'ok  ' if condition else 'FAIL'} {name}{': ' + detail if detail else ''}")
    if not condition:
        failures.append(name)


def test_failure_is_reported_and_not_cached():
    """A failing embedding: zeros, width held, note raised, cache untouched."""
    import dgllife.utils as dgl_utils

    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        f = MolecularFeaturizer(use_gin=True, cache_dir=str(cache))
        f._gin_transformer = object()  # skip the checkpoint load entirely

        original = dgl_utils.mol_to_bigraph
        dgl_utils.mol_to_bigraph = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("induced featurisation failure")
        )
        try:
            notes = []
            vec = f.featurize(ASPIRIN, notes=notes)
        finally:
            dgl_utils.mol_to_bigraph = original

        check("vector is returned", vec is not None)
        check("width is held at 2874", vec is not None and vec.shape == (FULL_WIDTH,),
              str(None if vec is None else vec.shape))
        check("the GIN block is the zeros that held it", vec is not None
              and not vec[-300:].any())
        check("the failure is reported to the caller", notes == ["gin"], repr(notes))
        written = list(cache.glob("*.npy"))
        check("nothing was written to the cache", written == [],
              f"{len(written)} file(s)")


def test_a_good_vector_is_still_cached():
    """The control: without a failure, caching behaves as before."""
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        f = MolecularFeaturizer(use_gin=True, cache_dir=str(cache))
        f._gin_embedding = lambda smiles, notes=None: np.full(300, 0.5, dtype=np.float32)

        notes = []
        vec = f.featurize(ASPIRIN, notes=notes)

        check("width is 2874", vec is not None and vec.shape == (FULL_WIDTH,))
        check("no failure reported", notes == [], repr(notes))
        written = list(cache.glob("*.npy"))
        check("the vector was cached", len(written) == 1, f"{len(written)} file(s)")
        if written:
            check("the cached copy is the vector returned",
                  np.array_equal(np.load(written[0]), vec))


if __name__ == "__main__":
    print("a failing GIN embedding:")
    test_failure_is_reported_and_not_cached()
    print("a working GIN embedding (control):")
    test_a_good_vector_is_still_cached()
    if failures:
        print(f"\n{len(failures)} check(s) failed: {', '.join(failures)}")
        sys.exit(1)
    print("\nall checks passed")
