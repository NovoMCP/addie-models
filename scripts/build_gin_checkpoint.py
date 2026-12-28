#!/usr/bin/env python3
"""Rebuild the dgllife GIN checkpoint from its MIT-licensed upstream.

`load_pretrained('gin_supervised_masking')` fetches its weights from
data.dgl.ai, a host that no longer resolves. The weights themselves are not
lost: dgllife repackaged them from snap-stanford/pretrain-gnns (Hu et al.,
"Strategies for Pre-training Graph Neural Networks", ICLR 2020), which is
MIT-licensed and still publishes the checkpoints in-repo.

This script takes that upstream file, renames its keys to the ones dgllife's
GIN declares, and proves the result by loading it into that model with
strict=True. A wrong mapping cannot load strictly, so the check is the proof:
there is no separate checksum to trust, and none is published upstream.

    python scripts/build_gin_checkpoint.py --out gin_supervised_masking.pth

Writing it to a local path is not enough to make the running service use it.
dgl's download() defaults to overwrite=True and dgllife does not override it,
so a pre-placed file is re-downloaded and the dead host is contacted anyway.
Serve this file from a mirror and point DGL_REPO at it instead; see README.
"""
import argparse
import hashlib
import sys
import urllib.request

import torch

# snap-stanford/pretrain-gnns, chem/model_gin/supervised_masking.pth, pinned to
# the commit that holds it. 7,452,448 bytes.
UPSTREAM_COMMIT = "6e69a06692b6870fbb381f336131314a42a0e983"
UPSTREAM_URL = (
    "https://raw.githubusercontent.com/snap-stanford/pretrain-gnns/"
    f"{UPSTREAM_COMMIT}/chem/model_gin/supervised_masking.pth"
)
UPSTREAM_SHA256 = "375cd40af9f21d2a92ed1acbdea9efad14254c36703bb0e3a7e433e09e624ce1"

# dgllife builds this checkpoint's model as
#   GIN(num_node_emb_list=[120, 3], num_edge_emb_list=[6, 3],
#       num_layers=5, emb_dim=300, JK='last', dropout=0.5)
# (model/pretrain/property_prediction.py), so the shapes below are fixed.
NUM_LAYERS = 5
EMB_DIM = 300


def rename(key):
    """Map an upstream parameter name to the one dgllife's GIN declares.

    Upstream calls the embeddings x_embedding1/2 and keeps the batch norms in a
    list beside the layers; dgllife calls them node_embeddings and puts each
    batch norm inside its own layer as .bn. Nothing else differs.
    """
    if key.startswith("x_embedding"):
        index = int(key[len("x_embedding")]) - 1
        return f"node_embeddings.{index}.{key.split('.', 1)[1]}"
    if key.startswith("batch_norms."):
        layer, rest = key[len("batch_norms."):].split(".", 1)
        return f"gnn_layers.{layer}.bn.{rest}"
    if key.startswith("gnns."):
        layer, rest = key[len("gnns."):].split(".", 1)
        if rest.startswith("edge_embedding"):
            index = int(rest[len("edge_embedding")]) - 1
            return f"gnn_layers.{layer}.edge_embeddings.{index}.{rest.split('.', 1)[1]}"
        return f"gnn_layers.{layer}.{rest}"
    raise SystemExit(f"Unrecognised upstream key: {key}")


def expected_shapes():
    """Every tensor dgllife's GIN expects, and its shape.

    Derived from the constructor arguments above rather than from any
    checkpoint, so a file that disagrees is caught before the model is built.
    """
    shapes = {
        "node_embeddings.0.weight": (120, EMB_DIM),
        "node_embeddings.1.weight": (3, EMB_DIM),
    }
    for layer in range(NUM_LAYERS):
        shapes[f"gnn_layers.{layer}.mlp.0.weight"] = (2 * EMB_DIM, EMB_DIM)
        shapes[f"gnn_layers.{layer}.mlp.0.bias"] = (2 * EMB_DIM,)
        shapes[f"gnn_layers.{layer}.mlp.2.weight"] = (EMB_DIM, 2 * EMB_DIM)
        shapes[f"gnn_layers.{layer}.mlp.2.bias"] = (EMB_DIM,)
        shapes[f"gnn_layers.{layer}.edge_embeddings.0.weight"] = (6, EMB_DIM)
        shapes[f"gnn_layers.{layer}.edge_embeddings.1.weight"] = (3, EMB_DIM)
        for name in ("weight", "bias", "running_mean", "running_var"):
            shapes[f"gnn_layers.{layer}.bn.{name}"] = (EMB_DIM,)
        shapes[f"gnn_layers.{layer}.bn.num_batches_tracked"] = ()
    return shapes


def fetch(url, destination):
    print(f"fetching {url}")
    with urllib.request.urlopen(url, timeout=120) as response, open(destination, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    return destination


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_upstream(path):
    """Load the upstream file, after checking it is the one that was pinned.

    It predates torch's zipfile format, so weights_only=True cannot read it.
    The hash is what licenses this load, not a flag: an unpinned file is
    refused rather than unpickled.
    """
    found = digest(path)
    if found != UPSTREAM_SHA256:
        raise SystemExit(
            f"Refusing to load {path}\n"
            f"  sha256   {found}\n"
            f"  expected {UPSTREAM_SHA256}\n"
            "This is not the pinned upstream checkpoint."
        )
    print(f"  sha256 matches the pin ({UPSTREAM_SHA256[:16]}...)")
    return torch.load(path, map_location="cpu", weights_only=False)


def convert(upstream):
    converted, expected = {}, expected_shapes()
    for key, tensor in upstream.items():
        if not torch.is_tensor(tensor):
            raise SystemExit(f"Not a tensor: {key}")
        converted[rename(key)] = tensor

    missing = sorted(set(expected) - set(converted))
    extra = sorted(set(converted) - set(expected))
    if missing or extra:
        raise SystemExit(
            f"Mapping does not account for the model's parameters.\n"
            f"  missing: {missing}\n  unexpected: {extra}"
        )
    for key, shape in expected.items():
        if tuple(converted[key].shape) != shape:
            raise SystemExit(
                f"{key}: shape {tuple(converted[key].shape)}, expected {shape}"
            )
    print(f"  {len(converted)} tensors renamed, every name and shape as declared")
    return converted


def check_against_model(state_dict):
    """Load into dgllife's own GIN with strict=True. This is the proof."""
    from dgllife.model import GIN

    model = GIN(
        num_node_emb_list=[120, 3],
        num_edge_emb_list=[6, 3],
        num_layers=NUM_LAYERS,
        emb_dim=EMB_DIM,
        JK="last",
        dropout=0.5,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print("  loaded into dgllife's GIN with strict=True")

    # A forward pass on a real molecule, so the check covers more than shapes.
    from dgllife.utils import (
        PretrainAtomFeaturizer,
        PretrainBondFeaturizer,
        mol_to_bigraph,
    )
    from rdkit import Chem

    graph = mol_to_bigraph(
        Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"),  # aspirin
        node_featurizer=PretrainAtomFeaturizer(),
        edge_featurizer=PretrainBondFeaturizer(),
        add_self_loop=True,
    )
    with torch.no_grad():
        out = model(
            graph,
            [graph.ndata[k] for k in ("atomic_number", "chirality_type")],
            [graph.edata[k] for k in ("bond_type", "bond_direction_type")],
        )
    if out.shape[1] != EMB_DIM:
        raise SystemExit(f"Forward pass gave width {out.shape[1]}, expected {EMB_DIM}")
    if not torch.isfinite(out).all():
        raise SystemExit("Forward pass produced non-finite values")
    if float(out.abs().max()) == 0.0:
        raise SystemExit("Forward pass produced all zeros")
    print(f"  forward pass on aspirin: {tuple(out.shape)}, finite, non-zero")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="local upstream .pth; downloaded if omitted")
    parser.add_argument("--out", default="gin_supervised_masking.pth")
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="only rename and check shapes, for environments without dgllife",
    )
    args = parser.parse_args()

    source = args.source or fetch(UPSTREAM_URL, "upstream_supervised_masking.pth")
    print(f"upstream {source}")
    upstream = load_upstream(source)
    print(f"  {len(upstream)} tensors")

    print("converting")
    state_dict = convert(upstream)

    if args.skip_model:
        print("  skipping the strict load (--skip-model)")
    else:
        print("checking against dgllife")
        check_against_model(state_dict)

    torch.save({"model_state_dict": state_dict}, args.out)
    print(f"\nwrote {args.out}\n  sha256 {digest(args.out)}")
    print(
        "Serve this as dgllife/pre_trained/gin_supervised_masking.pth under a\n"
        "mirror root and set DGL_REPO to that root."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
