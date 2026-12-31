# addie-models

ADMET prediction service for the [NovoMCP](https://github.com/NovoMCP/novomcp) open computational chemistry engine. Serves **31 base ADMET endpoints** plus a **22-model Therapeutics Data Commons (TDC) state-of-the-art overlay** — CYP inhibition/substrate, clearance, hepatotoxicity (DILI), cardiotoxicity (hERG + DICTrank), Ames, Tox21 nuclear-receptor/stress-response panels, permeability, solubility, and more.

Weights are published separately on Hugging Face: **[NovoMCP/addie-models](https://huggingface.co/NovoMCP/addie-models)** (~510 MiB, MIT).

## Quickstart

Build and run from source — the recommended path; no dependency on a prebuilt image. Weights download from Hugging Face on first boot (no cloud credentials):

```bash
docker build -t addie-models .
docker run -p 8025:8025 addie-models
# first boot downloads the weights (~510 MiB), then serves on :8025
```

Or pull the prebuilt image:

```bash
docker run -p 8025:8025 ghcr.io/novomcp/addie-models:latest
```

Or run without Docker:

```bash
pip install -r requirements.txt   # Python 3.11 recommended
python3 main.py
```

Then:

```bash
curl -s http://localhost:8025/health
# {"status":"healthy","models_loaded":31, ...}

curl -s -X POST http://localhost:8025/addie/process \
  -H 'Content-Type: application/json' \
  -d '{"molecules":[{"id":"aspirin","smiles":"CC(=O)Oc1ccccc1C(=O)O"}]}'
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness + `models_loaded` count |
| GET | `/models` | List loaded model endpoints |
| POST | `/addie/process` | Predict ADMET for a batch of molecules (up to 100) |

Every `/addie/process` response carries the provenance of the weights behind it:

| Field | Meaning |
|---|---|
| `model_revision` | Commit of the weights snapshot this process loaded. `null` when the backend has no revision (`S3`, `AZURE`). |
| `n_heads` | How many prediction fields this boot serves, counted from a probe molecule at startup. |

The same two values are logged once at boot (`Serving weights: revision=… n_heads=…`). A cached Hugging Face snapshot does not refresh mid-run, and a stale one serves fewer heads while still reporting healthy — recording these two fields alongside a result makes that a diff rather than an investigation.

## Configuration

| Env var | Default | Effect |
|---|---|---|
| `STORAGE_BACKEND` | `HF` | Where weights come from: `HF` (Hugging Face) \| `S3` \| `AZURE` |
| `HF_MODEL_REPO` | `NovoMCP/addie-models` | Hugging Face weights repo (when `STORAGE_BACKEND=HF`) |
| `PORT` | `8025` | HTTP port |
| `MODEL_PREFIX` | `production/` | Base-model key prefix within the weights store |
| `MODEL_BUCKET` | — | S3 bucket (only when `STORAGE_BACKEND=S3`) |
| `GIN_CHECKPOINT_PATH` | — | Path to an already-built `gin_supervised_masking_pre_trained.pth`; used before any download. |
| `DGL_REPO` | `https://data.dgl.ai/` | Root dgllife downloads pretrained checkpoints from. The default host no longer resolves — see [GIN embeddings](#gin-embeddings-and-the-datadglai-outage). |

## Model coverage

- **Base ADMET (31):** binding affinity, 4 cardiotoxicity time-windows, 5 CYP450 inhibition, 7 nuclear-receptor (Tox21), 5 stress-response (Tox21), 9 toxicity (Ames, carcinogenicity, clinical/developmental/reproductive/respiratory toxicity, eye corrosion/irritation, hepatotoxicity).
- **TDC SOTA overlay (22):** CYP (Veith) + substrate, clearance (hepatocyte/microsome), DILI, hERG, Caco-2, HIA, bioavailability, lipophilicity, solubility, BBB, PPBR, VDss, half-life, LD50, P-gp substrate. Five endpoints are 5-seed ensembles that meet or beat the published TDC leaderboard.

See the [model card](https://huggingface.co/NovoMCP/addie-models) for per-endpoint training data and attribution.

## GIN embeddings and the data.dgl.ai outage

Nine TDC heads add a 300-wide GIN graph embedding to their features, loaded with
`load_pretrained('gin_supervised_masking')` from `dgl-lifesci`. That call fetches
`dgllife/pre_trained/gin_supervised_masking.pth` from `data.dgl.ai`, and the whole
`dgl.ai` domain no longer resolves, so the embedding has been unavailable since it
went down. `dgl-lifesci` itself has had no release since 2023.

The weights are not lost. `dgl-lifesci` repackaged them from the paper they come
from — Hu et al., *Strategies for Pre-training Graph Neural Networks*, ICLR 2020 —
whose repository is MIT-licensed and still publishes the checkpoints in-repo:

| | |
|---|---|
| Source | [`snap-stanford/pretrain-gnns`](https://github.com/snap-stanford/pretrain-gnns) |
| Path | `chem/model_gin/supervised_masking.pth` |
| Pinned commit | `6e69a06692b6870fbb381f336131314a42a0e983` |
| Size | 7,452,448 bytes |
| sha256 | `375cd40af9f21d2a92ed1acbdea9efad14254c36703bb0e3a7e433e09e624ce1` |
| Licence | MIT |

The file dgllife served was that checkpoint with its keys renamed, so the two are
not byte-identical and no hash relates them. Upstream publishes no checksum of
its own either — `dgl-lifesci` called `download()` without `sha1_hash`, so the
file was never verified on the way in.

**Rebuilding it.** `scripts/build_gin_checkpoint.py` fetches the pinned file,
checks its sha256, renames its 57 tensors to the names dgllife's `GIN` declares,
and loads the result into that model with `strict=True`:

```bash
python3 scripts/build_gin_checkpoint.py --out gin_supervised_masking.pth
```

The strict load is the proof. A wrong key map cannot load strictly, and the
forward pass that follows shows the weights give a finite, non-zero embedding
rather than the zeros the service falls back to. The `gin-checkpoint` workflow
runs this inside the built image on every pull request and keeps the result as a
build artifact, so the copy that reaches a mirror comes from a reproducible run.

**Serving it.** Writing the file next to the service is not enough: `dgl`'s
`download()` defaults to `overwrite=True` and `dgl-lifesci` does not override it,
so a pre-placed file is overwritten and the dead host is contacted anyway. Point
`DGL_REPO` at a mirror instead. It is concatenated with the asset path, so the
mirror has to reproduce that path under its root:

```bash
DGL_REPO=https://huggingface.co/NovoMCP/addie-models/resolve/main/
# serving .../resolve/main/dgllife/pre_trained/gin_supervised_masking.pth
```

**That mirror is published.** The checkpoint is in the weights repo at that path,
rebuilt by the script above from the MIT upstream, and the `gin-checkpoint`
workflow loads it through `DGL_REPO` on every pull request — so the route is
checked, not merely described.

One variable then covers every other dgllife asset, not just this checkpoint.

**Offline installs use a cached copy.** Both routes above still need a reachable
host: rebuilding fetches from GitHub, and `DGL_REPO` fetches from the mirror. An
air-gapped or offline install has neither, and dgllife cannot fall back to a file
it already has — `dgl.data.utils.download` defaults to `overwrite=True`, so it
re-downloads on every boot *before* `torch.load` reads that same path, and dies at
the network without consulting the copy on disk.

So a checkpoint that is already present is used before anything is fetched. Point
`GIN_CHECKPOINT_PATH` at one, or leave it in the working directory or beside the
module:

```bash
GIN_CHECKPOINT_PATH=~/.cache/addie-models/gin_supervised_masking_pre_trained.pth \
  python main.py
```

A present checkpoint wins over `DGL_REPO` deliberately — it is cheaper, and it is
the only route an offline install has. With no checkpoint anywhere the download
still runs and still fails, and the warning names both routes; the GIN features are
left out rather than filled with zeros, so the affected heads return null instead of
a plausible wrong number.

That describes **loading** the checkpoint. Once it has loaded, a failure on an
individual molecule — an error during featurisation — still substitutes 300
zeros, because returning nothing would hand the heads a 2574-wide vector where
they expect 2874. The prediction is therefore a number rather than a null, and
two things make that visible rather than silent:

- the substitution is logged with the SMILES and the reason, and
- the molecule's result carries `degraded_features: ["gin"]`. The field is
  absent when nothing was substituted, so its presence is the signal.

```json
{
  "id": "mol-1",
  "predictions": { "...": "..." },
  "degraded_features": ["gin"]
}
```

A degraded vector is also **never cached**. Caching one would turn a single
transient failure into a permanent wrong answer for that molecule: every later
boot would load the zeros from disk and skip the featurizer that now works.

## Testing

```bash
# with the service running locally
ADDIE_URL=http://localhost:8025 python3 tests/test_model_coverage.py
```

## License

- **Code:** Apache-2.0 (see `LICENSE`).
- **Model weights:** MIT, with attribution to training-data sources — see the [model card](https://huggingface.co/NovoMCP/addie-models) and its `NOTICE`.
