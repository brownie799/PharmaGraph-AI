# PharmaGraph AI
**Graph-based molecular property prediction, molecular generation, drug-likeness triage and structure-based virtual screening.**

> Research/engineering prototype. Predictions and docking scores are computational prioritisation signals, not proof of efficacy, safety, or clinical suitability.

## Architecture

```text
ChEMBL / MoleculeNet / PDBbind
          |
          v
  Data ingestion + curation (RDKit)
          |
          +--> Morgan/ECFP fingerprints --> XGBoost baseline
          |
          +--> Molecular graph --> GCN / GraphSAGE / GIN --> property predictions
                                                       |
JT-VAE generator (external pretrained implementation)  |
          |                                            |
          +--> candidate SMILES ------------------------+
                         |
             validity + deduplication
                         |
      Lipinski / QED / PAINS / SA-score filters
                         |
        predicted-property multi-objective ranking
                         |
          ligand preparation (PDBQT) + target PDBQT
                         |
                AutoDock Vina
                         |
          ranked candidates + Streamlit viewer
```

## What is implemented here

- RDKit molecular parsing and graph featurisation.
- GCN, GraphSAGE and GIN graph-level regression/classification model.
- Morgan fingerprint + XGBoost baseline.
- CSV training pipeline with train/validation/test split and metrics.
- Lipinski, QED, PAINS and optional SA-score filtering.
- Candidate scoring/ranking.
- AutoDock Vina command-line wrapper (expects prepared PDBQT files).
- Streamlit dashboard for candidate tables and 3D molecule depiction.
- JT-VAE adapter contract. A real JT-VAE implementation/checkpoint must be supplied; this repository does not pretend a placeholder is a trained generative model.

## Quick start

Python 3.10 or 3.11 is recommended. Install PyTorch for your OS/CUDA configuration first from the official PyTorch selector, then:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Create a CSV with at least:
- `smiles`: valid SMILES
- `label`: numeric target (e.g. ESOL log-solubility)

Example:
```bash
python scripts/prepare_data.py --input data/raw/esol.csv --output data/processed/esol_clean.csv
python -m src.train --data data/processed/esol_clean.csv --smiles-col smiles --target-col label --task regression --model gin
python -m src.baseline --data data/processed/esol_clean.csv --smiles-col smiles --target-col label
```

The training script writes model weights, metrics and a JSON config under `artifacts/`.

## ChEMBL ingestion

The ChEMBL API can return assay records, but selecting a biologically meaningful endpoint requires careful curation. Example:
```bash
python scripts/fetch_chembl.py --target CHEMBL203 --output data/raw/chembl_target.csv --limit 1000
```
`CHEMBL203` is only an example target identifier. Choose a target and assay with an appropriate confidence/endpoint and document the selection. Do not merge heterogeneous assays without harmonisation.

## Candidate filtering

```bash
python -m src.filter_candidates --input data/raw/generated.csv --output artifacts/filtered_candidates.csv
```
Input requires a `smiles` column. `--sa-model` can point to the RDKit Contrib `fpscores` file if available. Without it, SA score is left unavailable rather than fabricated.

## Docking

AutoDock Vina requires a prepared receptor and ligand in PDBQT format, plus a defined search box. Protein preparation (protonation, missing atoms, cofactors, waters, charge assignment) is a separate scientific workflow.

```bash
python -m src.docking --receptor data/targets/target.pdbqt \
  --ligands data/ligands_pdbqt --out artifacts/docking \
  --center 10 12 8 --size 22 22 22 --exhaustiveness 8
```
Each ligand should be named `candidate_id.pdbqt`. Vina must be installed and available on PATH (or set `VINA_EXE`).

## JT-VAE integration

JT-VAE is not a one-file dependency: implementations differ in vocabulary, preprocessing, checkpoint and sampling API. Implement the adapter in `src/generation/jtvae_adapter.py` for the chosen upstream implementation and place its checkpoint in `checkpoints/`. Until that is configured, generation exits with an explicit message. This is preferable to silently generating molecules with an unrelated algorithm while claiming JT-VAE.

## Recommended experimental protocol

1. Use ESOL for solubility, Tox21 for multi-task toxicity, BACE for activity classification, and PDBbind for affinity regression.
2. Keep scaffold splits where possible to test generalisation to new chemotypes.
3. Fit all preprocessing only on training data.
4. Compare GCN/GraphSAGE/GIN with Morgan + XGBoost using the same split.
5. Report regression RMSE/MAE/R² or classification ROC-AUC/PR-AUC, plus confidence intervals across seeds.
6. Avoid treating predicted toxicity or docking scores as experimental measurements.
7. Validate generated candidates for novelty, diversity, synthesizability and assay relevance.

## Project layout

```text
PharmaGraph-AI/
├── app.py
├── config.yaml
├── requirements.txt
├── data/{raw,processed,targets,ligands_pdbqt}/
├── artifacts/
├── checkpoints/
├── scripts/
│   ├── fetch_chembl.py
│   └── prepare_data.py
└── src/
    ├── molecular.py
    ├── train.py
    ├── baseline.py
    ├── filtering.py
    ├── filter_candidates.py
    ├── docking.py
    └── generation/jtvae_adapter.py
```
