# APEX

**Joint activity-toxicity modelling for anticancer peptide discovery**

APEX (**A**nticancer **P**eptide **E**valuation and e**X**ploration) is a sequence-based
protein-language-model framework for complementary prediction of anticancer
activity and peptide toxicity. This repository provides prediction-only code
for two independently fitted models:

- **APEX-ACP**, which estimates anticancer activity probability;
- **APEX-Tox**, which estimates peptide toxicity probability.

Only an amino-acid sequence is required. The two scores can be considered
together to prioritize peptides with high predicted anticancer activity and
low predicted toxicity. APEX-ACP and APEX-Tox do not share fitted parameters.

## Architecture

Both models use ESM-C 600M contextual residue representations followed by two
parallel sequence-encoding branches. The global branch combines CLS, masked
mean, masked maximum, and attention pooling through a learned view gate. The
motif branch applies one-dimensional convolutions with kernel sizes 3, 5, 7,
and 11, followed by masked mean, masked maximum, and attention pooling at each
scale. A learned kernel gate combines the scale-specific representations.

APEX-ACP uses gated motif convolutions, whereas APEX-Tox uses standard motif
convolutions. A sample-specific gated mixture-of-experts module fuses the
global and motif representations before the task-specific prediction tower.
The checkpoint architecture retains its projection-head parameters for strict
checkpoint compatibility; this branch is not evaluated by the prediction
path. Sigmoid transforms the task-tower logit into an ACP or toxicity
probability.


## Installation

```bash
git clone https://github.com/WBY20/APEX.git
cd APEX
pip install -r requirements.txt
```

The implementation uses the EvolutionaryScale `esm` package APIs
`esm.models.esmc.ESMC` and `esm.tokenization.get_esmc_model_tokenizers`.
GPU prediction requires a PyTorch build compatible with the local CUDA
installation.

## Model weights

Model weights are not stored directly in this GitHub repository.

- APEX-ACP checkpoint: [`apex_acp.pt`](https://huggingface.co/WBYPaul/APEX/resolve/main/apex_acp.pt)
- APEX-Tox checkpoint: [`apex_tox.pt`](https://huggingface.co/WBYPaul/APEX/resolve/main/apex_tox.pt)

The complete model repository is available at [WBYPaul/APEX](https://huggingface.co/WBYPaul/APEX).

The pretrained ESM-C 600M weights must be obtained separately. Provide their
location through `--esmc-checkpoint` or the `ESMC_CHECKPOINT` environment
variable:

```bash
export ESMC_CHECKPOINT=/path/to/esmc_600m_weights.pth
```

## Prediction

The input must be a CSV file containing a `Sequence` column. Other columns are
preserved in the output. Sequences are normalized to uppercase and whitespace
is removed. The output adds:

- `probability`: ACP probability for APEX-ACP or toxicity probability for
  APEX-Tox;
- `prediction`: binary prediction at the selected threshold (default `0.5`).

### APEX-ACP

```bash
python scripts/acp/predict.py \
    --checkpoint /path/to/apex_acp.pt \
    --esmc-checkpoint /path/to/esmc_600m_weights.pth \
    --input peptides.csv \
    --output acp_predictions.csv
```

### APEX-Tox

```bash
python scripts/tox/predict.py \
    --checkpoint /path/to/apex_tox.pt \
    --esmc-checkpoint /path/to/esmc_600m_weights.pth \
    --input peptides.csv \
    --output tox_predictions.csv
```

Both commands accept `--device`, `--batch-size`, and `--threshold` options.
Use `--device cpu` for CPU prediction; ESM-C 600M inference is substantially
faster on a compatible GPU.

## Demo

A small example dataset is provided in [`demo/demo_peptides.csv`](demo/demo_peptides.csv)
to verify the APEX prediction workflow. The demo is intended only to illustrate
software usage and is not part of the model-development or evaluation datasets.

Before running the demo, set the paths to the released APEX checkpoints and the
ESM-C 600M checkpoint:

```bash
export APEX_ACP_CHECKPOINT=/path/to/apex_acp.pt
export APEX_TOX_CHECKPOINT=/path/to/apex_tox.pt
export ESMC_CHECKPOINT=/path/to/esmc_600m_weights.pth
```

## Python API

The public task-specific model classes are:

```python
from apex.models.acp import APEXACP
from apex.models.tox import APEXTox
```

For checkpoint-based prediction, the command-line entry points are recommended
because they reconstruct the model from checkpoint metadata and validate the
external ESM-C weights path.

