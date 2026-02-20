# Uni2TS Codebase Documentation

**Uni2TS** (Unified Training of Universal Time Series Transformers) is a PyTorch-based research library by Salesforce AI Research for large-scale pre-training, fine-tuning, inference, and evaluation of universal time series forecasting transformers — specifically the **Moirai** family of models.

**Version:** 2.0.0 | **License:** Apache 2.0 | **Python:** >=3.10

---

## Top-Level Structure

```
uni2ts/
├── src/uni2ts/       # Main library (~95 Python files, ~6,360 LOC)
├── cli/              # Training & evaluation CLI scripts + Hydra configs
├── test/             # Test suite (43 files)
├── example/          # 4 Jupyter notebooks (forecasting, data prep)
├── project/          # Research project implementations & benchmarks
├── pyproject.toml    # Build config (Hatchling)
├── .github/          # CI/CD workflows (test, lint, PyPI publish)
└── README.md         # Documentation
```

---

## Three Model Variants (`src/uni2ts/model/`)

| Model | Key files | Description |
|-------|-----------|-------------|
| **Moirai** | `moirai/{module,forecast,pretrain,finetune}.py` | Original transformer encoder with multi-patch-size support, probabilistic distribution outputs, and packed attention. Supports pre-training, fine-tuning, and forecasting. |
| **Moirai-MoE** | `moirai_moe/{module,forecast,pretrain}.py` | Extension with Sparse Mixture of Experts (32 experts, top-2 routing via distance-based centroids) for larger model capacity. |
| **Moirai-2** | `moirai2/{module,forecast,pretrain}.py` | Simplified architecture with a single fixed patch size, causal attention for autoregressive modeling, and quantile-based predictions (9 quantile levels). |

### Model Lightning Modules

Each model variant provides up to three Lightning modules:

- **`*Pretrain`**: Self-supervised pre-training with masked prediction tasks, sequence packing, and multi-scale patch handling.
- **`*Forecast`**: Inference and fine-tuning module with automatic patch size selection, GluonTS integration for prediction/evaluation, and support for multiple input features (target + dynamic features).
- **`*Finetune`** (Moirai only): Specialized fine-tuning module.

---

## Core Modules (`src/uni2ts/module/`)

### Attention (`attention.py`)

**`GroupedQueryAttention`**: Generalized attention mechanism supporting:
- Multi-Head Attention (num_groups = num_heads)
- Multi-Query Attention (num_groups = 1)
- Grouped Query variants
- Variable and temporal attention biases
- Query/Key normalization for stability
- RoPE (Rotary Position Encoding) via `QueryKeyProjection`

### Transformer (`transformer.py`)

**`TransformerEncoder`**: Stack of encoder layers with:
- Optional MoE support in FFN layers
- Pre/post-normalization options
- RMSNorm for stable training
- GLU (Gated Linear Units) FFN variants

### Feed-Forward Networks (`ffn.py`)

| Class | Description |
|-------|-------------|
| `FeedForward` | Standard 2-layer FFN |
| `GatedLinearUnitFeedForward` | SiLU activation with gating |
| `MoEFeedForward` | Sparse MoE with distance-based routing, top-K expert selection, softmax gating |

### Time Series Embeddings (`ts_embed.py`)

| Class | Description |
|-------|-------------|
| `MultiInSizeLinear` | Handles variable patch sizes with separate weight matrices per size — key innovation enabling multi-scale processing |
| `MultiOutSizeLinear` | Variable output size projection |
| `ResidualBlock` | Input projection for Moirai-2 |
| `FeatLinear` | Feature dimension handling |

### Scaling (`packed_scaler.py`)

| Class | Description |
|-------|-------------|
| `PackedStdScaler` | Per-variate standardization handling missing values and packed sequences, uses double precision for numerical stability |
| `PackedNOPScaler` | No-operation identity scaler |

### Position Encodings (`module/position/`)

| Class | Description |
|-------|-------------|
| `SinusoidalPositionEncoding` | Learnable sinusoidal embeddings |
| `RotaryProjection` | RoPE-based position mixing |
| `BinaryAttentionBias` | Variable/temporal attention masking |
| `QueryKeyProjection` | Flexible Q/K transformations |

### Normalization (`norm.py`)

- **`RMSNorm`**: Root Mean Square normalization (more stable than LayerNorm for transformers)

---

## Data Pipeline (`src/uni2ts/data/`)

### Dataset (`dataset.py`)

**`TimeSeriesDataset`**: Wraps an indexer + transformation chain.
- **`SampleTimeSeriesType`**: Sampling strategies — `NONE`, `UNIFORM`, or `PROPORTIONAL`
- Probability-based sampling for handling imbalanced datasets

### Data Loading (`loader.py`)

Custom DataLoader with two collation strategies:

| Class | Description |
|-------|-------------|
| `PadCollate` | Standard padding collation with configurable pad functions |
| `PackCollate` | First-Fit Decreasing bin packing — maximizes sequence utilization and reduces padding overhead |

The extended `DataLoader` supports cycle mode (infinite looping), fixed batches per epoch, fill/drop last strategies, and queue-based batch merging.

### Indexers (`data/indexer/`)

- **`HFDatasetIndexer`**: Wraps HuggingFace Datasets with probability computation for weighted sampling.

### Data Builders (`data/builder/`)

| Builder | Description |
|---------|-------------|
| `SimpleBuilder` | Converts pandas DataFrames to HuggingFace Datasets |
| `LotsaV1` builders | 12+ dataset aggregators for large-scale pre-training |

#### LOTSA v1 Data Sources

- GluonTS standard datasets (electricity, traffic, etc.)
- CMIP6 climate model data
- ERA5 weather reanalysis
- BuildingsBench
- CloudOps TSF
- LibCity urban data
- Subseasonal forecasting benchmarks
- ProEnFo energy forecasting

---

## Transformations (`src/uni2ts/transform/`)

Composable `Chain` pipeline with the following transform modules:

| Module | Key Transforms | Purpose |
|--------|---------------|---------|
| `_base.py` | `Transformation`, `Chain` | Abstract base and composition |
| `task.py` | `MaskedPrediction`, `EvalMaskedPrediction`, `Patchify`, `PatchCrop`, `GetPatchSize` | Task-specific transforms for training/evaluation |
| `field.py` | `AddObservedMask`, `AddTimeIndex`, `AddVariateIndex`, `SelectFields`, `SequencifyField` | Field-level operations |
| `imputation.py` | `DummyValueImputation`, `ImputeTimeSeries` | Missing value handling |
| `reshape.py` | `FlatPackFields`, `PackFields`, `SampleDimension` | Tensor reshaping for packed attention |
| `crop.py` | Various crop transforms | Temporal windowing |
| `pad.py` | Padding transforms | Sequence padding |
| `patch.py` | Patchification transforms | Time-to-patch conversion |
| `resample.py` | Resampling transforms | Temporal resampling |
| `feature.py` | Feature transforms | Feature engineering |

---

## Distributions (`src/uni2ts/distribution/`)

### Base (`_base.py`)

- **`DistributionOutput`**: Abstract class defining `args_dim`, `domain_map`, `distribution()`, and `get_param_proj()`
- **`DistrParamProj`**: Neural network layer that projects hidden states to distribution parameters

### Implemented Distributions

| Distribution | File | Parameters | Use Case |
|-------------|------|------------|----------|
| `Normal` | `normal.py` | μ, σ (SoftPlus) | General continuous data |
| `NormalFixedScale` | `normal.py` | μ only | Fixed variance scenarios |
| `Laplace` | `laplace.py` | μ, b (scale) | Robust to outliers |
| `StudentT` | `student_t.py` | df, μ, σ | Heavy-tailed data |
| `LogNormal` | `log_normal.py` | μ, σ | Positive-valued data |
| `NegativeBinomial` | `negative_binomial.py` | total_count, probs | Count data |
| `Pareto` | `pareto.py` | α, scale | Heavy-tailed distributions |
| `Mixture` | `mixture.py` | Weighted combination | Mixed distributions |

---

## Loss Functions (`src/uni2ts/loss/packed/`)

All losses are packed-tensor-aware with per-sample/per-variate reduction using `sample_id` and `variate_id` masking.

| Class | File | Description |
|-------|------|-------------|
| `PackedLoss` | `_base.py` | Abstract base for packed tensor losses |
| `PackedNLLLoss` | `distribution.py` | Negative log-likelihood for distribution outputs |
| `PackedPointLoss` | `point.py` | MSE/MAE for point predictions |
| `PackedQuantileLoss` | `quantile.py` | Quantile regression loss |
| `PackedPercentageErrorLoss` | `percentage.py` | MAPE/sMAPE |
| `PackedNormalizedLoss` | `normalized.py` | Normalized error metrics |

---

## Evaluation (`src/uni2ts/eval_util/`)

| File | Description |
|------|-------------|
| `metrics.py` | Standard forecasting metrics (MSE, MASE, CRPS, etc.) |
| `evaluation.py` | `BatchForecast` wrapper, GluonTS integration, seasonal error calculation |
| `_hf_dataset.py` | HuggingFace Datasets support for evaluation |
| `_lsf_dataset.py` | Long Sequence Forecasting benchmark datasets |
| `_pf_dataset.py` | ProphetForecast dataset support |
| `plot.py` | Visualization utilities |

---

## CLI & Configuration (`cli/`)

### Scripts

| Script | Purpose |
|--------|---------|
| `train.py` | Unified pre-training & fine-tuning via PyTorch Lightning + Hydra |
| `eval.py` | Model evaluation with auto batch-size reduction on OOM |

### Hydra Configs (`cli/conf/`)

```
conf/
├── pretrain/
│   ├── default.yaml          # Default pre-training config
│   ├── data/                 # LOTSA data configs
│   └── model/                # Moirai/MoE model configs
├── finetune/
│   ├── default.yaml          # Default fine-tuning config
│   ├── data/                 # ETT, custom data configs
│   ├── val_data/             # Validation dataset configs
│   └── model/                # Model variant configs (small/base/large)
└── eval/
    ├── default.yaml          # Default evaluation config
    ├── data/                 # Test dataset configs (ETT, GluonTS, LSF, Monash)
    └── model/                # Pre-trained model configs (1.0, 1.1, MoE)
```

---

## Common Utilities (`src/uni2ts/common/`)

| File | Key Functions/Classes |
|------|----------------------|
| `torch_util.py` | `packed_attention_mask()`, `packed_causal_attention_mask()`, `mask_fill()`, `safe_div()`, `size_to_mask()`, `sized_mean()`, `sized_std()` |
| `sampler.py` | Probability samplers: uniform, binomial, beta-binomial (for training set sampling strategies) |
| `hydra_util.py` | Hydra configuration management helpers |
| `typing.py` | Type aliases for tensor shapes and data structures |

---

## Callbacks (`src/uni2ts/callbacks/`)

- **`HuggingFaceCheckpoint`**: Saves model checkpoints to HuggingFace Hub during training.

## Learning Rate Scheduling (`src/uni2ts/optim/`)

- Custom learning rate schedulers for pre-training and fine-tuning workflows.

---

## Research Projects (`project/`)

| Project | Description |
|---------|-------------|
| `moirai-1/` | Moirai 1.0/1.1 evaluation & fine-tuning on Long Sequence Forecasting benchmarks |
| `moirai-moe-1/` | Mixture of Experts variant experiments |
| `moirai-agent/` | Agent-based time series forecasting pipeline |
| `benchmarks/` | Comparison code for TimesFM, Chronos, VisionTS |
| `vn1_competition/` | Competition submission code |

---

## Examples (`example/`)

| Notebook | Description |
|----------|-------------|
| `lotsa_data.ipynb` | Preparing data in LOTSA format |
| `inference.ipynb` | Running inference with pre-trained models |
| `finetune.ipynb` | Fine-tuning on custom datasets |
| `generate_data.ipynb` | Generating synthetic datasets |

---

## Key Design Patterns

### 1. Packed Attention
Efficient multi-sample handling without padding waste. Each token carries:
- `sample_id`: identifies which sample each token belongs to
- `variate_id`: identifies the variable within a sample
- `time_id`: temporal position (enables causal masking in Moirai-2)

### 2. Multi-Scale Patches
Moirai handles multiple patch sizes simultaneously. `MultiInSizeLinear` selects appropriate weight matrices per token based on its patch size, enabling robustness across different temporal frequencies.

### 3. Composable Transformations
`Chain` pattern enables reusable, composable data preprocessing pipelines shared across pre-training, fine-tuning, and evaluation.

### 4. Probabilistic Forecasting
Pluggable distribution outputs enable uncertainty quantification with multiple distribution families beyond Gaussian.

### 5. GluonTS Integration
Leverages the mature GluonTS forecasting ecosystem for `Predictor`/`Forecast` abstractions and standardized evaluation metrics.

---

## Data Flow (Training)

```
Raw DataFrame → SimpleBuilder → HuggingFace Dataset
    ↓
TimeSeriesDataset (with Transformation Chain)
    ├── MaskedPrediction: Mask future segment for prediction
    ├── Patchify: Convert time series to patches
    ├── FlatPackFields: Flatten multivariate to 1D
    ├── AddObservedMask: Mark missing values
    ├── AddTimeIndex: Temporal positions
    ├── AddVariateIndex: Variable identifiers
    └── PackFields: Group for batch processing
        ↓
DataLoader (PackCollate)
    ├── First-Fit Decreasing bin packing
    └── Generate sample_id
        ↓
MoiraiModule.forward()
    ├── PackedStdScaler: Per-variate standardization
    ├── MultiInSizeLinear: Patch-size-aware projection
    ├── Mask-fill prediction positions with learnable tokens
    ├── TransformerEncoder:
    │   ├── GroupedQueryAttention (with var/time biases + RoPE)
    │   ├── FFN (Standard / GLU / MoE)
    │   └── RMSNorm
    ├── DistrParamProj → distribution parameters
    └── DistributionOutput.distribution() → PyTorch Distribution
        ↓
PackedNLLLoss: -log(p(target))
    ↓
Optimizer step (with LR scheduling)
```

---

## Tech Stack

| Category | Technologies |
|----------|-------------|
| Deep Learning | PyTorch 2.1–2.5, PyTorch Lightning >=2.0 |
| Forecasting | GluonTS ~0.14.3 |
| Data | HuggingFace Hub & Datasets |
| Configuration | Hydra (OmegaConf) |
| Tensor Operations | einops, jaxtyping |
| Model Serialization | safetensors |
| Dev Tools | pytest, black, isort, pre-commit |
| CI/CD | GitHub Actions (test, lint, PyPI publish) |
