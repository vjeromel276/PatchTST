# PatchTST x Kairos — Experiment Log

Running log of experiments running PatchTST against the Kairos DuckDB.
Append a new `### R<n>` block after each run. Keep hyperparams explicit so re-running from the log alone is possible.

---

## Setup

- **Project root**: `/home/vjl2dev/projects/quant-models`
- **DB**: `/mnt/DATA01/media/vjerome2/Extreme Pro/kairos_phase4/data/kairos.duckdb`
- **Panel table**: `main.patchtst_panel_v1` — 100 liquid tickers × 5,351 trading days (2005-01-03 → 2026-04-10), 3 channels per ticker: `logret`, `logvol`, `hl_range`
- **Universe selection**: top-100 by median dollar volume, continuous non-null `closeadj` ≥99% over window, endpoints within 5 days of window edges (survivorship-biased by design, acceptable for v1)
- **GPU**: RTX 4060 Laptop (8 GiB) — uses `--use_amp` + `PYTORCH_ALLOC_CONF=expandable_segments:True`

### Code touchpoints
- `PatchTST/PatchTST_supervised/data_provider/data_loader.py` — `Dataset_DuckDB` (3ch) and `Dataset_DuckDB_Logret` (1ch, subclass)
- `PatchTST/PatchTST_supervised/data_provider/data_factory.py` — registered `'duckdb'` and `'duckdb_logret'`
- `scripts/PatchTST/kairos_panel.sh` — 3ch training script
- `scripts/PatchTST/kairos_panel_logret.sh` — 1ch training script
- `utils/tools.py:47` — patched `np.Inf` → `np.inf` for NumPy 2.0 compat

### Panel build query (reproducible)
Top-100 by median dollar volume over 2005-01-03 → 2026-04-10, forward-filled per-ticker on missing days, then `logret = ln(closeadj / lag(closeadj))`, `logvol = ln(1 + volume)`, `hl_range = (high - low) / close`. Full DDL lives in commit history for the `CREATE OR REPLACE TABLE main.patchtst_panel_v1` statement.

---

## Runs

### R1 — 3-channel baseline (2026-04-17)
- **Data**: `duckdb`, 300 channels (100 tickers × 3)
- **Hyperparams**: seq_len=336, pred_len=20, label_len=48, d_model=128, n_heads=16, e_layers=3, d_ff=256, dropout=0.2, bs=16, lr=1e-4, patience=20, use_amp
- **Runtime**: ~66 min, 63 epochs, early stopped (best ~epoch 43)
- **Test**: MSE **0.7228**, MAE **0.5700**, RSE **0.8281**
- **Train / val loss**: 0.73 / 1.24 (gap → overfitting)
- **Takeaway**: beats mean baseline by ~17% RSE. Genuine signal learned but room for regularization.

### R2 — logret-only, bs=48 (2026-04-18)
- **Data**: `duckdb_logret`, 100 channels
- **Hyperparams**: R1 hparams except `enc_in=100`, `bs=48`
- **Runtime**: ~18 min, 53 epochs, early stopped
- **Test**: MSE 1.0904, MAE 0.7063, RSE 1.0129
- **Takeaway**: worse than mean baseline. Ambiguous: could be under-updated (3.5× fewer grad steps than R1).

### R3 — logret-only, bs=16 (2026-04-18)
- **Data**: `duckdb_logret`, 100 channels
- **Hyperparams**: R1-matched (`bs=16`) for matched grad-step density
- **Runtime**: 42 epochs, early stopped
- **Test**: MSE 1.1031, MAE 0.7113, RSE 1.0132
- **Takeaway**: essentially identical to R2. **The extra channels matter — not optimization starvation.** Volume and intraday range carry signal price alone doesn't contain, at least for PatchTST + RevIN. Price-only model collapses to ~mean prediction.

---

## Findings so far

1. **Multi-channel per-ticker panel is a floor, not a ceiling.** logret-only underperformed by ~34% MSE.
2. **PatchTST overfits on 100-name daily panel** (train 0.73 / val 1.24) — regularization headroom.
3. RevIN works cleanly on stacked multi-ticker channels — no per-ticker normalization pipeline needed.
4. GPU memory is the binding constraint. `bs × nvars × seq_len × n_heads` attention matmul fits ~4800 `bs × nvars` product on 8 GiB with AMP.

---

## Plan forward (ranked; top is next)

1. **Add regime channel (cross-sectional)**: join `regime_encoded` from `feat_matrix_v2` as a 301st channel, shared across all tickers. Quickest test of "does macro-state help?".
2. **Dropout bump**: re-run R1 config with `dropout=0.3`, `fc_dropout=0.3`. Does the train/val gap close?
3. **Market-relative channel**: add `logret - logret_SPY` per ticker. Removes beta, gives orthogonal signal.
4. **Horizon ablation**: R1 config with `pred_len=5`. Short horizons are more tractable; useful sanity check.
5. **Scale universe**: bump to top-250 or top-500 tickers if GPU memory permits (likely needs smaller `d_model` or shorter `seq_len`).
6. **Self-supervised pretraining**: switch to `PatchTST_self_supervised/` — masked reconstruction first, then fine-tune on forecasting. Paper reports significant gains.

---

## Open questions
- Are best checkpoints usable for feature extraction (embeddings → downstream alpha models)?
- How much of R1's gain vs mean is survivorship bias? Could quantify by rerunning on a delisted-inclusive panel with masked channels — low priority for now.
- Is the 20-day horizon loss dominated by cumulative return variance? A per-step horizon-weighted loss might change the objective meaningfully.

---

## Discarded ideas
_None yet._
