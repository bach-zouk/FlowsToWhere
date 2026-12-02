"""cf_swap.py COND [--smoke] - LABEL-SWAP version of cf_zf.py (identical training). After training without COND, it
predicts EVERY knockout at COND's time point from the same control cells (held-out COND + the seen ones) and saves the model.
Original header:
cf_zf.py COND [--smoke] - CellFlow (Klein ... Theis, bioRxiv 2025) on ZSCAPE zebrafish, one held-out
knockout x time condition, using the authors' public tutorial recipe (docs/notebooks/200_zebrafish.ipynb, verbatim
architecture; 500k iterations, batch 2048). Data = their preprocessed zesta.h5ad (HF theislab/cellflow-datasets),
cells in obsm X_aligned, ESM2 gene embeddings in uns. Writes zf_swap/swap_<COND>.npz with the predicted cells (X_aligned)
generated from the control cells of the same time point."""
import os, sys, functools, numpy as np, anndata as ad, h5py
COND = sys.argv[1]; SMOKE = "--smoke" in sys.argv
D = os.path.join(os.environ.get("FM_AUDIT_DATA", "data"), "cellflow")
A = ad.read_h5ad(f"{D}/zesta.h5ad", backed="r")
keep_obs = ["condition", "gene_target_1", "gene_target_2", "is_control", "logtime", "timepoint", "cell_type_broad"]
a = ad.AnnData(obs=A.obs[keep_obs].copy(), obsm={"X_aligned": np.asarray(A.obsm["X_aligned"], dtype=np.float32)})
a.uns["gene_embeddings"] = dict(A.uns["gene_embeddings"]); del A
assert COND in set(a.obs.condition), COND
t = a.obs.loc[a.obs.condition == COND, "timepoint"].iloc[0]; ctrl = f"control_control_{int(t)}"
train = a[a.obs.condition != COND].copy(); test = a[(a.obs.condition == COND) | (a.obs.condition == ctrl)].copy()
import cellflow, scanpy as sc
from cellflow.model import CellFlow
from cellflow.utils import match_linear
cf = CellFlow(train, solver="otfm")
cf.prepare_data(sample_rep="X_aligned", control_key="is_control",
                perturbation_covariates={"genetic_perturbation": ("gene_target_1", "gene_target_2")},
                perturbation_covariate_reps={"genetic_perturbation": "gene_embeddings"},
                sample_covariates=("logtime",), split_covariates=["timepoint"], max_combination_length=2, null_value=0.0)
cf.prepare_model(condition_mode="deterministic", regularization=0.0, pooling="attention_token",
                 layers_before_pool={"genetic_perturbation": {"layer_type": "mlp", "dims": [512, 512], "dropout_rate": 0.0},
                                     "logtime": {"layer_type": "mlp", "dims": [512, 512], "dropout_rate": 0.0}},
                 layers_after_pool={"layer_type": "mlp", "dims": [1024, 1024], "dropout_rate": 0.0},
                 condition_embedding_dim=256, cond_output_dropout=0.9, hidden_dims=[2048, 2048, 2048], decoder_dims=[4096, 4096, 4096],
                 probability_path={"constant_noise": 0.5}, match_fn=functools.partial(match_linear, epsilon=0.5, tau_a=1.0, tau_b=1.0))
cf.train(num_iterations=2_000 if SMOKE else 500_000, batch_size=2048, callbacks=[], valid_freq=10**9)
src = test[test.obs.is_control.to_numpy()]
if len(src) > 30000: src = src[np.random.default_rng(0).choice(len(src), 30000, replace=False)]
cov = a[(a.obs.timepoint == t) & ~a.obs.is_control.to_numpy()].obs.drop_duplicates(subset=["condition"])
pred = cf.predict(adata=src, sample_rep="X_aligned", condition_id_key="condition", covariate_data=cov)
tag = "_smoke" if SMOKE else ""
os.makedirs(f"{D}/zf_swap", exist_ok=True)
np.savez(f"{D}/zf_swap/swap_{COND}{tag}.npz", **{k: np.squeeze(np.asarray(v)) for k, v in pred.items()})
print("saved", COND, sorted(pred), flush=True)
try: cf.save(f"{D}/zf_models", file_prefix=f"{COND}{tag}", overwrite=True); print("model saved", flush=True)
except Exception as e: print("model save failed:", e, flush=True)
