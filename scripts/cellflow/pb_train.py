"""pb_train.py CYTOKINE K [--smoke] - CellFlow (Klein ... Theis, bioRxiv 2025) on the Parse 10M PBMC cytokine data,
'new cytokine' task, one held-out cytokine C with K in {0, 1} donors' C-cells in training (paper split idx 0 = K 0;
idx 1-3 = K 1). Recipe = the authors' reproduction code, fig_2/runs_cellflow/train_pbmc_new_cytokine.py with
conf/model/pbmc_new_cytokine.yaml + conf/training/pbmc_new_cytokine.yaml (verbatim values):
  representation : 100-PC centred PCA fitted on all non-C cells (pb_proj.py), all cells projected
  conditions     : cytokine -> ESM2 embedding (uns esm2_embeddings), donor -> one-hot (paper; the tutorial used
                   control-mean donor embeddings instead), split_covariates = donor
  network        : cytokines MLP [1024,1024] drop 0.5, donor MLP [256,256], attention_token pooling, after-pool
                   MLP [1024,1024], condition dim 256, cond_output_dropout 0.5 (tutorial 0.9), time_freqs 1024,
                   time encoder [1024]x3, hidden [2048]x3, decoder [4096]x3, constant_noise 0.5,
                   match_linear eps 0.5 tau 1/1 scale_cost mean, Adam 5e-5 with MultiSteps(20)
  training       : 500,000 iterations, batch 1024 (smoke: 2,000)
Prediction (as in the paper): for every donor NOT seen with C, source = 10,000 random training control cells of that
donor; predict C. LABEL SWAP (ours): from the first 2,000 of the same source cells, predict 20 other cytokines (fixed seeded subset)
for the first 3 imputed donors (full 88 x 12 would cost ~6 GPU-h per model).
Writes pbmc_pred/pred_<C>_k<K>[_smoke].npz with, per imputed donor d:
  P100__d (pred C, train PCA), E__d (pred C, paper eval PCA-30), SRC__d (source cells, eval PCA-30),
  SW__d__<B> (swap prediction for cytokine B, eval PCA-30, 2,000 cells)."""
import sys, os, time, functools, hashlib, numpy as np, pandas as pd, anndata as ad
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pb_lib import D, load_obs, seen_donor, to_eval
C, K = sys.argv[1], int(sys.argv[2]); SMOKE = "--smoke" in sys.argv; tag = f"{C}_k{K}" + ("_smoke" if SMOKE else "")
t0 = time.time(); o = load_obs(); dn = np.array(o["dcat"])[o["donor"]]; cy = np.array(o["ccat"])[o["cytokine"]]
donors = sorted(set(o["dcat"])); seen = [seen_donor(C, donors)] if K == 1 else []
impute = [d for d in donors if d not in seen]
if SMOKE: impute = impute[:1]
train = (cy != C) | np.isin(dn, seen)
Z = np.load(f"{D}/pbmc_pca100_{C}.npy", mmap_mode="r")
obs = pd.DataFrame({"donor": pd.Categorical(dn[train]), "cytokine": pd.Categorical(cy[train])})
obs["condition"] = (obs.donor.astype(str) + "_" + obs.cytokine.astype(str)).astype("category"); obs["is_control"] = (obs.cytokine == "PBS").to_numpy()
obs.index = obs.index.astype(str)
a = ad.AnnData(obs=obs, obsm={"X_pca": np.ascontiguousarray(Z[np.flatnonzero(train)])})
a.uns["esm2_embeddings"] = {k: np.asarray(v, np.float32) for k, v in o["esm"].items()}
a.uns["donor_one_hot"] = {d: np.eye(len(donors), dtype=np.float32)[i] for i, d in enumerate(donors)}
print(f"[{time.time()-t0:.0f}s] held out {C}, K={K}, seen donor(s) {seen}, train cells {a.n_obs}, impute {impute}", flush=True)
import optax
from cellflow.model import CellFlow
from cellflow.utils import match_linear
cf = CellFlow(a, solver="otfm")
cf.prepare_data(sample_rep="X_pca", control_key="is_control", perturbation_covariates={"cytokines": ("cytokine",)},
                perturbation_covariate_reps={"cytokines": "esm2_embeddings"}, sample_covariates=["donor"],
                sample_covariate_reps={"donor": "donor_one_hot"}, split_covariates=["donor"], max_combination_length=1, null_value=0.0)
print(f"[{time.time()-t0:.0f}s] data prepared", flush=True)
cf.prepare_model(condition_mode="deterministic", regularization=0.0, pooling="attention_token",
                 layers_before_pool={"cytokines": {"layer_type": "mlp", "dims": [1024, 1024], "dropout_rate": 0.5},
                                     "donor": {"layer_type": "mlp", "dims": [256, 256], "dropout_rate": 0.0}},
                 layers_after_pool={"layer_type": "mlp", "dims": [1024, 1024], "dropout_rate": 0.0},
                 condition_embedding_dim=256, cond_output_dropout=0.5, time_freqs=1024, time_encoder_dims=[1024, 1024, 1024],
                 time_encoder_dropout=0.0, hidden_dims=[2048, 2048, 2048], hidden_dropout=0.0, decoder_dims=[4096, 4096, 4096],
                 decoder_dropout=0.0, probability_path={"constant_noise": 0.5},
                 match_fn=functools.partial(match_linear, epsilon=0.5, scale_cost="mean", tau_a=1.0, tau_b=1.0),
                 optimizer=optax.MultiSteps(optax.adam(5e-5), 20),
                 layer_norm_before_concatenation=False, linear_projection_before_concatenation=False)
cf.train(num_iterations=2_000 if SMOKE else 500_000, batch_size=1024, callbacks=[], valid_freq=10**9)
print(f"[{time.time()-t0:.0f}s] trained", flush=True)
rng = np.random.default_rng(0); others = sorted(c for c in set(o["ccat"]) if c not in (C, "PBS"))
# swap cost measured in the GPU smoke: ~20 s per label per donor (88 labels x 12 donors would be ~6 h), so the swap
# uses a fixed subset: the first 3 imputed donors x 20 other cytokines drawn with a seed derived from C (+ PBS excluded)
swap_labels = sorted(np.random.default_rng(int(hashlib.md5(C.encode()).hexdigest(), 16) % 2**32).choice(others, 20, replace=False))
swap_donors = impute[:3]
if SMOKE: swap_labels = swap_labels[:4]
out = {}
def pred(src, labels, d):
    cov = pd.DataFrame({"donor": [d] * len(labels), "cytokine": labels, "condition": [f"{d}_{l}" for l in labels], "is_control": [False] * len(labels)})
    p = cf.predict(adata=src, sample_rep="X_pca", condition_id_key="condition", covariate_data=cov)
    return {k.split("_", 1)[1]: np.squeeze(np.asarray(v)) for k, v in p.items()}
for d in impute:
    ic = np.flatnonzero(train & (dn == d) & (cy == "PBS")); ic = np.sort(rng.choice(ic, min(10_000, len(ic)), replace=False))
    sobs = pd.DataFrame({"donor": pd.Categorical([d] * len(ic), categories=obs.donor.cat.categories),
                         "cytokine": pd.Categorical(["PBS"] * len(ic), categories=obs.cytokine.cat.categories)}, index=ic.astype(str))
    sobs["condition"] = f"{d}_PBS"; sobs["is_control"] = True
    src = ad.AnnData(obs=sobs, obsm={"X_pca": np.asarray(Z[ic])}, uns=a.uns); t1 = time.time()
    P = pred(src, [C], d)[C]; out[f"P100__{d}"] = P.astype(np.float32); out[f"E__{d}"] = to_eval(P, C)
    out[f"SRC__{d}"] = to_eval(np.asarray(Z[ic]), C); out[f"SRCIDX__{d}"] = ic; t2 = time.time()
    if d in swap_donors:
        for b, v in pred(src[:2000], list(swap_labels), d).items(): out[f"SW__{d}__{b}"] = to_eval(v, C)
    print(f"[{time.time()-t0:.0f}s] {d}: held-out pred {t2-t1:.0f}s, swap {len(swap_labels) if d in swap_donors else 0} labels {time.time()-t2:.0f}s", flush=True)
os.makedirs(f"{D}/pbmc_pred", exist_ok=True); np.savez(f"{D}/pbmc_pred/pred_{tag}.npz", **out); print("saved", tag, flush=True)
if not SMOKE:
    try: cf.save(f"{D}/pbmc_models", file_prefix=tag, overwrite=True); print("model saved", flush=True)
    except Exception as e: print("model save failed:", e, flush=True)
