"""zf_make_eval.py - writes the compact zebrafish intermediate used by 01_cellflow.ipynb (Part A).

Input : $FM_AUDIT_DATA/cellflow/zesta.h5ad (public: Hugging Face theislab/cellflow-datasets) and the saved
        CellFlow predictions (zf_pred_paper/, zf_pred_tutorial/, zf_swap/).
Output: $FM_AUDIT_DATA/cellflow/zf_eval.npz with
  cond_names, cond_code : condition label of every cell of zesta.h5ad (needed to redraw the same random subsamples)
  rows, X               : the X_aligned vectors (float32, 100-d) of exactly those cells that the scoring draws
  cond_mean             : mean X_aligned vector over ALL cells of each condition (float32)
  info_*                : one row per condition in order of first appearance (condition, gene targets, time point)
  emb_keys, emb         : the ESM2 gene embeddings shipped in zesta.h5ad (uns['gene_embeddings'])
The script replays the random draws of the three scoring passes (same seeds, same call order as the notebook) on the
full matrix and records which cells are touched; the notebook then repeats the same draws on the compact file.
Needs ~8 GB RAM, CPU only."""
import os, glob, itertools, numpy as np, anndata as ad
D = os.path.join(os.environ.get("FM_AUDIT_DATA", "data"), "cellflow")
A = ad.read_h5ad(f"{D}/zesta.h5ad", backed="r")
obs = A.obs[["condition", "gene_target_1", "gene_target_2", "timepoint"]].astype(str)
cond = obs.condition.values.astype(str)
Xfull = np.asarray(A.obsm["X_aligned"], dtype=np.float32)
E = {k: np.asarray(v, float) for k, v in dict(A.uns["gene_embeddings"]).items()}; del A
names = np.unique(cond); idx = {c: np.flatnonzero(cond == c) for c in names}
print("cells", Xfull.shape, "conditions", len(names), flush=True)

class Rec:
    """Full matrix that remembers which rows were read."""
    def __init__(s, X): s.X = X; s.used = np.zeros(len(X), bool)
    def __getitem__(s, i): s.used[i] = True; return s.X[i]
X = Rec(Xfull)
def conds_of(folder, prefix):
    return sorted(os.path.basename(f)[len(prefix):-4] for f in glob.glob(f"{D}/{folder}/{prefix}*.npz") if not f.endswith("_smoke.npz"))

# ---- pass 1: scoring (seed 0, <= 10,000 cells per side) - same draws for the paper-recipe and tutorial-recipe predictions
rng = np.random.default_rng(0); N = 10000
def cells(c, n=N): i = idx[c]; return X[i if len(i) <= n else rng.choice(i, n, replace=False)]
HELD = conds_of("zf_pred_paper", "pred_"); assert HELD == conds_of("zf_pred_tutorial", "pred_"), "prediction sets differ"
for C in HELD:
    t = C.split("_")[-1]
    nP = len(np.load(f"{D}/zf_pred_paper/pred_{C}.npz")["pred"]); assert nP == len(np.load(f"{D}/zf_pred_tutorial/pred_{C}.npz")["pred"])
    if nP > N: rng.choice(nP, N, replace=False)
    y = cells(C); cells(f"control_control_{t}")
    others = [c for c in idx if c.endswith(f"_{t}") and c != C and not c.startswith("control_control")]
    for c in others: cells(c, N // len(others) + 1)
    rng.permutation(len(y))
    for c in others: cells(c)
# ---- pass 2: positive control (seed 1)
rng = np.random.default_rng(1)
for C in HELD:
    t = C.split("_")[-1]
    others = [c for c in idx if c.endswith(f"_{t}") and c != C and not c.startswith("control_control")]
    i = rng.permutation(idx[C]); h = len(i) // 2; X[i[:h][:N]]; X[i[h:][:N]]
    for b in others: cells(b)
# ---- pass 3: condition swap (seed 0, <= 5,000 cells per side)
rng = np.random.default_rng(0); N5 = 5000
for C in conds_of("zf_swap", "swap_"):
    z = np.load(f"{D}/zf_swap/swap_{C}.npz"); keys = list(z.files)
    for k in keys:
        n = z[k].shape[0]
        if n > N5: rng.choice(n, N5, replace=False)
    for k in keys:
        i = idx[k]; X[i if len(i) <= N5 else i[rng.choice(len(i), N5, replace=False)]]
    others = [k for k in keys if k != C]; pairs = list(itertools.combinations(others, 2))
    rng.choice(len(pairs), min(15, len(pairs)), replace=False)

rows = np.flatnonzero(X.used).astype(np.int64)
info = obs.drop_duplicates("condition")
codes = np.searchsorted(names, cond).astype(np.int16)
np.savez(f"{D}/zf_eval.npz", cond_names=names, cond_code=codes, rows=rows, X=Xfull[rows],
         cond_mean=np.stack([Xfull[idx[c]].mean(0) for c in names]),
         info_condition=info.condition.values.astype(str), info_gene_target_1=info.gene_target_1.values.astype(str),
         info_gene_target_2=info.gene_target_2.values.astype(str), info_timepoint=info.timepoint.values.astype(str),
         emb_keys=np.array(list(E)), emb=np.stack([E[k] for k in E]))
print("saved zf_eval.npz: rows kept", len(rows), "of", len(Xfull), flush=True)
