"""pbmc_make_eval.py - writes the compact immune-cell (PBMC) intermediate used by 01_cellflow.ipynb (Part A).

Input (all under $FM_AUDIT_DATA/cellflow/): pbmc_eval30.npy (every cell in the 30-PC evaluation space, from pb_prep.py),
  pbmc_obs.npz (donor / cytokine codes), pbmc_stats.npz (per donor x cytokine gene-space sums, from pb_prep.py),
  pbmc_pred/pred_<cytokine>_k<K>.npz (CellFlow predictions, from pb_train.py).
Output: pbmc_eval.npz with
  rows, E30 : evaluation-space vectors (float32, 30-d) of exactly the cells the scoring reads cell by cell:
              all real cells of the four held-out cytokines, the source control cells of every prediction,
              and the 10,000 random control cells per donor of the baseline anchor
  M, Mn     : mean evaluation-space vector (float64) and cell count of every donor x cytokine group, over ALL its cells
  SD, N     : per donor x cytokine gene-space sum (2000 genes) and cell count (for the descriptor check)
Needs ~6 GB RAM, CPU only."""
import os, glob, numpy as np
D = os.path.join(os.environ.get("FM_AUDIT_DATA", "data"), "cellflow")
o = np.load(f"{D}/pbmc_obs.npz"); don, cyt = o["donor"], o["cytokine"]; dcat, ccat = list(o["donor_cats"]), list(o["cytokine_cats"])
E30 = np.load(f"{D}/pbmc_eval30.npy", mmap_mode="r"); n = len(E30); nd, nc = len(dcat), len(ccat)
order = np.lexsort((np.arange(n), cyt, don)); g = don[order].astype(np.int64) * nc + cyt[order]
cut = np.flatnonzero(np.diff(g)) + 1; groups = np.split(order, cut); gid = g[np.r_[0, cut]]
key = {(dcat[k // nc], ccat[k % nc]): v for k, v in zip(gid, groups)}           # (donor, cytokine) -> ascending row indices
key = {k: key[k] for k in sorted(key)}
M = np.full((nd, nc, 30), np.nan); Mn = np.zeros((nd, nc), np.int64); used = np.zeros(n, bool)
for (d, c), v in key.items():
    M[dcat.index(d), ccat.index(c)] = np.asarray(E30[v], np.float64).mean(0); Mn[dcat.index(d), ccat.index(c)] = len(v)
print("group means done", len(key), flush=True)
# baseline anchor: 10,000 random control cells per donor (seed 0; the per-cytokine permutations only advance the generator)
rng = np.random.default_rng(0)
for d in sorted(set(dcat)):
    ctl = key[(d, "PBS")]; used[rng.choice(ctl, min(10_000, len(ctl)), replace=False)] = True
    for C in sorted(c for (dd, c) in key if dd == d and c != "PBS"): rng.permutation(len(key[(d, C)]))
# scoring: real cells of every held-out condition and the source control cells of every prediction
for f in sorted(glob.glob(f"{D}/pbmc_pred/pred_*_k[01].npz")):
    C = os.path.basename(f)[5:-4].rsplit("_k", 1)[0]; z = np.load(f)
    for k in z.files:
        if k.startswith("SRCIDX__"): used[z[k]] = True
    for d in dcat:
        if (d, C) in key: used[key[(d, C)]] = True
rows = np.flatnonzero(used); st = np.load(f"{D}/pbmc_stats.npz")
np.savez(f"{D}/pbmc_eval.npz", rows=rows, E30=np.asarray(E30[rows]), M=M, Mn=Mn, SD=st["SD"], N=st["N"])
print("saved pbmc_eval.npz: rows kept", len(rows), "of", n, flush=True)
