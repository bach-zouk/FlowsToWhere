"""pb_proj.py CYTOKINE - the paper's training representation for held-out cytokine C (train_pbmc_new_cytokine.py):
centred 100-PC PCA fitted on adata_base = all cells whose cytokine != C (exact, from stats.npz), then EVERY cell
(base and rest) projected onto it (cfp.preprocessing.project_pca). Writes pbmc_pca100_<C>.npy (float32) and
pbmc_pca100_<C>_basis.npz (mean, PCs) - shared by the k=0 and k=1 models of C, which have the same base."""
import os, sys, numpy as np
C = sys.argv[1]; B = os.path.join(os.environ.get("FM_AUDIT_DATA", "data"), "cellflow")
import h5py, scipy.sparse as sp
f = h5py.File(f"{B}/pbmc_parse.h5ad", "r"); X = f["X"]; ip = X["indptr"][:]; n = len(ip) - 1
o = np.load(f"{B}/pbmc_obs.npz"); c = list(o["cytokine_cats"]).index(C)
st = np.load(f"{B}/pbmc_stats.npz"); S, N = st["S"], st["N"].sum(0); keep = np.arange(len(S)) != c
nb = N[keep].sum(); mu = S[keep].sum(0) / nb
G = np.zeros(st["G"].shape[1:]); 
for i in np.flatnonzero(keep): G += st["G"][i]
w, V = np.linalg.eigh(G / nb - np.outer(mu, mu)); V = V[:, ::-1][:, :100]
np.savez(f"{B}/pbmc_pca100_{C}_basis.npz", mean=mu, PCs=V, var=w[::-1][:100], n_base=nb)
E = np.lib.format.open_memmap(f"{B}/pbmc_pca100_{C}.npy", mode="w+", dtype=np.float32, shape=(n, 100)); BS = 100_000
for a in range(0, n, BS):
    b = min(n, a + BS); d = X["data"][ip[a]:ip[b]].astype(np.float32)
    M = sp.csr_matrix((d, X["indices"][ip[a]:ip[b]], ip[a:b + 1] - ip[a]), shape=(b - a, 2000))
    rs = np.asarray(M.sum(1)).ravel(); rs[rs == 0] = 1; M = sp.diags((1e4 / rs).astype(np.float32)) @ M; M.data = np.log1p(M.data)
    E[a:b] = M @ V.astype(np.float32) - (mu @ V).astype(np.float32)
E.flush(); print("done", C, flush=True)
