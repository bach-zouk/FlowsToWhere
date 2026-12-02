"""pb_prep.py - one streaming pass over pbmc_parse.h5ad (HF theislab/cellflow-datasets, 9,697,974 cells x 2000 HVG).
The HF file holds RAW COUNTS in X (integers, checked by pb_inspect.py), so we apply the paper's normalisation
(prepare_adata_new_cytokine.ipynb: X = counts; normalize_total(1e4); log1p) row by row, never densifying more than a
block of rows. Saves (with the prefix pbmc_) to $FM_AUDIT_DATA/cellflow/:
  stats.npz : per-cytokine sum S[c] (91x2000) and Gram G[c] (91x2000x2000, float64), per (donor,cytokine) gene-space
              sums and counts. From these any 'all cells except cytokine C' centred PCA is exact (eigh of covariance)
              = cellflow.preprocessing.centered_pca up to sign (it runs scanpy PCA on the centred matrix).
  obs.npz   : donor / cytokine / cell_type codes + category names, var names, ESM2 embeddings.
  eval30.npy: every cell in the paper's evaluation space = 30-PC centred PCA of the FULL data
              (compute_full_adata_pca.py -> pbmc_with_pca.h5ad, used for ood_e_distance), float32.
"""
import os, sys, time, numpy as np, h5py, scipy.sparse as sp
B = os.path.join(os.environ.get("FM_AUDIT_DATA", "data"), "cellflow")
f = h5py.File(f"{B}/pbmc_parse.h5ad", "r"); X = f["X"]; ip = X["indptr"][:]; n = len(ip) - 1; G0 = 2000
def cat(c): g = f["obs"][c]; return g["codes"][:].astype(np.int16), g["categories"][:].astype(str)
don, dcat = cat("donor"); cyt, ccat = cat("cytokine"); ct, tcat = cat("cell_type")
var = f["var"]["_index"][:].astype(str)
esm = {k: f["uns/esm2_embeddings"][k][:] for k in f["uns/esm2_embeddings"]}
np.savez(f"{B}/pbmc_obs.npz", donor=don, cytokine=cyt, cell_type=ct, donor_cats=dcat, cytokine_cats=ccat, cell_type_cats=tcat,
         var=var, esm_keys=np.array(list(esm)), esm=np.stack(list(esm.values())))
nc, nd = len(ccat), len(dcat); BS = 100_000
def block(a, b):
    d = X["data"][ip[a]:ip[b]].astype(np.float32); i = X["indices"][ip[a]:ip[b]]
    M = sp.csr_matrix((d, i, ip[a:b + 1] - ip[a]), shape=(b - a, G0))
    rs = np.asarray(M.sum(1)).ravel(); rs[rs == 0] = 1
    M = sp.diags((1e4 / rs).astype(np.float32)) @ M; M.data = np.log1p(M.data); return M
if "--pass2" not in sys.argv:
    S = np.zeros((nc, G0)); G = np.zeros((nc, G0, G0)); SD = np.zeros((nd, nc, G0)); N = np.zeros((nd, nc), np.int64); t0 = time.time()
    for a in range(0, n, BS):
        b = min(n, a + BS); M = block(a, b); cb = cyt[a:b]; db = don[a:b]
        for c in np.unique(cb):
            m = cb == c; D = M[m].toarray().astype(np.float64); S[c] += D.sum(0); G[c] += D.T @ D
            for d in np.unique(db[m]):
                mm = db[m] == d; SD[d, c] += D[mm].sum(0); N[d, c] += mm.sum()
        if a % 1_000_000 == 0: print(a, round(time.time() - t0), flush=True)
    np.savez(f"{B}/pbmc_stats.npz", S=S, G=G, SD=SD, N=N)
st = np.load(f"{B}/pbmc_stats.npz"); S, G, N = st["S"], st["G"], st["N"]
mu = S.sum(0) / N.sum(); C = G.sum(0) / N.sum() - np.outer(mu, mu); w, V = np.linalg.eigh(C); V30 = V[:, ::-1][:, :30]
np.savez(f"{B}/pbmc_eval_pca.npz", mean=mu, PCs=V30, var=w[::-1][:30])
E = np.lib.format.open_memmap(f"{B}/pbmc_eval30.npy", mode="w+", dtype=np.float32, shape=(n, 30)); t0 = time.time()
for a in range(0, n, BS):
    b = min(n, a + BS); E[a:b] = (block(a, b) @ V30.astype(np.float32)) - (mu @ V30).astype(np.float32)
E.flush(); print("eval30 done", round(time.time() - t0), flush=True)
