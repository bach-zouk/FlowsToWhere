"""pb_lib.py - shared helpers for the CellFlow PBMC audit .
METRIC NOTE (verified algebraically, re-checked numerically in the smoke test): cellflow.metrics.compute_e_distance
uses SQUARED Euclidean distances with V-statistic means, so  2*mean||x-y||^2 - mean||x-x'||^2 - mean||y-y'||^2
== 2*||mean(x) - mean(y)||^2  exactly. The paper's 'energy distance' therefore only compares population means.
We compute it from means (exact, no N^2 memory); ed_check() compares with the library function on subsamples."""
import os, numpy as np, hashlib
D = os.path.join(os.environ.get("FM_AUDIT_DATA", "data"), "cellflow")
PAPER_CYTOKINES = ['IFN-beta', 'IFN-epsilon', 'C5a', '4-1BBL', 'ADSF', 'APRIL', 'BAFF', 'Noggin', 'OSM', 'OX40L', 'IL-13', 'IL-15']
def ed_means(ma, mb): d = np.asarray(ma, np.float64) - np.asarray(mb, np.float64); return float(2 * d @ d)
def ed(a, b): return ed_means(np.asarray(a, np.float64).mean(0), np.asarray(b, np.float64).mean(0))
def ed_check(a, b, n=1500, seed=0):
    from cellflow.metrics import compute_e_distance
    r = np.random.default_rng(seed); a = a[r.choice(len(a), min(n, len(a)), replace=False)]; b = b[r.choice(len(b), min(n, len(b)), replace=False)]
    return float(compute_e_distance(np.asarray(a, np.float32), np.asarray(b, np.float32))), ed(a, b)
def seen_donor(cytokine, donors):
    """k=1 arm: the one donor whose cells of the held-out cytokine are in training. The paper drew it with Python's
    salted hash() (not reproducible); we draw it deterministically from md5(cytokine)."""
    s = sorted(donors); return s[int(hashlib.md5(cytokine.encode()).hexdigest(), 16) % len(s)]
def load_obs():
    o = np.load(f"{D}/pbmc_obs.npz", allow_pickle=False)
    return dict(donor=o["donor"], cytokine=o["cytokine"], dcat=list(o["donor_cats"]), ccat=list(o["cytokine_cats"]),
                esm=dict(zip(o["esm_keys"], o["esm"])))
def eval_space():
    e = np.load(f"{D}/pbmc_eval_pca.npz"); return e["mean"], e["PCs"]
def to_eval(P100, C):
    """CellFlow output (train PCA-100 of held-out C) -> gene space (reconstruct_pca) -> paper eval PCA-30 (project_pca)."""
    b = np.load(f"{D}/pbmc_pca100_{C}_basis.npz"); mu, V = eval_space()
    return ((np.asarray(P100, np.float64) @ b["PCs"].T + b["mean"] - mu) @ V).astype(np.float32)
