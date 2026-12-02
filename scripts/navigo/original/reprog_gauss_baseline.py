import os
# Conditional closed-form baselines for the neuron TF-cocktail screen (no neural training).
# The screen scores only the MEAN change per cocktail (sign agreement on the top 200 up / 200 down fibroblast->neuron genes),
# so the Gaussian-OT map reduces to its mean part: predict m(condition) and take dm = m(cocktail) - m(fibroblast).
#   linear : ridge regression of all genes on the screen's TF genes over the atlas (fibroblasts + CNS neurons, training
#            scaling); cocktail = its TFs set to 3x their mean non-zero fibroblast level (as NAVIGO), dm = dt @ W
#   kernel : Nadaraya-Watson in TF space: m(t*) = sum_i w_i E_i, w_i ~ exp(-|t_i - t*|^2 / h^2), h = median TF distance
# Scored exactly as reprog_checks.py (paper direction, cocktail genes excluded, AUROC on all 144 and the headline 42 pairs,
# Ascl1+Brn2 marker check). NAVIGO numbers for comparison come from reprog_check_screen.csv (training scaling).
import os, sys, tempfile, shutil, numpy as np, pandas as pd, h5py
P = os.environ.get('FM_WORK', '.'); NAVIGO = os.environ.get('NAVIGO_REPO', 'Navigo-release'); sys.path.insert(0, NAVIGO)
import navigo.tl
D = f'{NAVIGO}/data'; FIB = f'{D}/shared/mouse_heart_fibroblasts.h5ad'; R = f'{D}/reprogramming'; EX = ['Pou3f4', 'Pou2f1', 'Pou2f3', 'Pou6f1']
ATLAS = f'{D}/interpolation/mouse_embryogenesis_aggregated_full_hvg_4000.h5ad'
def dec(x): return np.array([v.decode() if isinstance(v, bytes) else v for v in x])
def cat(g, k): c = g[k]; return dec(c['categories'][:])[c['codes'][:]]
with h5py.File(ATLAS, 'r') as f:
    ct, traj = cat(f['obs'], 'cell_type'), cat(f['obs'], 'major_trajectory')
    genes = cat(f['var'], 'gene_name') if 'gene_name' in f['var'] else dec(f['var']['_index'][:])
    rows = np.flatnonzero((ct == 'Fibroblasts') | (traj == 'CNS_neurons')); Ms, Mu = f['layers']['Ms'], f['layers']['Mu']; G = Ms.shape[1]
    X = np.empty((len(rows), 2 * G), np.float32)
    for s0 in range(0, Ms.shape[0], 20000):
        m = (rows >= s0) & (rows < s0 + 20000)
        if m.any(): X[m, :G] = Ms[s0:s0 + 20000][rows[m] - s0]; X[m, G:] = Mu[s0:s0 + 20000][rows[m] - s0]
X = (X - X.min(0)) / np.maximum(X.max(0) - X.min(0), 1e-7); E = X[:, :G] + X[:, G:]; del X
isfib = ct[rows] == 'Fibroblasts'; gi = {g: i for i, g in reversed(list(enumerate(genes)))}
cocktails = [ln.strip() for ln in open(f'{R}/neuron_screen_targets.csv') if ln.strip()]
tfs = sorted({g for c in cocktails for g in c.split(',')}); ti = np.array([gi[g] for g in tfs])
print(f'cells {len(rows):,} (fibroblasts {isfib.sum():,}) | {len(cocktails)} cocktails over {len(tfs)} TFs', flush=True)

ex = pd.Series(E[~isfib].mean(0) - E[isfib].mean(0), index=genes); ex = ex[~ex.index.duplicated()]
up, down = ex.nlargest(200).index, ex.nsmallest(200).index
neur, fibr = ['Stmn2', 'Elavl4', 'Syt1', 'Snap25', 'Rbfox3', 'Gap43', 'Nefm', 'Tubb3', 'Map2', 'Dcx'], ['Col1a1', 'Col1a2', 'Col3a1', 'Dcn', 'Postn']
Ef = E[isfib]; t_fib = Ef[:, ti]                                   # fibroblast TF levels (cells x k)
def cocktail_tf(c):                                                 # TF vector after the cocktail: 3x mean non-zero level, per cell
    t = t_fib.copy()
    for g in c.split(','):
        j = tfs.index(g); v = Ef[:, gi[g]]; t[:, j] = 3 * v[v > 0].mean() if (v > 0).any() else 0.0
    return t

# --- linear: E = c + T W, ridge
T_all = E[:, ti]; mu_t, mu_e = T_all.mean(0), E.mean(0); Tc = T_all - mu_t
lam = 1e-3 * np.trace(Tc.T @ Tc) / len(tfs)
W = np.linalg.solve(Tc.T @ Tc + lam * np.eye(len(tfs)), Tc.T @ (E - mu_e))      # k x G
def linear_dm(c): return ((cocktail_tf(c) - t_fib) @ W).mean(0)

# --- kernel: Nadaraya-Watson in TF space
rng = np.random.default_rng(0); sub = rng.choice(len(E), min(30000, len(E)), replace=False); Ts, Es = T_all[sub], E[sub]
h = np.median(np.linalg.norm(Ts[rng.choice(len(Ts), 2000)][:, None] - Ts[rng.choice(len(Ts), 2000)][None], axis=2))
def nw(tq):                                                         # mean prediction for query TF vectors (q x k) -> q x G
    out = []
    for i in range(0, len(tq), 256):
        d2 = ((tq[i:i + 256, None, :] - Ts[None]) ** 2).sum(2); w = np.exp(-d2 / h ** 2); w /= w.sum(1, keepdims=True) + 1e-12
        out.append(w @ Es)
    return np.concatenate(out)
base_q = rng.choice(len(Ef), min(500, len(Ef)), replace=False)     # 500 fibroblasts as queries
base_nw = nw(t_fib[base_q]).mean(0)
def kernel_dm(c): return nw(cocktail_tf(c)[base_q]).mean(0) - base_nw

def score(name, dm_fn):
    cols = {}
    for c in cocktails:
        dm = pd.Series(dm_fn(c), index=genes).copy()
        for g in c.split(','): dm[g] = 0.0                           # cocktail genes excluded, as NAVIGO does
        cols['_'.join(c.split(','))] = dm
    pr = pd.DataFrame(cols); pr = pr[~pr.index.duplicated()]
    mt = pd.DataFrame({'up_accuracy': (pr.loc[up] > 0).mean(), 'down_accuracy': (pr.loc[down] < 0).mean()}); mt['avg_accuracy'] = mt.mean(1)
    out = f'{P}/.cache/m_{name}.csv'; mt.to_csv(out); t = tempfile.mkdtemp(dir=f'{P}/.cache')
    s = navigo.tl.evaluate_reprogramming_screen(FIB, t, out, f'{R}/neuron_screen_groundtruth.csv', t, exclude_genes=EX)['summary']; shutil.rmtree(t)
    col = pr['Pou3f2_Ascl1']
    return dict(model=name, auroc_all=float(s[(s.threshold == 0) & (s.min_expr == 0)].overall_auc.iloc[0]),
                auroc_headline=float(s[(s.threshold == 0.8) & (s.min_expr == 0.01)].overall_auc.iloc[0]),
                neuron_markers_up=f"{int((col.reindex(neur).dropna() > 0).sum())}/{int(col.reindex(neur).notna().sum())}",
                fibro_markers_down=f"{int((col.reindex(fibr).dropna() < 0).sum())}/{int(col.reindex(fibr).notna().sum())}")
res = [score('linear (ridge on TF levels)', linear_dm), score('kernel (Nadaraya-Watson in TF space)', kernel_dm)]
prev = pd.read_csv(f'{P}/reprog_check_screen.csv'); prev = prev[prev.input == 'atlas fibroblasts']
for _, r in prev.iterrows(): res.append(dict(model=f'NAVIGO: {r.model}', auroc_all=r.auroc_all, auroc_headline=r.auroc_headline, neuron_markers_up=r.neuron_markers_up, fibro_markers_down=r.fibro_markers_down))
df = pd.DataFrame(res); df.to_csv(f'{P}/reprog_gauss_baseline.csv', index=False); pd.set_option('display.width', 200); print(df.round(3).to_string())
