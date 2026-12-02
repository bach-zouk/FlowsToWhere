import os
# nvrc_screen2x2.py - symmetric NAVIGO-checkpoint vs closed-form ridge on the Tsunemoto pair screen, both scoring directions.
# Prediction sources (predicted mean change per cocktail, cocktail genes set to 0, Ms+Mu):
#   NAV_rel : released checkpoint run through NAVIGO's own run_perturbation_inference (inputs min-max scaled over the
#             heart-file fibroblasts ALONE). Reused from flow_matching/tfscreen_pred_authors_checkpoint.csv (job 37767501).
#   NAV_trn : released checkpoint, inputs scaled as in training (min-max over atlas fibroblasts + CNS neurons). Re-run here
#             with the code of reprog_checks.py check 2 (atlas fibroblasts).
#   RDG_trn : ridge of reprog_gauss_baseline.py, unchanged (lambda = 1e-3 * trace(Tc'Tc)/k, no tuning), training scaling.
#   RDG_rel : same ridge weights W, but the fibroblast inputs scaled over heart-file fibroblasts alone (the analogue of
#             NAVIGO's released-code scaling mismatch for a linear model).
# Scoring (identical code for all four): avg sign agreement with the top-200 up / 200 down fibroblast->CNS-neuron genes
#   forward = avg_accuracy ; reverse = 1 - avg_accuracy (tfscreen_flip.py, the step that reproduced 0.764)
#   AUROC by navigo.tl.evaluate_reprogramming_screen (official) and re-derived per pair for the paired bootstrap.
import os, sys, json, tempfile, shutil, numpy as np, pandas as pd, h5py
from sklearn.metrics import roc_auc_score
P = os.environ.get('FM_WORK', '.'); O = f'{P}/fm_audit/navigo_recheck'; NAVIGO = os.environ.get('NAVIGO_REPO', 'Navigo-release')
sys.path.insert(0, NAVIGO)
import navigo, navigo.tl
SMOKE = bool(os.environ.get('SMOKE')); TAG = 'smoke' if SMOKE else 'full'
D = f'{NAVIGO}/data'; FIB = f'{D}/shared/mouse_heart_fibroblasts.h5ad'; R = f'{D}/reprogramming'; EX = ['Pou3f4', 'Pou2f1', 'Pou2f3', 'Pou6f1']
ATLAS = f'{D}/interpolation/mouse_embryogenesis_aggregated_full_hvg_4000.h5ad'
def dec(x): return np.array([v.decode() if isinstance(v, bytes) else v for v in x])
def cat(g, k): c = g[k]; return dec(c['categories'][:])[c['codes'][:]]
def tcol(o): return o['time'][:].astype(np.float32) if isinstance(o['time'], h5py.Dataset) else cat(o, 'time').astype(np.float32)
def read(f, rows):
    Ms, Mu = f['layers']['Ms'], f['layers']['Mu']; G = Ms.shape[1]; X = np.empty((len(rows), 2 * G), np.float32)
    for s0 in range(0, Ms.shape[0], 20000):
        m = (rows >= s0) & (rows < s0 + 20000)
        if m.any(): X[m, :G] = Ms[s0:s0 + 20000][rows[m] - s0]; X[m, G:] = Mu[s0:s0 + 20000][rows[m] - s0]
    return X
with h5py.File(ATLAS, 'r') as f:
    ct, traj = cat(f['obs'], 'cell_type'), cat(f['obs'], 'major_trajectory'); tv = tcol(f['obs'])
    genes = cat(f['var'], 'gene_name') if 'gene_name' in f['var'] else dec(f['var']['_index'][:])
    rows = np.flatnonzero((ct == 'Fibroblasts') | (traj == 'CNS_neurons')); Xraw = read(f, rows)
with h5py.File(FIB, 'r') as f:
    hct = cat(f['obs'], 'cell_type'); hr = np.flatnonzero(hct == 'Fibroblasts'); Hraw = read(f, hr)
    hgenes = cat(f['var'], 'gene_name') if 'gene_name' in f['var'] else dec(f['var']['_index'][:])
assert (hgenes == genes).all(), 'gene order differs between atlas and heart file'
lo, hi = Xraw.min(0), Xraw.max(0)
X = np.clip((Xraw - lo) / np.maximum(hi - lo, 1e-7), 0, None); del Xraw           # training scaling (as reprog_checks.py)
T = tv[rows]; isfib = ct[rows] == 'Fibroblasts'; G = X.shape[1] // 2; Esum = lambda A: A[:, :G] + A[:, G:]
Hrel = (Hraw - Hraw.min(0)) / (Hraw.max(0) - Hraw.min(0) + 1e-7)                  # released-code scaling (_minmax_normalize)
print(f'atlas cells {len(rows):,} (fibroblasts {isfib.sum():,}); heart-file fibroblasts {len(hr):,}; genes {G}; duplicated gene names {int(pd.Index(genes).duplicated().sum())}', flush=True)
cocktails = [ln.strip() for ln in open(f'{R}/neuron_screen_targets.csv') if ln.strip()]
if SMOKE: cocktails = cocktails[:4]
gi = {g: i for i, g in reversed(list(enumerate(genes)))}
keepg = ~pd.Index(genes).duplicated(); gx = genes[keepg]
ex = pd.Series(Esum(X[~isfib]).mean(0) - Esum(X[isfib]).mean(0), index=genes); ex = ex[~ex.index.duplicated()]
up, down = ex.nlargest(200).index, ex.nsmallest(200).index
print(f'{len(cocktails)} cocktails', flush=True)
preds = {}

# ---------- ridge (reprog_gauss_baseline.py, unchanged) ----------
E = Esum(X)
cock_all = [ln.strip() for ln in open(f'{R}/neuron_screen_targets.csv') if ln.strip()]
tfs = sorted({g for c in cock_all for g in c.split(',')}); ti = np.array([gi[g] for g in tfs])
T_all = E[:, ti]; mu_t, mu_e = T_all.mean(0), E.mean(0); Tc = T_all - mu_t
lam = 1e-3 * np.trace(Tc.T @ Tc) / len(tfs)
W = np.linalg.solve(Tc.T @ Tc + lam * np.eye(len(tfs)), Tc.T @ (E - mu_e))
print(f'ridge: {len(tfs)} TF inputs, lambda = {lam:.6g} (= 1e-3 * trace/k), W {W.shape}', flush=True)
def ridge_pred(Ef):
    t_fib = Ef[:, ti]; cols = {}
    for c in cocktails:
        t = t_fib.copy()
        for g in c.split(','):
            j = tfs.index(g); v = Ef[:, gi[g]]; t[:, j] = 3 * v[v > 0].mean() if (v > 0).any() else 0.0
        dm = pd.Series(((t - t_fib) @ W).mean(0), index=genes).copy()
        for g in c.split(','): dm[g] = 0.0
        cols['_'.join(c.split(','))] = dm
    pr = pd.DataFrame(cols); return pr[~pr.index.duplicated()]
preds['RDG_trn'] = ridge_pred(E[isfib]); preds['RDG_rel'] = ridge_pred(Esum(Hrel)); del E, T_all, Tc

# ---------- NAVIGO released scaling: saved predictions ----------
sv = pd.read_csv(f'{P}/tfscreen_pred_authors_checkpoint.csv', index_col=0)
sv.columns = ['_'.join(c.replace(',', '_').split('_')) for c in sv.columns]; sv = sv[~sv.index.duplicated()]
want = ['_'.join(c.split(',')) for c in cocktails]; print('saved released-scaling predictions:', sv.shape, '| cocktails missing from it:', [w for w in want if w not in sv.columns], flush=True)
preds['NAV_rel'] = sv.reindex(gx)[want]

NPZ = f'{O}/nvrc_{TAG}_pred_change.npz'
if os.path.exists(NPZ):
    zz = np.load(NPZ, allow_pickle=True); preds = {k: pd.DataFrame(zz[k], index=zz['genes'].astype(str), columns=zz['cocktails'].astype(str)) for k in ['RDG_trn', 'RDG_rel', 'NAV_rel', 'NAV_trn']}
    print('reusing saved predicted changes', NPZ, flush=True)
RERUN = 'NAV_trn' not in preds
# ---------- NAVIGO training scaling: re-run (reprog_checks.py check 2, atlas fibroblasts) ----------
import torch
if not RERUN: cocktails_run = []
else: cocktails_run = cocktails
from navigo.model import MLPTimeGRN
dev = 'cuda'
if RERUN:
    print('GPU', torch.cuda.get_device_name(0), flush=True)
    m = MLPTimeGRN(input_dim=2 * G, hidden_1=5012, hidden_2=5012).to(dev)
    m.load_state_dict(torch.load(f'{P}/checkpoints/reprogramming/neural_reprogramming_checkpoint.pth', map_location=dev, weights_only=True)); m.eval()
@torch.no_grad()
def ode(Z, t0, t1, N, clamp=None):
    z = torch.tensor(Z, device=dev); ts = torch.tensor(t0, device=dev, dtype=torch.float32).expand(len(z)).clone(); te = torch.tensor(t1, device=dev, dtype=torch.float32).expand(len(z)).clone()
    dt = ((te - ts) / N).unsqueeze(1)
    for s in range(N):
        vs, vu, *_ = m(torch.cat([z, (s * (te - ts) / N + ts).reshape(-1, 1)], 1))
        z[:, :G] = torch.clamp(z[:, :G] + dt * vs, min=0); z[:, G:] = torch.clamp(z[:, G:] + dt * vu, min=0)
        if clamp:
            for i, vs_, vu_ in clamp: z[:, i] = float(vs_); z[:, i + G] = float(vu_)
    return z.cpu().numpy()
Z, ZT = X[isfib], T[isfib]; base = ode(Z, ZT, ZT + 1, 10) if RERUN else None; cols = {}
for k, c in enumerate(cocktails_run):
    idx = [gi[g] for g in c.split(',')]; clamp = []; Zp = Z.copy()
    for i in idx:
        s_ = 3 * Zp[:, i][Zp[:, i] > 0].mean() if (Zp[:, i] > 0).any() else 0.0; u_ = 3 * Zp[:, i + G][Zp[:, i + G] > 0].mean() if (Zp[:, i + G] > 0).any() else 0.0
        Zp[:, i] = s_; Zp[:, i + G] = u_; clamp.append((i, s_, u_))
    ko = ode(Zp, ZT, ZT + 1, 10, clamp); b_ = base.copy()
    for i in idx: ko[:, [i, i + G]] = 0; b_[:, [i, i + G]] = 0
    d = ko.mean(0) - b_.mean(0); cols['_'.join(c.split(','))] = pd.Series(d[:G] + d[G:], index=genes)
    if k % 40 == 0: print(f'  NAVIGO training-scaling cocktail {k}/{len(cocktails)}', flush=True)
if RERUN:
    pr = pd.DataFrame(cols); preds['NAV_trn'] = pr[~pr.index.duplicated()]
    np.savez_compressed(NPZ, genes=np.array(gx), cocktails=np.array(want), up=np.array(up), down=np.array(down), **{k: v.reindex(gx)[want].values.astype(np.float32) for k, v in preds.items()})
# cross-check against the vectors saved by navigo_dest.py (same procedure, job of 2026-11-02)
try:
    z = np.load(f'{P}/navigo_dest_authors_dvec.npz', allow_pickle=True); zk = [f'{a}_{b}' for a, b in zip(z['pou'].astype(str), z['bhlh'].astype(str))]
    zg = z['genes_x'].astype(str); A = pd.DataFrame(z['d'].T, index=zg, columns=zk); cm = [c for c in want if c in A.columns]
    B = preds['NAV_trn'].reindex(zg)[cm].values; A = A[cm].values
    print(f'cross-check vs navigo_dest_authors_dvec.npz: {len(cm)} common cocktails, max abs diff {np.abs(A - B).max():.3g}, min per-cocktail r {min(np.corrcoef(A[:, j], B[:, j])[0, 1] for j in range(len(cm))):.6f}', flush=True)
except Exception as e: print('cross-check skipped:', repr(e), flush=True)

# ---------- scoring: one function for everything ----------
acc = {}
for k, pr in preds.items():
    a = (((pr.loc[up] > 0).sum() + (pr.loc[down] < 0).sum()) / 400).round(10); acc[k] = a;   # exact multiples of 1/400: true ties stay ties
    print(k, 'mean accuracy', round(float(a.mean()), 4), 'NaN', int(a.isna().sum()), flush=True)
ship = pd.read_csv(f'{R}/neuron_screen_metrics.csv', index_col=0, float_precision='round_trip')['avg_accuracy']
def official(series):
    out = f'{O}/tmpwork/m_{os.getpid()}.csv'; pd.DataFrame({'avg_accuracy': series}).to_csv(out); t = tempfile.mkdtemp(dir=f'{O}/tmpwork')
    s = navigo.tl.evaluate_reprogramming_screen(FIB, t, out, f'{R}/neuron_screen_groundtruth.csv', t, thresholds=[0, 0.8], min_expr_values=[0, 0.01], exclude_genes=EX)['summary']
    shutil.rmtree(t); os.remove(out); return {(float(r.threshold), float(r.min_expr)): float(r.overall_auc) for r in s.itertuples()}
# per-pair re-derivation of the official selection (tl.py lines 993-1049)
gt = pd.read_csv(f'{R}/neuron_screen_groundtruth.csv', index_col=0); gt = gt[~gt.index.isin(EX)]
expr = pd.Series(Esum(Hrel).mean(0), index=genes); expr = expr[~expr.index.duplicated()]
SETS = {'all (thr 0, min_expr 0)': (0.0, 0.0), 'headline (thr 0.8, min_expr 0.01)': (0.8, 0.01)}
ref = np.load(f'{P}/cond_fm_navall_scr_tw_r100_s0_tsunemoto_dvec.npz', allow_pickle=True)
P176 = pd.DataFrame(dict(p=ref['pou'].astype(str), b=ref['bhlh'].astype(str), e=ref['eff'].astype(float))).drop_duplicates(['p', 'b'])
SETS['176 pairs, positive = efficiency > 0 (navigo_neural_bench.py set; not NAVIGO eval code)'] = (None, None)
def pairs_of(thr, me):
    if thr is None: return [(r.p, r.b, bool(r.e > 0), float(r.e)) for r in P176.itertuples()]
    ok = lambda g: g in expr.index and expr[g] >= me
    return [(p, b, bool(gt.at[p, b] > thr), float(gt.at[p, b])) for p in gt.index if ok(p) for b in gt.columns if ok(b)]
if SMOKE:
    print('SMOKE ok: predictions built for', {k: v.shape for k, v in preds.items()}); print({k: v.round(4).to_dict() for k, v in acc.items()}); sys.exit(0)
rng = np.random.default_rng(0); res = dict(ridge_lambda=float(lam), ridge_lambda_rule='1e-3 * trace(Tc.T Tc) / k (reprog_gauss_baseline.py, fixed, not tuned on screen)', n_tf_inputs=len(tfs), sets={})
allrows = []; OFF = {}
for sname, (thr, me) in SETS.items():
    pr_ = pairs_of(thr, me); keys = [f'{p}_{b}' for p, b, _, _ in pr_]; y = np.array([q[2] for q in pr_])
    sc = {k: acc[k].reindex(keys).values for k in acc}; sc['NAV_shipped_table'] = ship.reindex(keys).values
    if np.isnan(sc['NAV_shipped_table']).any(): print('shipped table lacks', int(np.isnan(sc['NAV_shipped_table']).sum()), 'pairs of this set -> dropped for this set'); del sc['NAV_shipped_table']
    assert not any(np.isnan(v).any() for v in sc.values()), 'missing score for a scoreable pair'
    S = dict(threshold=thr, min_expr=me, n_pairs=len(y), n_pos=int(y.sum()), n_weak_positive_counted_negative=int(sum((q[3] > 0) and not q[2] for q in pr_)), auroc={}, diff={})
    for k, v in sc.items():
        fwd = roc_auc_score(y, v); rev = roc_auc_score(y, 1 - v)
        if thr is None: pass
        elif k != 'NAV_shipped_table':
            of = official(acc[k])[(thr, me)]; orv = official(1 - acc[k])[(thr, me)]
            assert abs(of - fwd) < 5e-4 and abs(orv - rev) < 5e-4, (k, of, fwd, orv, rev)
            OFF[(sname, k)] = dict(official_forward=of, official_reverse=orv)
        else:
            of = official(ship)[(thr, me)]; assert abs(of - fwd) < 5e-4, (of, fwd); OFF[(sname, k)] = dict(official_forward=of)
        S['auroc'][k] = dict(forward=float(fwd), reverse=float(rev), **OFF.get((sname, k), {}))
    B = 10000; bs = {k: [] for k in sc}; n = len(y)
    for _ in range(B):
        ii = rng.integers(0, n, n)
        if y[ii].all() or (~y[ii]).all(): continue
        for k, v in sc.items(): bs[k].append(roc_auc_score(y[ii], v[ii]))
    bs = {k: np.array(v) for k, v in bs.items()}; ci = lambda a: [float(np.quantile(a, .025)), float(np.quantile(a, .975))]
    for k in sc: S['auroc'][k]['forward_ci'] = ci(bs[k]); S['auroc'][k]['reverse_ci'] = ci(1 - bs[k])
    # linear minus NAVIGO, same direction for both. (label, ridge source, navigo source, direction)
    CMP = [('forward | training scaling both (paper claim)', 'RDG_trn', 'NAV_trn', +1),
           ('reverse | training scaling both', 'RDG_trn', 'NAV_trn', -1),
           ('reverse | released-code scaling both (protocol that gives 0.764)', 'RDG_rel', 'NAV_rel', -1),
           ('forward | released-code scaling both', 'RDG_rel', 'NAV_rel', +1),
           ('reverse | ridge training scaling vs NAVIGO released scaling', 'RDG_trn', 'NAV_rel', -1),
           ('forward | ridge training scaling vs NAVIGO released scaling', 'RDG_trn', 'NAV_rel', +1),
           ('ridge forward (training scaling) vs NAVIGO reverse (released scaling) = each at its best', 'RDG_trn', 'NAV_rel', 0),
           ('reverse | ridge training scaling vs shipped table as-is', 'RDG_trn', 'NAV_shipped_table', 2)]
    for lab, a, b, d in CMP:
        if a not in sc or b not in sc: continue
        if d == +1: pt = S['auroc'][a]['forward'] - S['auroc'][b]['forward']; bb = bs[a] - bs[b]
        elif d == -1: pt = S['auroc'][a]['reverse'] - S['auroc'][b]['reverse']; bb = (1 - bs[a]) - (1 - bs[b])
        elif d == 0: pt = S['auroc'][a]['forward'] - S['auroc'][b]['reverse']; bb = bs[a] - (1 - bs[b])
        else: pt = S['auroc'][a]['reverse'] - S['auroc'][b]['forward']; bb = (1 - bs[a]) - bs[b]
        S['diff'][lab] = dict(linear=a, navigo=b, linear_minus_navigo=float(pt), ci95=ci(bb), n_boot=int(len(bb)))
    res['sets'][sname] = S
    for (p, b, lab_, e), kk in zip(pr_, keys): allrows.append(dict(set=sname, pair=kk, efficiency=e, label=int(lab_), **{k: float(v[keys.index(kk)]) for k, v in sc.items()}))
    print('\n==', sname, f"n={S['n_pairs']} pos={S['n_pos']} weak-pos-as-neg={S['n_weak_positive_counted_negative']}")
    print(pd.DataFrame(S['auroc']).T.to_string()); print(pd.DataFrame(S['diff']).T[['linear', 'navigo', 'linear_minus_navigo', 'ci95']].to_string(), flush=True)
res['spearman_scores_all_pairs'] = pd.DataFrame(allrows).query("set.str.startswith('all')", engine='python')[['RDG_trn', 'RDG_rel', 'NAV_trn', 'NAV_rel', 'NAV_shipped_table']].corr(method='spearman').round(4).to_dict()
pd.DataFrame(allrows).to_csv(f'{O}/nvrc_full_per_pair_scores.csv', index=False); json.dump(res, open(f'{O}/nvrc_full_summary.json', 'w'), indent=1)
print('\nspearman of per-pair forward accuracies (all pairs):\n', pd.DataFrame(res['spearman_scores_all_pairs']).to_string()); print('DONE')
