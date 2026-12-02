import os
# navigo_cardiac.py - DESTINATION tests on the PUBLISHED NAVIGO cardiac reprogramming checkpoint (checkpoints/reprogramming/
# cardiac_reprogramming_checkpoint.pth, trained on fibroblasts + cardiomyocytes per their tutorial), plus an untrained network.
# Perturbation = theirs (factors held at 3x mean non-zero fibroblast level, 10 Euler steps t -> t+1, d = perturbed - unperturbed, Ms+Mu).
# Scaling: min-max over atlas fibroblasts + cardiomyocytes (the analogue of the scaling that made the neuron checkpoint behave;
# INFERRED, not documented for the cardiac checkpoint) - checked by a marker test (Gata4+Mef2c+Tbx5 should raise heart-muscle markers).
# Six target directions from the embryo atlas: mean(target type) - mean(fibroblasts), top 200 up / 200 down genes each.
# Score of a prediction on a direction = sign agreement (their metric).
# TEST A (factor sets, as in NAVIGO's 6-target benchmark): 52 subsets of the canonical factors of 6 cell types.
#   Rule A: destination-specific if the full Gata4+Mef2c+Tbx5 prediction scores highest on the cardiomyocyte direction (rank 1 of 6)
#   AND the AUROC separating cardiac sets from other sets is higher on the cardiomyocyte direction than on every other direction.
# TEST B (lab screen, Burridge/Romero 2023: 4,963 factor trios in human cardiac fibroblasts, % heart-muscle-like cells):
#   AUROC for efficiency > 5% per direction. Rule B: destination-specific if cardiomyocyte-minus-neuron AUROC has a paired
#   bootstrap 95% CI above 0 AND the cardiomyocyte direction ranks 1 of 6.
import sys, itertools, json, numpy as np, pandas as pd, torch, h5py
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
P = os.environ.get('FM_WORK', '.'); NAVIGO = os.environ.get('NAVIGO_REPO', 'Navigo-release'); sys.path[:0] = [NAVIGO, P]
import navigo
from navigo.model import MLPTimeGRN
from reprog_targets import target_mask, TARGETS
ATLAS = f'{NAVIGO}/data/interpolation/mouse_embryogenesis_aggregated_full_hvg_4000.h5ad'; dev = 'cuda'
TFS = {'cardiomyocyte': ['Gata4', 'Mef2c', 'Tbx5'], 'skeletal muscle': ['Myod1'], 'neuron': ['Ascl1', 'Pou3f2', 'Myt1l'],
       'hepatocyte': ['Hnf4a', 'Foxa1', 'Foxa2', 'Foxa3'], 'beta cell': ['Pdx1', 'Neurog3', 'Mafa'], 'endothelial': ['Etv2', 'Erg', 'Fli1', 'Foxc2']}
def dec(x): return np.array([v.decode() if isinstance(v, bytes) else v for v in x])
def cat(g, k): c = g[k]; return dec(c['categories'][:])[c['codes'][:]]
def read(f, rows):
    Ms, Mu = f['layers']['Ms'], f['layers']['Mu']; G = Ms.shape[1]; X = np.empty((len(rows), 2 * G), np.float32)
    for s0 in range(0, Ms.shape[0], 20000):
        m = (rows >= s0) & (rows < s0 + 20000)
        if m.any(): X[m, :G] = Ms[s0:s0 + 20000][rows[m] - s0]; X[m, G:] = Mu[s0:s0 + 20000][rows[m] - s0]
    return X
with h5py.File(ATLAS, 'r') as f:
    o = f['obs']; ct, traj = cat(o, 'cell_type'), cat(o, 'major_trajectory'); genes = cat(f['var'], 'gene_name') if 'gene_name' in f['var'] else dec(f['var']['_index'][:])
    tv = (o['time'][:] if isinstance(o['time'], h5py.Dataset) else cat(o, 'time')).astype(np.float32)
    fib = ct == 'Fibroblasts'; car = target_mask('cardiomyocyte', ct, traj)
    tr_rows = np.flatnonzero(fib | car); Xtr = read(f, tr_rows)
    TGT = {t: read(f, np.sort(np.random.default_rng(1).permutation(np.flatnonzero(target_mask(t, ct, traj)))[:5000])) for t in TARGETS}
    fr = np.flatnonzero(fib)
lo, hi = Xtr.min(0), Xtr.max(0); sc = lambda A: np.clip((A - lo) / np.maximum(hi - lo, 1e-7), 0, None)
G = len(genes); assert 2 * G == Xtr.shape[1]; E = lambda A: A[:, :G] + A[:, G:]
FX = sc(Xtr[np.isin(tr_rows, fr)]); FT = tv[tr_rows][np.isin(tr_rows, fr)]
sel = np.sort(np.random.default_rng(0).choice(len(FX), min(2000, len(FX)), replace=False)); Z0, ZT = FX[sel], FT[sel]
print(f'genes {G}, fibroblasts {len(FX):,} (using {len(Z0)}), cardiomyocytes {int(car.sum()):,}', flush=True)
fmean = E(FX).mean(0); AX = {}
for t in TARGETS:
    ex = E(sc(TGT[t])).mean(0) - fmean; o_ = np.argsort(ex); AX[t] = (o_[-200:], o_[:200])
gi = {g: i for i, g in reversed(list(enumerate(genes)))}
def load(p):
    m = MLPTimeGRN(input_dim=2 * G, hidden_1=5012, hidden_2=5012).to(dev)
    if p: m.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
    else: navigo.set_seed(0)
    return m.eval()
@torch.no_grad()
def ode(m, Z, t0, N, clamp=None):
    z = torch.tensor(Z, device=dev); ts = torch.tensor(t0, device=dev, dtype=torch.float32); dt = (1.0 / N)
    for s in range(N):
        vs, vu, *_ = m(torch.cat([z, (ts + s * dt).reshape(-1, 1)], 1))
        z[:, :G] = torch.clamp(z[:, :G] + dt * vs, min=0); z[:, G:] = torch.clamp(z[:, G:] + dt * vu, min=0)
        if clamp:
            for i, vs_, vu_ in clamp: z[:, i] = float(vs_); z[:, i + G] = float(vu_)
    return z.cpu().numpy()
def change(m, base, tfs):
    idx = [gi[g] for g in tfs]; clamp = []; Zp = Z0.copy()
    for i in idx:
        s_ = 3 * FX[:, i][FX[:, i] > 0].mean() if (FX[:, i] > 0).any() else 0.0; u_ = 3 * FX[:, i + G][FX[:, i + G] > 0].mean() if (FX[:, i + G] > 0).any() else 0.0
        Zp[:, i] = s_; Zp[:, i + G] = u_; clamp.append((i, s_, u_))
    ko = ode(m, Zp, ZT, 10, clamp); b_ = base.copy()
    for i in idx: ko[:, [i, i + G]] = 0; b_[:, [i, i + G]] = 0
    return E(ko).mean(0) - E(b_).mean(0)
def acc(d): return {t: ((d[u] > 0).mean() + (d[w] < 0).mean()) / 2 for t, (u, w) in AX.items()}
CM, FB = ['Myh6', 'Tnnt2', 'Actc1', 'Myl7', 'Nppa', 'Ryr2', 'Ttn', 'Myl4'], ['Col1a1', 'Col1a2', 'Col3a1', 'Dcn', 'Postn']
sets = [(t, c) for t, L in TFS.items() for r in range(1, len(L) + 1) for c in itertools.combinations(L, r) if all(g in gi for g in c)]
H2M = {'ASCL1': 'Ascl1', 'AKT1': 'Akt1', 'ESRRA': 'Esrra', 'ESRRG': 'Esrrg', 'ETS2': 'Ets2', 'FHL2': 'Fhl2', 'FOSL1': 'Fosl1', 'GATA4': 'Gata4', 'GATA6': 'Gata6',
       'HAND1': 'Hand1', 'HAND2': 'Hand2', 'HEY2': 'Hey2', 'ID1': 'Id1', 'IRX5': 'Irx5', 'MEF2C': 'Mef2c', 'MESP1': 'Mesp1', 'MITF': 'Mitf', 'MYOCD': 'Myocd',
       'NFYB': 'Nfyb', 'NKX2.5': 'Nkx2-5', 'NR2F1': 'Nr2f1', 'PBX1': 'Pbx1', 'SMAD6': 'Smad6', 'SMARCD3': 'Smarcd3', 'SNAI2': 'Snai2', 'SOX9': 'Sox9', 'SRF': 'Srf',
       'TBX20': 'Tbx20', 'TBX5': 'Tbx5', 'TCF21': 'Tcf21', 'ZFPM2': 'Zfpm2', 'ZNF281': 'Zfp281'}
B0 = pd.read_csv(f'{P}/screens/burridge2023/burridge_S7_combinations.csv')
okg = lambda t: t in H2M and H2M[t] in gi
B0['usable'] = [okg(a) and okg(b) and okg(c) for a, b, c in zip(B0.tf1, B0.tf2, B0.tf3)]; BU = B0[B0.usable].reset_index(drop=True)
print(f'Burridge trios scorable: {len(BU)} of {len(B0)}; of measured top 100: {int(B0.nlargest(100, "eff").usable.sum())}; Myocd in panel: {"Myocd" in gi}', flush=True)
out = {}
for name, path in [('authors cardiac checkpoint', f'{P}/checkpoints/reprogramming/cardiac_reprogramming_checkpoint.pth'), ('untrained network', None)]:
    m = load(path); base = ode(m, Z0, ZT, 10); res = dict(model=name)
    d = change(m, base, ['Gata4', 'Mef2c', 'Tbx5']); res['GMT_heart_markers_up'] = f"{sum(d[gi[g]] > 0 for g in CM if g in gi)}/{sum(g in gi for g in CM)}"
    res['GMT_fibro_markers_down'] = f"{sum(d[gi[g]] < 0 for g in FB if g in gi)}/{sum(g in gi for g in FB)}"; a = acc(d)
    res['GMT_score_by_direction'] = {k: round(float(v), 3) for k, v in a.items()}; res['GMT_cardio_rank_of_6'] = int(1 + sum(v > a['cardiomyocyte'] for v in a.values()))
    A = pd.DataFrame([acc(change(m, base, list(c))) for _, c in sets]); y = np.array([t == 'cardiomyocyte' for t, _ in sets])
    res['setA_auroc_cardio_sets_by_direction'] = {t: round(float(roc_auc_score(y, A[t])), 3) for t in TARGETS}
    rows = [acc(change(m, base, [H2M[a_], H2M[b_], H2M[c_]])) for a_, b_, c_ in zip(BU.tf1, BU.tf2, BU.tf3)]
    Bacc = pd.DataFrame(rows); yb = (BU.eff.values > 5)
    au = {t: float(roc_auc_score(yb, Bacc[t])) for t in TARGETS}; res['B_n'] = int(len(yb)); res['B_n_pos_eff>5'] = int(yb.sum())
    res['B_auroc_by_direction'] = {k: round(v, 3) for k, v in au.items()}; res['B_spearman_by_direction'] = {t: round(float(spearmanr(BU.eff, Bacc[t]).correlation), 3) for t in TARGETS}
    res['B_cardio_rank_of_6'] = int(1 + sum(v > au['cardiomyocyte'] for v in au.values()))
    g_ = np.random.default_rng(0); dif = []
    for _ in range(4000):
        ii = g_.integers(0, len(yb), len(yb))
        if yb[ii].all() or (~yb[ii]).all(): continue
        dif.append(roc_auc_score(yb[ii], Bacc.cardiomyocyte.values[ii]) - roc_auc_score(yb[ii], Bacc.neuron.values[ii]))
    res['B_cardio_minus_neuron'] = round(au['cardiomyocyte'] - au['neuron'], 3); res['B_cardio_minus_neuron_ci'] = [round(float(np.quantile(dif, q)), 3) for q in (.025, .975)]
    out[name] = res; print(json.dumps(res), flush=True); Bacc.assign(eff=BU.eff).to_csv(f'{P}/navigo_cardiac_{name.split()[0]}_burridge.csv', index=False)
json.dump(out, open(f'{P}/navigo_cardiac.json', 'w'), indent=1)
