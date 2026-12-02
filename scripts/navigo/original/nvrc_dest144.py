import os
# nvrc_dest144.py - destination test of the released NAVIGO neuron checkpoint on NAVIGO's own screen set (144 pairs) and on the
# 176-pair set, forward scoring, training-consistent scaling (min-max over atlas fibroblasts + CNS_neurons), ALL 6,711 fibroblasts.
# Trained predictions: reused from nvrc_full_pred_change.npz (NAV_trn, job 38575595). Untrained network: same architecture,
# run here for seeds 0-4 (seed set BEFORE construction). Directions: mean(target cells) - mean(fibroblasts), all cells of each
# reprog_targets target, top 200 up / 200 down; sensitivity: the 5,000-cell subsample of navigo_neural_bench.py (rng seed 1).
import os, sys, json, numpy as np, pandas as pd, h5py
from sklearn.metrics import roc_auc_score
P = os.environ.get('FM_WORK', '.'); O = f'{P}/fm_audit/navigo_recheck'; NAVIGO = os.environ.get('NAVIGO_REPO', 'Navigo-release')
sys.path[:0] = [NAVIGO, P]
import navigo, torch
from navigo.model import MLPTimeGRN
from reprog_targets import target_mask, TARGETS
SMOKE = bool(os.environ.get('SMOKE')); TAG = 'smoke' if SMOKE else 'full'; SEEDS = [0] if SMOKE else [0, 1, 2, 3, 4]
R = f'{NAVIGO}/data/reprogramming'; EX = ['Pou3f4', 'Pou2f1', 'Pou2f3', 'Pou6f1']
ATLAS = f'{NAVIGO}/data/interpolation/mouse_embryogenesis_aggregated_full_hvg_4000.h5ad'
def dec(x): return np.array([v.decode() if isinstance(v, bytes) else v for v in x])
def cat(g, k): c = g[k]; return dec(c['categories'][:])[c['codes'][:]]
def read(f, rows):
    Ms, Mu = f['layers']['Ms'], f['layers']['Mu']; G = Ms.shape[1]; X = np.empty((len(rows), 2 * G), np.float32)
    for s0 in range(0, Ms.shape[0], 20000):
        m = (rows >= s0) & (rows < s0 + 20000)
        if m.any(): X[m, :G] = Ms[s0:s0 + 20000][rows[m] - s0]; X[m, G:] = Mu[s0:s0 + 20000][rows[m] - s0]
    return X
zz = np.load(f'{O}/nvrc_full_pred_change.npz', allow_pickle=True); gx = zz['genes'].astype(str); cks = zz['cocktails'].astype(str)
with h5py.File(ATLAS, 'r') as f:
    o = f['obs']; ct, traj = cat(o, 'cell_type'), cat(o, 'major_trajectory'); genes = cat(f['var'], 'gene_name') if 'gene_name' in f['var'] else dec(f['var']['_index'][:])
    tv = (o['time'][:] if isinstance(o['time'], h5py.Dataset) else cat(o, 'time')).astype(np.float32)
    fib = ct == 'Fibroblasts'; rows = np.flatnonzero(fib | (traj == 'CNS_neurons')); X = read(f, rows)
    lo, hi = X.min(0), X.max(0); sc = lambda A: np.clip((A - lo) / np.maximum(hi - lo, 1e-7), 0, None)
    G = len(genes); Es = lambda A: A[:, :G] + A[:, G:]; keepg = ~pd.Index(genes).duplicated(); assert (genes[keepg] == gx).all()
    isf = fib[rows]; Z = sc(X[isf]); ZT = tv[rows][isf]; fmean = Es(Z).mean(0); del X
    AX = {}; ncell = {}
    for t in TARGETS:
        tr = np.flatnonzero(target_mask(t, ct, traj)); ncell[t] = int(len(tr)); s = np.zeros(G); 
        for i in range(0, len(tr), 20000): s += Es(sc(read(f, tr[i:i + 20000]))).sum(0, dtype=np.float64)
        sub = np.sort(np.random.default_rng(1).permutation(tr)[:5000]); msub = Es(sc(read(f, sub))).mean(0)
        for nm, mean in [('all', s / len(tr)), ('sub5000', msub)]:
            ex = pd.Series((mean - fmean)[keepg], index=gx); AX[(nm, t)] = (ex.nlargest(200).index.values, ex.nsmallest(200).index.values)
print('cells per target:', ncell, '| fibroblasts', int(isf.sum()), flush=True)
if 'up' in zz.files: print('neuron axis identical to the gene sets of nvrc_screen2x2.py:', set(AX[('all', 'neuron')][0]) == set(zz['up'].astype(str)) and set(AX[('all', 'neuron')][1]) == set(zz['down'].astype(str)), flush=True)
cocktails = [ln.strip() for ln in open(f'{R}/neuron_screen_targets.csv') if ln.strip()]; assert ['_'.join(c.split(',')) for c in cocktails] == list(cks)
if SMOKE: cocktails = cocktails[:4]
gi = {g: i for i, g in reversed(list(enumerate(genes)))}; dev = 'cuda'; print('GPU', torch.cuda.get_device_name(0), flush=True)
@torch.no_grad()
def ode(m, Z, t0, t1, N, clamp=None):
    z = torch.tensor(Z, device=dev); ts = torch.tensor(t0, device=dev, dtype=torch.float32).expand(len(z)).clone(); te = torch.tensor(t1, device=dev, dtype=torch.float32).expand(len(z)).clone()
    dt = ((te - ts) / N).unsqueeze(1)
    for s in range(N):
        vs, vu, *_ = m(torch.cat([z, (s * (te - ts) / N + ts).reshape(-1, 1)], 1))
        z[:, :G] = torch.clamp(z[:, :G] + dt * vs, min=0); z[:, G:] = torch.clamp(z[:, G:] + dt * vu, min=0)
        if clamp:
            for i, vs_, vu_ in clamp: z[:, i] = float(vs_); z[:, i + G] = float(vu_)
    return z.cpu().numpy()
def run(m):
    base = ode(m, Z, ZT, ZT + 1, 10); out = []
    for c in cocktails:
        idx = [gi[g] for g in c.split(',')]; clamp = []; Zp = Z.copy()
        for i in idx:
            s_ = 3 * Zp[:, i][Zp[:, i] > 0].mean() if (Zp[:, i] > 0).any() else 0.0; u_ = 3 * Zp[:, i + G][Zp[:, i + G] > 0].mean() if (Zp[:, i + G] > 0).any() else 0.0
            Zp[:, i] = s_; Zp[:, i + G] = u_; clamp.append((i, s_, u_))
        ko = ode(m, Zp, ZT, ZT + 1, 10, clamp); b_ = base.copy()
        for i in idx: ko[:, [i, i + G]] = 0; b_[:, [i, i + G]] = 0
        d = ko.mean(0) - b_.mean(0); out.append((d[:G] + d[G:])[keepg])
    return np.stack(out).astype(np.float32)                      # cocktails x genes
PRED = {'trained': zz['NAV_trn'].T[:len(cocktails)]}
UN = f'{O}/nvrc_dest_{TAG}_untrained_pred.npz'
if os.path.exists(UN): u = np.load(UN); PRED.update({k: u[k] for k in u.files})
else:
    for sd in SEEDS:
        navigo.set_seed(sd); m = MLPTimeGRN(input_dim=2 * G, hidden_1=5012, hidden_2=5012).to(dev).eval(); PRED[f'untrained_seed{sd}'] = run(m); print('untrained seed', sd, 'done', flush=True)
    np.savez_compressed(UN, **{k: v for k, v in PRED.items() if k != 'trained'})
if SMOKE:
    m = MLPTimeGRN(input_dim=2 * G, hidden_1=5012, hidden_2=5012).to(dev); m.load_state_dict(torch.load(f'{P}/checkpoints/reprogramming/neural_reprogramming_checkpoint.pth', map_location=dev, weights_only=True))
    print('SMOKE: trained re-run vs saved, max abs diff', float(np.abs(run(m.eval()) - PRED['trained']).max()))
gpos = {g: i for i, g in enumerate(gx)}
def accs(D, ax): u, w = AX[ax]; u = [gpos[g] for g in u]; w = [gpos[g] for g in w]; return np.round(((D[:, u] > 0).sum(1) + (D[:, w] < 0).sum(1)) / 400, 10)
ACC = {(k, ax): accs(D, ax) for k, D in PRED.items() for ax in AX}
# saved untrained vectors of navigo_dest.py (unseeded init, 176 pairs) as an extra reference
zu = np.load(f'{P}/navigo_dest_untrained_dvec.npz', allow_pickle=True); zuk = [f'{a}_{b}' for a, b in zip(zu['pou'].astype(str), zu['bhlh'].astype(str))]; assert (zu['genes_x'].astype(str) == gx).all()
if SMOKE: print({k: v.tolist() for k, v in ACC.items() if k[1] == ('all', 'neuron')}); sys.exit(0)
gt = pd.read_csv(f'{R}/neuron_screen_groundtruth.csv', index_col=0); gt = gt[~gt.index.isin(EX)]
ref = np.load(f'{P}/cond_fm_navall_scr_tw_r100_s0_tsunemoto_dvec.npz', allow_pickle=True)
P176 = pd.DataFrame(dict(p=ref['pou'].astype(str), b=ref['bhlh'].astype(str), e=ref['eff'].astype(float))).drop_duplicates(['p', 'b'])
SETS = {'144 (NAVIGO evaluation set)': [(f'{p}_{b}', float(gt.at[p, b])) for p in gt.index for b in gt.columns], '176 (navigo_neural_bench set)': [(f'{r.p}_{r.b}', r.e) for r in P176.itertuples()]}
print('144 pairs inside the 176:', len({k for k, _ in SETS['144 (NAVIGO evaluation set)']} & {k for k, _ in SETS['176 (navigo_neural_bench set)']}), '| 176 pairs present in navigo_dest untrained vectors:', len(set(zuk) & {k for k, _ in SETS['176 (navigo_neural_bench set)']}), flush=True)
cpos = {c: i for i, c in enumerate(cks)}; ci = lambda a: [float(np.quantile(a, .025)), float(np.quantile(a, .975))]; res = dict(cells_per_target=ncell, sets={})
others = [t for t in TARGETS if t != 'neuron']; rows_out = []
for sname, pl in SETS.items():
    ii = np.array([cpos[k] for k, _ in pl]); y = np.array([e > 0 for _, e in pl]); S = dict(n=len(y), n_pos=int(y.sum()))
    for axn in ['all', 'sub5000']:
        A = {t: ACC[('trained', (axn, t))][ii] for t in TARGETS}; au = {t: float(roc_auc_score(y, A[t])) for t in TARGETS}; bo = max(others, key=lambda t: au[t])
        U = {k: ACC[(k, (axn, 'neuron'))][ii] for k in PRED if k != 'trained'}; uau = {k: float(roc_auc_score(y, v)) for k, v in U.items()}
        rng = np.random.default_rng(0); bd = {t: [] for t in others}; bmax = []; bu = {k: [] for k in U}; bown = []
        for _ in range(10000):
            j = rng.integers(0, len(y), len(y))
            if y[j].all() or (~y[j]).all(): continue
            a0 = roc_auc_score(y[j], A['neuron'][j]); bown.append(a0); oth = {t: roc_auc_score(y[j], A[t][j]) for t in others}
            for t in others: bd[t].append(a0 - oth[t])
            bmax.append(a0 - max(oth.values()))
            for k in U: bu[k].append(a0 - roc_auc_score(y[j], U[k][j]))
        d = dict(trained_auroc_by_direction=au, own_ci=ci(bown), best_other=bo, own_minus_best_other=au['neuron'] - au[bo], own_minus_best_other_ci=ci(bd[bo]),
                 own_minus_max_of_others_reselected_each_draw_ci=ci(bmax), own_minus_each_other={t: dict(diff=au['neuron'] - au[t], ci=ci(bd[t])) for t in others},
                 untrained_auroc_neuron=uau, untrained_mean=float(np.mean(list(uau.values()))), untrained_sd=float(np.std(list(uau.values()), ddof=1)),
                 trained_minus_untrained={k: dict(diff=au['neuron'] - uau[k], ci=ci(bu[k])) for k in U})
        if sname.startswith('176'):
            Ud = accs(pd.DataFrame(zu['d'], index=zuk).loc[[k for k, _ in pl]].values, (axn, 'neuron')); d['untrained_navigo_dest_saved_unseeded_auroc'] = float(roc_auc_score(y, Ud))
        S[f'axes_{axn}'] = d
        print(f'\n== {sname} | directions from {axn} cells | n={len(y)} pos={int(y.sum())}'); print(json.dumps(d, indent=1), flush=True)
        if axn == 'all':
            for (k, e), row in zip(pl, range(len(pl))): rows_out.append(dict(set=sname, pair=k, efficiency=e, **{f'trained_{t}': A[t][row] for t in TARGETS}, **{f'{u_}_neuron': U[u_][row] for u_ in U}))
    res['sets'][sname] = S
# reconcile 0.61 (navigo_neural_bench.py: 2,000 fibroblasts, 5,000-cell target subsample) with ours on the 176 set
old = pd.read_csv(f'{P}/navigo_neural_authors_tsunemoto.csv'); pl = SETS['176 (navigo_neural_bench set)']; ii = np.array([cpos[k] for k, _ in pl]); y = np.array([e > 0 for _, e in pl])
assert len(old) == len(pl) and np.allclose(old.eff.values, [e for _, e in pl])
rec = dict(old_saved_auroc_neuron=float(roc_auc_score(y, old.neuron)), all_fibroblasts_axis_sub5000=float(roc_auc_score(y, ACC[('trained', ('sub5000', 'neuron'))][ii])),
           all_fibroblasts_axis_all=float(roc_auc_score(y, ACC[('trained', ('all', 'neuron'))][ii])),
           neuron_axis_gene_overlap_all_vs_sub5000=[len(set(AX[('all', 'neuron')][q]) & set(AX[('sub5000', 'neuron')][q])) for q in (0, 1)],
           per_pair_spearman_old_vs_new_sub5000=float(pd.Series(old.neuron.values).corr(pd.Series(ACC[('trained', ('sub5000', 'neuron'))][ii]), method='spearman')),
           max_abs_per_pair_diff_old_vs_new_sub5000=float(np.abs(old.neuron.values - ACC[('trained', ('sub5000', 'neuron'))][ii]).max()))
res['reconcile_0p61'] = rec; print('\nreconcile 0.61:', json.dumps(rec, indent=1))
json.dump(res, open(f'{O}/nvrc_dest_full_summary.json', 'w'), indent=1); pd.DataFrame(rows_out).to_csv(f'{O}/nvrc_dest_full_per_pair.csv', index=False); print('DONE')
