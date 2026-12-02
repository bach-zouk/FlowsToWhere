import os
# Two checks on the reprogramming models (no training).
# 1) Dynamics: per lineage (fibroblasts, CNS neurons) and time point, move up to 500 cells of that lineage to the next time
#    point (100 Euler steps) and compare the predicted mean change with the real mean change of that lineage (correlation over
#    genes, Ms+Mu). Lineage leakage: share of moved fibroblasts that a 20-NN classifier (fibroblast vs neuron) calls neuron.
# 2) Screen with the training scaling: the 192 cocktails rerun with the inputs scaled exactly as in training (min-max over atlas
#    fibroblasts + CNS neurons), on (a) the heart-file fibroblasts the authors' screen uses and (b) the atlas fibroblasts.
#    Same perturbation as navigo.run_perturbation_inference (TFs held at 3x their mean non-zero level, 10 steps, t -> t+1),
#    same paper-direction scoring and AUROC as reprog_eval.py, plus the Ascl1+Brn2 marker check.
import os, sys, tempfile, shutil, numpy as np, pandas as pd, torch, h5py
P = os.environ.get('FM_WORK', '.'); NAVIGO = os.environ.get('NAVIGO_REPO', 'Navigo-release'); sys.path.insert(0, NAVIGO)
import navigo, navigo.tl
from navigo.model import MLPTimeGRN, Navigo
D = f'{NAVIGO}/data'; FIB = f'{D}/shared/mouse_heart_fibroblasts.h5ad'; R = f'{D}/reprogramming'; EX = ['Pou3f4', 'Pou2f1', 'Pou2f3', 'Pou6f1']
ATLAS = f'{D}/interpolation/mouse_embryogenesis_aggregated_full_hvg_4000.h5ad'; dev = 'cuda'; rng = np.random.default_rng(0)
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
    rows = np.flatnonzero((ct == 'Fibroblasts') | (traj == 'CNS_neurons')); X = read(f, rows)
lo, hi = X.min(0), X.max(0); sc = lambda A: np.clip((A - lo) / np.maximum(hi - lo, 1e-7), 0, None)
X = sc(X); T = tv[rows]; isfib = ct[rows] == 'Fibroblasts'; G = X.shape[1] // 2; E = lambda A: A[:, :G] + A[:, G:]
with h5py.File(FIB, 'r') as f:
    hct = cat(f['obs'], 'cell_type'); hr = np.flatnonzero(hct == 'Fibroblasts'); H = sc(read(f, hr)); HT = tcol(f['obs'])[hr]
print(f'atlas cells {len(rows):,} (fibroblasts {isfib.sum():,}); heart-file fibroblasts {len(hr):,}, times {np.unique(HT)[:6]}...; atlas times {np.unique(T)[:6]}...', flush=True)

def load(p):
    m = MLPTimeGRN(input_dim=2 * G, hidden_1=5012, hidden_2=5012).to(dev)
    if p: m.load_state_dict(torch.load(p, map_location=dev))
    else: navigo.set_seed(0)
    return m
models = {'authors checkpoint': f'{P}/checkpoints/reprogramming/neural_reprogramming_checkpoint.pth', 'ours round 3': f'{P}/reprog_ours_round3.pth',
          'untrained network': None}
models = {k: load(v) for k, v in models.items()}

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

# ---- check 1: dynamics per lineage
lab = np.where(isfib, 'fib', 'neuron'); trn = rng.choice(len(X), 20000, replace=False)
XK = torch.tensor(E(X[trn]), device=dev); YK = torch.tensor((lab[trn] == 'neuron').astype(np.float32), device=dev)
def p_neuron(Q):
    out = []
    for i in range(0, len(Q), 2048):
        nn = torch.cdist(torch.tensor(E(Q[i:i + 2048]), device=dev), XK).topk(20, largest=False).indices; out.append((YK[nn].mean(1) > 0.5).float().cpu().numpy())
    return float(np.concatenate(out).mean())
times = np.sort(np.unique(T)); r1 = []
for name, m in models.items():
    for L, mask in [('fibroblasts', isfib), ('CNS neurons', ~isfib)]:
        cs, ws, leak, leak_true = [], [], [], []
        for t0, t1 in zip(times[:-1], times[1:]):
            a, b = np.flatnonzero(mask & (T == t0)), np.flatnonzero(mask & (T == t1))
            if len(a) < 30 or len(b) < 30: continue
            S = X[rng.choice(a, min(500, len(a)), replace=False)]; Pr = ode(m, S, t0, t1, 100)
            dT, dP = E(X[b]).mean(0) - E(S).mean(0), E(Pr).mean(0) - E(S).mean(0)
            cs.append(np.corrcoef(dT, dP)[0, 1] if dP.std() > 0 else 0); ws.append(len(a))
            if L == 'fibroblasts': leak.append(p_neuron(Pr)); leak_true.append(p_neuron(X[b]))
        r1.append(dict(model=name, lineage=L, mean_change_direction=float(np.average(cs, weights=ws)), steps=len(cs),
                       moved_fibroblasts_called_neuron=float(np.mean(leak)) if leak else np.nan,
                       real_next_fibroblasts_called_neuron=float(np.mean(leak_true)) if leak_true else np.nan))
        print(r1[-1], flush=True)
pd.DataFrame(r1).to_csv(f'{P}/reprog_check_dynamics.csv', index=False)

# ---- check 2: screen with training scaling
cocktails = [ln.strip() for ln in open(f'{R}/neuron_screen_targets.csv') if ln.strip()]
gi = {g: i for i, g in reversed(list(enumerate(genes)))}
ex = pd.Series(E(X[~isfib]).mean(0) - E(X[isfib]).mean(0), index=genes); ex = ex[~ex.index.duplicated()]
up, down = ex.nlargest(200).index, ex.nsmallest(200).index
neur, fibr = ['Stmn2', 'Elavl4', 'Syt1', 'Snap25', 'Rbfox3', 'Gap43', 'Nefm', 'Tubb3', 'Map2', 'Dcx'], ['Col1a1', 'Col1a2', 'Col3a1', 'Dcn', 'Postn']
inputs = {'heart-file fibroblasts': (H, HT), 'atlas fibroblasts': (X[isfib], T[isfib])}
r2 = []
for name, m in models.items():
    for iname, (Z, ZT) in inputs.items():
        base = ode(m, Z, ZT, ZT + 1, 10); cols = {}
        for c in cocktails:
            idx = [gi[g] for g in c.split(',')]; clamp = []
            Zp = Z.copy()
            for i in idx:
                s_ = 3 * Zp[:, i][Zp[:, i] > 0].mean() if (Zp[:, i] > 0).any() else 0.0; u_ = 3 * Zp[:, i + G][Zp[:, i + G] > 0].mean() if (Zp[:, i + G] > 0).any() else 0.0
                Zp[:, i] = s_; Zp[:, i + G] = u_; clamp.append((i, s_, u_))
            ko = ode(m, Zp, ZT, ZT + 1, 10, clamp); b_ = base.copy()
            for i in idx: ko[:, [i, i + G]] = 0; b_[:, [i, i + G]] = 0
            d = ko.mean(0) - b_.mean(0); cols['_'.join(c.split(','))] = pd.Series(d[:G] + d[G:], index=genes)
        pr = pd.DataFrame(cols); pr = pr[~pr.index.duplicated()]
        mt = pd.DataFrame({'up_accuracy': (pr.loc[up] > 0).mean(), 'down_accuracy': (pr.loc[down] < 0).mean()}); mt['avg_accuracy'] = mt.mean(1)
        out = f'{P}/.cache/m.csv'; mt.to_csv(out); t = tempfile.mkdtemp(dir=f'{P}/.cache')
        s = navigo.tl.evaluate_reprogramming_screen(FIB, t, out, f'{R}/neuron_screen_groundtruth.csv', t, exclude_genes=EX)['summary']; shutil.rmtree(t)
        col = pr['Pou3f2_Ascl1']
        r2.append(dict(model=name, input=iname, auroc_headline=float(s[(s.threshold == 0.8) & (s.min_expr == 0.01)].overall_auc.iloc[0]),
                       auroc_all=float(s[(s.threshold == 0) & (s.min_expr == 0)].overall_auc.iloc[0]),
                       neuron_markers_up=f"{int((col.reindex(neur).dropna() > 0).sum())}/{int(col.reindex(neur).notna().sum())}",
                       fibro_markers_down=f"{int((col.reindex(fibr).dropna() < 0).sum())}/{int(col.reindex(fibr).notna().sum())}",
                       median_abs_change=float(pr.abs().median().median())))
        print(r2[-1], flush=True)
pd.DataFrame(r2).to_csv(f'{P}/reprog_check_screen.csv', index=False)
pd.set_option('display.width', 220); print(pd.DataFrame(r1).round(3).to_string()); print(pd.DataFrame(r2).round(3).to_string())
