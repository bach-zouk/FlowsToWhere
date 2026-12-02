# navigo_release_intermediates.py - builds the intermediates that 03_navigo.ipynb (Part A) reads and that the original
# GPU runs did not save. CPU is enough (DEV=cpu, the default); DEV=cuda also works.
#
# Stage A (small files, no network):
#   - the six atlas directions of the lab-screen recheck (nvrc_dest144.py, variant 'all cells'): per-gene min-max scaling
#     over atlas fibroblasts + CNS neurons, mean(target cells) - mean(fibroblasts) on spliced+unspliced, duplicated gene
#     names dropped (first kept), 200 most up / 200 most down genes per target
#   - mean expression of every gene over the heart-file fibroblasts, scaled as in NAVIGO's released inference code
#     (min-max over those fibroblasts alone); NAVIGO's evaluation uses it for the min_expr filter of the headline set
#   - the 176-pair list: every POU x bHLH pair of NAVIGO's ground-truth table whose two genes are in the 3,902-gene panel
# Stage B (released checkpoints pushed through the network, exactly as navigo_neural_bench.py / navigo_cardiac.py):
#   - 2,000 atlas fibroblasts (rng seed 0), each of the 52 factor sets (all non-empty subsets of the standard cocktail of
#     six cell types, NAVIGO Supp. Fig. 19a) held at 3x the mean non-zero fibroblast level, 10 Euler steps over one time
#     unit, predicted mean change = perturbed - unperturbed (spliced+unspliced, cocktail genes set to 0)
#   - per-gene min-max scaling over atlas fibroblasts + the checkpoint's own target cells
#   - six directions as in those scripts: 5,000 random target cells (rng seed 1), top 200 up / 200 down gene positions
#   - the same for untrained networks of identical architecture, seeds 0-4 (seed set BEFORE construction).
#     NOTE: the original scripts built the untrained network BEFORE calling set_seed, so their single untrained draw
#     (neuron factor sets 0.91, heart-muscle factor sets 0.43) is not reproducible; seeds 0-4 show the spread.
# Environment variables:
#   NAVIGO_REPO  clone of https://github.com/aristoteleo/Navigo-release with its tutorial data extracted under data/
#   NAVIGO_CKPT  folder holding neural_reprogramming_checkpoint.pth and cardiac_reprogramming_checkpoint.pth
#   OUT          output folder (default data/navigo);  WORK scratch folder for resumable parts (default OUT/_parts)
#   SMOKE=1      2 factor sets, trained + one untrained seed, neuron only (timing test);  SEEDS e.g. "0,1,2,3,4"
import os, sys, time, itertools, json, numpy as np, pandas as pd, h5py, torch
NAVIGO = os.environ.get('NAVIGO_REPO', 'Navigo-release'); CK = os.environ.get('NAVIGO_CKPT', f'{NAVIGO}/checkpoints/reprogramming')
OUT = os.environ.get('OUT', 'data/navigo'); WORK = os.environ.get('WORK', f'{OUT}/_parts'); os.makedirs(WORK, exist_ok=True)
SMOKE = bool(os.environ.get('SMOKE')); dev = os.environ.get('DEV', 'cpu'); SEEDS = [int(s) for s in os.environ.get('SEEDS', '0,1,2,3,4').split(',') if s != '']
STAGES = os.environ.get('STAGES', 'A,B').split(',')
sys.path.insert(0, NAVIGO)
import navigo
from navigo.model import MLPTimeGRN
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
ATLAS = f'{NAVIGO}/data/interpolation/mouse_embryogenesis_aggregated_full_hvg_4000.h5ad'
FIBF = f'{NAVIGO}/data/shared/mouse_heart_fibroblasts.h5ad'; R = f'{NAVIGO}/data/reprogramming'
# target cell types as named in NAVIGO's atlas (neuron = major_trajectory 'CNS_neurons', the definition that reproduces
# NAVIGO's shipped neuron screen table; where the paper is silent: muscle = myoblasts + myotubes, beta cell =
# 'Pancreatic islets', endothelial = all endothelial types except haemato-endothelial progenitors)
CELL_TYPES = {'cardiomyocyte': ['Ventricular cardiomyocytes', 'Atrial cardiomyocytes'], 'skeletal muscle': ['Myoblasts', 'Myotubes'],
              'hepatocyte': ['Hepatocytes'], 'beta cell': ['Pancreatic islets'],
              'endothelial': ['Endothelium', 'Arterial endothelial cells', 'Brain capillary endothelial cells', 'Liver sinusoidal endothelial cells',
                              'Lymphatic vessel endothelial cells', 'Venous and capillary endothelial cells', 'Glomerular endothelial cells',
                              'Microvascular endothelial cells']}
TARGETS = ['cardiomyocyte', 'skeletal muscle', 'neuron', 'hepatocyte', 'beta cell', 'endothelial']
def target_mask(t, ct, traj): return traj == 'CNS_neurons' if t == 'neuron' else np.isin(ct, CELL_TYPES[t])
TFS = {'cardiomyocyte': ['Gata4', 'Mef2c', 'Tbx5'], 'skeletal muscle': ['Myod1'], 'neuron': ['Ascl1', 'Pou3f2', 'Myt1l'],
       'hepatocyte': ['Hnf4a', 'Foxa1', 'Foxa2', 'Foxa3'], 'beta cell': ['Pdx1', 'Neurog3', 'Mafa'], 'endothelial': ['Etv2', 'Erg', 'Fli1', 'Foxc2']}
CKPT = {'neuron': f'{CK}/neural_reprogramming_checkpoint.pth', 'cardiomyocyte': f'{CK}/cardiac_reprogramming_checkpoint.pth'}
EX = ['Pou3f4', 'Pou2f1', 'Pou2f3', 'Pou6f1']
def dec(x): return np.array([v.decode() if isinstance(v, bytes) else v for v in x])
def cat(g, k): c = g[k]; return dec(c['categories'][:])[c['codes'][:]]
def read(f, rows):
    Ms, Mu = f['layers']['Ms'], f['layers']['Mu']; G = Ms.shape[1]; X = np.empty((len(rows), 2 * G), np.float32)
    for s0 in range(0, Ms.shape[0], 20000):
        m = (rows >= s0) & (rows < s0 + 20000)
        if m.any(): X[m, :G] = Ms[s0:s0 + 20000][rows[m] - s0]; X[m, G:] = Mu[s0:s0 + 20000][rows[m] - s0]
    return X
t00 = time.time()
with h5py.File(ATLAS, 'r') as f:
    o = f['obs']; ct, traj = cat(o, 'cell_type'), cat(o, 'major_trajectory'); genes = cat(f['var'], 'gene_name') if 'gene_name' in f['var'] else dec(f['var']['_index'][:])
    tv = (o['time'][:] if isinstance(o['time'], h5py.Dataset) else cat(o, 'time')).astype(np.float32)
    fib = ct == 'Fibroblasts'; MASK = {t: target_mask(t, ct, traj) for t in TARGETS}
    need = np.flatnonzero(fib | np.any(np.stack(list(MASK.values())), 0)); XR = read(f, need)
pos = np.full(len(ct), -1); pos[need] = np.arange(len(need)); get = lambda rows: XR[pos[rows]]
G = len(genes); assert XR.shape[1] == 2 * G; E = lambda A: A[:, :G] + A[:, G:]; fr = np.flatnonzero(fib)
gi = {g: i for i, g in reversed(list(enumerate(genes)))}; keepg = ~pd.Index(genes).duplicated(); gx = genes[keepg]
print(f'atlas: {len(ct):,} metacells, {G} genes ({int((~keepg).sum())} duplicated names), fibroblasts {len(fr):,}, cells per target '
      f'{ {t: int(m.sum()) for t, m in MASK.items()} }, read {time.time() - t00:.0f}s', flush=True)

def scaling(target):                                    # per-gene min-max over fibroblasts + this target's cells
    Xtr = get(np.flatnonzero(fib | MASK[target])); lo, hi = Xtr.min(0), Xtr.max(0); del Xtr
    return lambda A: np.clip((A - lo) / np.maximum(hi - lo, 1e-7), 0, None)

# ------------------------------------------------------------------ Stage A
if 'A' in STAGES and not SMOKE:
    sc = scaling('neuron'); Z = sc(get(fr)); fmean = E(Z).mean(0); del Z; up, down, ncell = [], [], {}
    for t in TARGETS:
        tr = np.flatnonzero(MASK[t]); ncell[t] = int(len(tr)); s = np.zeros(G)
        for i in range(0, len(tr), 20000): s += E(sc(get(tr[i:i + 20000]))).sum(0, dtype=np.float64)
        ex = pd.Series((s / len(tr) - fmean)[keepg], index=gx); up.append(ex.nlargest(200).index.values); down.append(ex.nsmallest(200).index.values)
    with h5py.File(FIBF, 'r') as f:
        hct = cat(f['obs'], 'cell_type'); hr = np.flatnonzero(hct == 'Fibroblasts'); H = read(f, hr)
        hg = cat(f['var'], 'gene_name') if 'gene_name' in f['var'] else dec(f['var']['_index'][:])
    assert (hg == genes).all(); H = (H - H.min(0)) / (H.max(0) - H.min(0) + 1e-7); hexpr = E(H).mean(0)[keepg]; del H
    gt = pd.read_csv(f'{R}/neuron_screen_groundtruth.csv', index_col=0)
    p176 = pd.DataFrame([(p, b, float(gt.at[p, b])) for p in gt.index for b in gt.columns if p in gi and b in gi], columns=['pou', 'bhlh', 'efficiency'])
    p176.to_csv(f'{OUT}/tsunemoto_pairs_in_panel.csv', index=False)
    np.savez_compressed(f'{OUT}/navigo_axes_all_cells.npz', targets=np.array(TARGETS), genes=np.array(gx), up=np.array(up).astype(str), down=np.array(down).astype(str),
                        cells_per_target=np.array([ncell[t] for t in TARGETS]), n_fibroblasts=len(fr),
                        heart_fibroblast_mean_expr=hexpr.astype(np.float64), n_heart_fibroblasts=len(hr))
    print(f'stage A done: {len(p176)} pairs in panel ({int((p176.efficiency > 0).sum())} positive), heart fibroblasts {len(hr):,}, {time.time() - t00:.0f}s', flush=True)

# ------------------------------------------------------------------ Stage B
def load(path, seed=None):
    if path is None: navigo.set_seed(seed)              # seed BEFORE construction -> reproducible untrained network
    m = MLPTimeGRN(input_dim=2 * G, hidden_1=5012, hidden_2=5012).to(dev)
    if path: m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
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
sets = [(t, c) for t, L in TFS.items() for r in range(1, len(L) + 1) for c in itertools.combinations(L, r) if all(g in gi for g in c)]
if SMOKE: sets = [s for s in sets if s[1] in (('Ascl1', 'Pou3f2', 'Myt1l'), ('Gata4', 'Mef2c', 'Tbx5'))]
print(f'{len(sets)} factor sets', flush=True)
for target in (['neuron'] if SMOKE else ['neuron', 'cardiomyocyte']) if 'B' in STAGES else []:
    sc = scaling(target); FX = sc(get(fr)); FT = tv[fr]
    sel = np.sort(np.random.default_rng(0).choice(len(FX), min(2000, len(FX)), replace=False)); Z0, ZT = FX[sel], FT[sel]
    fmean = E(FX).mean(0); AXU, AXD = [], []
    for t in TARGETS:
        sub = np.sort(np.random.default_rng(1).permutation(np.flatnonzero(MASK[t]))[:5000]); ex = E(sc(get(sub))).mean(0) - fmean
        o_ = np.argsort(ex); AXU.append(o_[-200:]); AXD.append(o_[:200])
    def change(m, base, tfs):
        idx = [gi[g] for g in tfs]; clamp = []; Zp = Z0.copy()
        for i in idx:
            s_ = 3 * FX[:, i][FX[:, i] > 0].mean() if (FX[:, i] > 0).any() else 0.0; u_ = 3 * FX[:, i + G][FX[:, i + G] > 0].mean() if (FX[:, i + G] > 0).any() else 0.0
            Zp[:, i] = s_; Zp[:, i + G] = u_; clamp.append((i, s_, u_))
        ko = ode(m, Zp, ZT, 10, clamp); b_ = base.copy()
        for i in idx: ko[:, [i, i + G]] = 0; b_[:, [i, i + G]] = 0
        return E(ko).mean(0) - E(b_).mean(0)
    models = [('trained', CKPT[target], None)] + [(f'untrained_seed{s}', None, s) for s in (SEEDS[:1] if SMOKE else SEEDS)]
    for name, path, seed in models:
        part = f"{WORK}/factorset_{target}_{name}{'_smoke' if SMOKE else ''}.npy"
        if os.path.exists(part): print('have', part, flush=True); continue
        t0 = time.time(); m = load(path, seed); base = ode(m, Z0, ZT, 10); D = np.stack([change(m, base, list(c)) for _, c in sets]).astype(np.float32)
        np.save(part + '.tmp.npy', D); os.replace(part + '.tmp.npy', part); del m
        a = np.array([[((d[u] > 0).mean() + (d[w] < 0).mean()) / 2 for u, w in zip(AXU, AXD)] for d in D])
        full = [k for k, (_, c) in enumerate(sets) if list(c) == TFS[target]][0]
        print(f'{target} | {name}: {time.time() - t0:.0f}s for {len(sets) + 1} ODE runs ({(time.time() - t0) / (10 * (len(sets) + 1)):.2f}s per network pass) | standard cocktail score by direction '
              f'{dict(zip(TARGETS, a[full].round(3)))}', flush=True)
    if SMOKE: continue
    np.savez_compressed(f"{OUT}/navigo_factorset_pred_{target.replace(' ', '_')}.npz", genes=np.array(genes), targets=np.array(TARGETS),
                        set_target=np.array([t for t, _ in sets]), set_tfs=np.array(['+'.join(c) for _, c in sets]),
                        axes_up=np.array(AXU), axes_down=np.array(AXD), n_fibroblasts_used=len(Z0), n_fibroblasts=len(FX),
                        **{name: np.load(f'{WORK}/factorset_{target}_{name}.npy') for name, _, _ in models})
    print('saved', target, flush=True)
import resource; print(f'DONE {time.time() - t00:.0f}s, peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB')
