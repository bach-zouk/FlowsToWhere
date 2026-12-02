import os
# Rebuild NAVIGO's neuron TF-cocktail screen score from model output (paper Methods eq. 30-32), check it against the
# authors' shipped table (neuron_screen_metrics.csv), then score an untrained network the same way.
#   predicted change: navigo.run_perturbation_inference (their code): fibroblasts, each cocktail's TFs held at 3x their mean
#                     non-zero level, 10 ODE steps over one time unit, mean change in spliced+unspliced vs unperturbed
#   expected change : mean(neurons) - mean(fibroblasts) in the authors' full atlas (same 3,902 genes), per-gene min-max
#                     over both groups, Ms+Mu; up DEGs = top 200 by change, down DEGs = bottom 200
#   accuracy        : share of up DEGs predicted up and of down DEGs predicted down; avg = mean of the two
# The neuron definition is not stated by the authors, so three are tried and the one that best matches their table is kept.
import os, sys, glob, shutil, tempfile, numpy as np, pandas as pd, torch, h5py
P = os.environ.get('FM_WORK', '.'); NAVIGO = os.environ.get('NAVIGO_REPO', 'Navigo-release')
sys.path.insert(0, NAVIGO)
import navigo, navigo.tl
from navigo import run_perturbation_inference
from navigo.model import MLPTimeGRN
from scipy.stats import pearsonr, spearmanr
D = f'{NAVIGO}/data'; FIB = f'{D}/shared/mouse_heart_fibroblasts.h5ad'; R = f'{D}/reprogramming'
ATLAS = f'{D}/interpolation/mouse_embryogenesis_aggregated_full_hvg_4000.h5ad'
print('GPU', torch.cuda.get_device_name(0), flush=True)

def dec(x): return np.array([v.decode() if isinstance(v, bytes) else v for v in x])
def cat(g, k): c = g[k]; return dec(c['categories'][:])[c['codes'][:]]

# ---- predicted changes for every cocktail
def predict(name, ckpt):
    out = f'{P}/tfscreen_pred_{name}.csv'
    if os.path.exists(out): return pd.read_csv(out, index_col=0)
    tmp = tempfile.mkdtemp(dir=f'{P}/.cache')
    navigo.set_seed(0)
    run_perturbation_inference(data_path=FIB, checkpoint_path=ckpt, target_list_path=f'{R}/neuron_screen_targets.csv', output_dir=tmp,
                               fibro_cell_type='Fibroblasts', input_dim=7804, hidden_1=5012, hidden_2=5012, flow_num_steps=100,
                               simulation_steps=10, knockout_scale=3.0, device='cuda', strict_target_presence=True)
    cols = {}
    for f in sorted(glob.glob(f'{tmp}/*.csv')):
        d = pd.read_csv(f); key = os.path.basename(f)[:-4]
        cols[key] = d.set_index('gene_name')['spliced_change'] + d.set_index('gene_name')['unspliced_change']
    df = pd.DataFrame(cols); df.to_csv(out); shutil.rmtree(tmp); return df

untrained = f'{P}/.cache/untrained_tfscreen.pth'
if not os.path.exists(untrained):
    navigo.set_seed(0); torch.save(MLPTimeGRN(input_dim=7804, hidden_1=5012, hidden_2=5012).state_dict(), untrained)
preds = {'authors_checkpoint': predict('authors_checkpoint', f'{P}/checkpoints/reprogramming/neural_reprogramming_checkpoint.pth'),
         'untrained_network': predict('untrained_network', untrained)}
print('prediction columns (first 3):', list(preds['authors_checkpoint'].columns[:3]), flush=True)

# ---- expected change from the full atlas
with h5py.File(ATLAS, 'r') as f:
    ct, traj = cat(f['obs'], 'cell_type'), cat(f['obs'], 'major_trajectory'); genes = dec(f['var']['_index'][:])
    if 'gene_name' in f['var']: genes = cat(f['var'], 'gene_name')
    neuron_types = [c for c in np.unique(ct) if 'neuron' in c.lower() and 'progenitor' not in c.lower() and 'precursor' not in c.lower()]
    groups = {'fib': ct == 'Fibroblasts', 'cns_traj': traj == 'CNS_neurons', 'glut_gaba': np.isin(ct, ['Glutamatergic neurons', 'GABAergic neurons']),
              'all_neuron_types': np.isin(ct, neuron_types)}
    want = np.flatnonzero(np.any(np.stack(list(groups.values())), 0))
    Ms, Mu = f['layers']['Ms'], f['layers']['Mu']; X = np.empty((len(want), 2 * Ms.shape[1]), np.float32)
    for s0 in range(0, Ms.shape[0], 20000):
        m = (want >= s0) & (want < s0 + 20000)
        if m.any(): X[m, :Ms.shape[1]] = Ms[s0:s0 + 20000][want[m] - s0]; X[m, Ms.shape[1]:] = Mu[s0:s0 + 20000][want[m] - s0]
pos = {k: np.isin(want, np.flatnonzero(v)) for k, v in groups.items()}
print('cells:', {k: int(v.sum()) for k, v in pos.items()}, flush=True)

ship = pd.read_csv(f'{R}/neuron_screen_metrics.csv', index_col=0)
def name_of(col):                                    # file names may be 'A_B' or 'A,B'; map to the shipped 'Pou_bHLH' order
    parts = col.replace(',', '_').split('_'); return '_'.join(parts)
rows = []
for neuron_def in ['cns_traj', 'glut_gaba', 'all_neuron_types']:
    sel = pos['fib'] | pos[neuron_def]; Z = X[sel]; lo, hi = Z.min(0), Z.max(0)
    norm = lambda A: (A - lo) / (hi - lo + 1e-7)
    expr = lambda A: (lambda B: B[:, :B.shape[1] // 2] + B[:, B.shape[1] // 2:])(norm(A)).mean(0)
    exp_change = pd.Series(expr(X[pos[neuron_def]]) - expr(X[pos['fib']]), index=genes)
    up, down = exp_change.nlargest(200).index, exp_change.nsmallest(200).index
    for model, pr in preds.items():
        pr = pr.reindex(genes)
        m = pd.DataFrame({'up_accuracy': (pr.loc[up] > 0).mean(), 'down_accuracy': (pr.loc[down] < 0).mean()})
        m['avg_accuracy'] = (m.up_accuracy + m.down_accuracy) / 2; m.index = [name_of(c) for c in m.index]
        out = f'{P}/tfscreen_metrics_{model}_{neuron_def}.csv'; m.to_csv(out)
        tmp = tempfile.mkdtemp(dir=f'{P}/.cache')
        res = navigo.tl.evaluate_reprogramming_screen(FIB, tmp, out, f'{R}/neuron_screen_groundtruth.csv', tmp,
                                                      exclude_genes=['Pou3f4', 'Pou2f1', 'Pou2f3', 'Pou6f1'])
        s = res['summary']; auc = float(s[(s.threshold == 0.8) & (s.min_expr == 0.01)].overall_auc.iloc[0]); shutil.rmtree(tmp)
        common = m.index.intersection(ship.index)
        rows.append(dict(model=model, neuron_def=neuron_def, auroc_thr08_expr001=auc,
                         pearson_vs_shipped=pearsonr(m.loc[common, 'avg_accuracy'], ship.loc[common, 'avg_accuracy'])[0] if len(common) > 2 else np.nan,
                         n_matched=len(common), mean_acc=float(m.avg_accuracy.mean())))
        print(rows[-1], flush=True)
tmp = tempfile.mkdtemp(dir=f'{P}/.cache')
res = navigo.tl.evaluate_reprogramming_screen(FIB, tmp, f'{R}/neuron_screen_metrics.csv', f'{R}/neuron_screen_groundtruth.csv', tmp,
                                              exclude_genes=['Pou3f4', 'Pou2f1', 'Pou2f3', 'Pou6f1'])
s = res['summary']; shutil.rmtree(tmp)
print('shipped table AUROC (thr 0.8, min_expr 0.01):', float(s[(s.threshold == 0.8) & (s.min_expr == 0.01)].overall_auc.iloc[0]))
pd.DataFrame(rows).to_csv(f'{P}/tfscreen_repro_summary.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string())
