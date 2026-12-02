import os
# Follow-up: our sign-agreement scores rank the cocktails in the reverse order of the authors' shipped table.
# Score agreement with the opposite direction (neuron -> fibroblast) instead, i.e. accuracy' = 1 - accuracy, and compare the
# full AUROC grid with the shipped table's grid.
import sys, tempfile, shutil, numpy as np, pandas as pd
P = os.environ.get('FM_WORK', '.'); NAVIGO = os.environ.get('NAVIGO_REPO', 'Navigo-release'); sys.path.insert(0, NAVIGO)
import navigo.tl
from scipy.stats import pearsonr, spearmanr
D = f'{NAVIGO}/data'; FIB = f'{D}/shared/mouse_heart_fibroblasts.h5ad'; R = f'{D}/reprogramming'; EX = ['Pou3f4', 'Pou2f1', 'Pou2f3', 'Pou6f1']
def grid(metrics_path):
    t = tempfile.mkdtemp(dir=f'{P}/.cache'); s = navigo.tl.evaluate_reprogramming_screen(FIB, t, metrics_path, f'{R}/neuron_screen_groundtruth.csv', t, exclude_genes=EX)['summary']
    shutil.rmtree(t); return s.pivot(index='threshold', columns='min_expr', values='overall_auc')
ship = pd.read_csv(f'{R}/neuron_screen_metrics.csv', index_col=0); gs = grid(f'{R}/neuron_screen_metrics.csv')
print('shipped grid\n', gs.round(4).to_string(), flush=True)
rows = []
for model in ['authors_checkpoint', 'untrained_network']:
    for nd in ['cns_traj', 'glut_gaba', 'all_neuron_types']:
        m = pd.read_csv(f'{P}/tfscreen_metrics_{model}_{nd}.csv', index_col=0)
        m['avg_accuracy'] = 1 - m['avg_accuracy']; out = f'{P}/tfscreen_metrics_{model}_{nd}_reversed.csv'; m.to_csv(out)
        g = grid(out); c = m.index.intersection(ship.index)
        rows.append(dict(model=model, neuron_def=nd, auroc_thr08_expr001=float(g.loc[0.8, 0.01]),
                         max_abs_grid_diff_vs_shipped=float((g - gs).abs().values.max()),
                         pearson_vs_shipped=float(pearsonr(m.loc[c, 'avg_accuracy'], ship.loc[c, 'avg_accuracy'])[0]),
                         spearman_vs_shipped=float(spearmanr(m.loc[c, 'avg_accuracy'], ship.loc[c, 'avg_accuracy'])[0])))
        print(rows[-1], flush=True)
        if model == 'authors_checkpoint' and nd == 'cns_traj': print('our grid (reversed, cns_traj)\n', g.round(4).to_string(), flush=True)
pd.DataFrame(rows).to_csv(f'{P}/tfscreen_reversed_summary.csv', index=False); print(pd.DataFrame(rows).round(4).to_string())
