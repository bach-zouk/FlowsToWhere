# linear_baseline_meta.py - reads the saved linear-baseline weights (mean_fit.py / mean_fit_pt.py, --layers 1) and writes the
# facts the notebook quotes (number of factors F, number of predicted genes, weight shape, epochs) to a small json.
# usage: python linear_baseline_meta.py <folder with mean_fm_navall_scr_tw_r100_L1*_s0.pth> <out.json>
import sys, json, glob, os, torch
out = {}
for p in sorted(glob.glob(f'{sys.argv[1]}/mean_fm_navall_scr_tw_r100_L1*_s0.pth')):
    sd = torch.load(p, map_location='cpu', weights_only=False); w = {k: tuple(v.shape) for k, v in sd['model'].items()}
    out[os.path.basename(p)[:-4]] = dict(n_factors_F=int(len(sd['c_idx'])), n_predicted_genes=int(len(sd['x_idx'])), layers=int(sd['layers']), weight_shapes=w,
                                         epochs=int(sd['best_epoch']), final_val_r2=float(sd['log'][-1]['val_r2']), data=str(sd['data']))
json.dump(out, open(sys.argv[2], 'w'), indent=1); print(json.dumps(out, indent=1))
