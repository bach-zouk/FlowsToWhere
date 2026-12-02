import os
# Target cell types for NAVIGO's 6-target reprogramming benchmark, as named in their metacell atlas
# (mouse_embryogenesis_aggregated_full_hvg_4000.h5ad; names checked 2026-10-17, inspect_genes_ct.out). Fibroblasts = 'Fibroblasts'.
# neuron = major_trajectory 'CNS_neurons' (the definition that reproduced their shipped neuron screen table, see tfscreen_repro.py).
# Choices where the paper is silent: muscle = myoblasts + myotubes (MyoD converts fibroblasts to myoblasts that fuse into
# myotubes; progenitors / dermomyotome left out); beta cell = 'Pancreatic islets' (the atlas has no beta-cell label);
# endothelial = all endothelial types except 'Hematoendothelial progenitors'.
import numpy as np
CELL_TYPES = {'cardiomyocyte': ['Ventricular cardiomyocytes', 'Atrial cardiomyocytes'], 'skeletal muscle': ['Myoblasts', 'Myotubes'],
              'hepatocyte': ['Hepatocytes'], 'beta cell': ['Pancreatic islets'],
              'endothelial': ['Endothelium', 'Arterial endothelial cells', 'Brain capillary endothelial cells', 'Liver sinusoidal endothelial cells',
                              'Lymphatic vessel endothelial cells', 'Venous and capillary endothelial cells', 'Glomerular endothelial cells',
                              'Microvascular endothelial cells']}
TARGETS = ['cardiomyocyte', 'skeletal muscle', 'neuron', 'hepatocyte', 'beta cell', 'endothelial']
def target_mask(target, ct, traj):
    return traj == 'CNS_neurons' if target == 'neuron' else np.isin(ct, CELL_TYPES[target])
