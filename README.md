# Right Look, Wrong Destination: reproducing the paper's results

Notebooks that recompute the numbers of *Right Look, Wrong Destination: What Velocity-Field Models of
Perturbation Cannot See Yet* (Sharma and Zelezniak, 2026) for three of the four published models: CellFlow,
ProteinTalks and NAVIGO, one notebook per model. The CellFlux analysis is not included here. Each notebook
starts from saved intermediates (model predictions, the authors' released checkpoints), runs
on a CPU in a few minutes, and prints every table and number of the paper that concerns that model.

| Notebook | Open | What it reproduces | Data | Runtime (Part A) | Peak memory |
|---|---|---|---|---|---|
| `01_cellflow.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bach-zouk/FlowsToWhere/blob/main/01_cellflow.ipynb) | **CellFlow** on zebrafish gene deletions and on immune cells: Section 5.1, the CellFlow rows of Table 2, Fig. 2a, and the descriptor check of Section 6 | `data/cellflow/`, 2.6 GB | under 1 min | about 1 GB |
| `02_proteintalks.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bach-zouk/FlowsToWhere/blob/main/02_proteintalks.ipynb) | **ProteinTalks** on drug response over time: Section 5.3, Table 3 and Fig. 2c | `data/proteintalks/`, 0.36 GB (authors' files) | about 3.5 min | about 3 GB |
| `03_navigo.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bach-zouk/FlowsToWhere/blob/main/03_navigo.ipynb) | **NAVIGO** on cell reprogramming: Section 5.4, Table 4, Fig. 2d and the linear baseline (Appendix A) | `data/navigo/`, 0.03 GB | about 1 min | under 2 GB |

Each notebook has two parts. **Part A** recomputes the paper's numbers from the intermediates and is what you
run. **Part B** documents, step by step, how the intermediates were produced from the public data and the
authors' code; it needs GPUs and the original environments, and is not executed by default (`RUN_HEAVY = False`).

## Data

**Our intermediates: data coming soon.** They are too large for a git repository (2.6 GB in total) and will be
linked here. Unpack them so that the folders sit under `data/`:

```
data/cellflow/   data/navigo/
```

**ProteinTalks** starts from the authors' public files, which are not redistributed here. Download them into
`data/proteintalks/` from the links in [`data/proteintalks/MANIFEST.tsv`](data/proteintalks/MANIFEST.tsv) (the
authors' Google Drive folder and their GitHub repository, [guomics-lab/PTV-1](https://github.com/guomics-lab/PTV-1)).

[`data/cellflow/MANIFEST.tsv`](data/cellflow/MANIFEST.tsv) lists every CellFlow file, its size, whether Part A
needs it, and the script that produced it. Files marked *Part B input only* (about 10 GB, including the CellFlow
authors' preprocessed zebrafish atlas) are needed only to regenerate the intermediates.

To keep the data elsewhere, set the environment variable `FM_AUDIT_DATA` to its folder; the notebooks read
`data/` by default.

## How to run

**Locally**

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --output my_run.ipynb 01_cellflow.ipynb
```

or open a notebook in Jupyter and run all cells.

**Google Colab**

Copy the data folders to `MyDrive/FlowsToWhere/data/` on your Google Drive, open a notebook in Colab, mount the
Drive, and set `FM_AUDIT_DATA` to that folder before running the first cell:

```python
from google.colab import drive; drive.mount("/content/drive")
import os; os.environ["FM_AUDIT_DATA"] = "/content/drive/MyDrive/FlowsToWhere/data"
```

## What is recomputed and what is shipped

* **Recomputed in Part A:** every distance, rank, swap ratio, correlation, p-value and AUROC reported for these
  three models, the condition-blind baselines and the descriptor checks, and the linear baseline scores for
  NAVIGO.
* **Shipped as intermediates:** model predictions (CellFlow was retrained from scratch because no checkpoint
  was released; NAVIGO predictions come from the released checkpoints) and NAVIGO's per-cocktail scores. The
  scripts that produced them are in `scripts/`, one folder per model, and Part B of each notebook shows the
  order in which to run them.
* **Not recomputed:** values printed by the original papers, which the notebooks quote for comparison, and
  NAVIGO's own score on the six-target factor-set benchmark, which is read from its Fig. 5b because only two of
  its six per-target checkpoints are released.

## Software

Executed with Python 3.11 and the package versions in `requirements.txt`. Part A needs only numpy, scipy,
pandas, scikit-learn and PyTorch (CPU build is enough). Part B uses each model's own environment, described in
the first step of Part B in each notebook.

## Citation

Sharma A., Zelezniak A. Right Look, Wrong Destination: What Velocity-Field Models of Perturbation Cannot See
Yet. arXiv, 2026.

## License

MIT, see [LICENSE](LICENSE). The data and code of the published models belong to their authors and
keep their own licences.
