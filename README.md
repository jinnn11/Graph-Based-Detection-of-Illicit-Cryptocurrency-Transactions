# Do graph neural networks catch Bitcoin money laundering better?

Spotting money laundering in Bitcoin is hard: most transactions have never been investigated, the illicit ones are rare, and their patterns change over time. I tested whether graph neural networks, which learn from how transactions link to each other, find illicit transactions better than XGBoost, a standard model that scores each transaction from its own features. On the Elliptic dataset of about 204,000 Bitcoin transactions, they did not: XGBoost beat all 58 graph-model runs on later time steps that no model was trained on.

[Exploratory analysis](notebooks/01_eda.ipynb) · [Saved results](experiments/) · [Data (Kaggle)](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)

## What I found

- **The standard model won.** XGBoost ranked illicit transactions better than any graph model I trained: 0.56 against 0.50 for the best graph model, on PR-AUC, a 0-to-1 score for putting the rare illicit cases at the top of the list.
- **It catches about half of the illicit transactions with few false alarms.** Allowed to flag only 1% of legitimate transactions, XGBoost caught 49% of the illicit ones in the test period.
- **Its most confident flags were right.** The 88 test transactions it ranked as most suspicious were all illicit.
- **Blending in a graph model did not help.** In a weighted mix of XGBoost and a time-aware graph model, the test score rose as XGBoost's share grew and was highest with XGBoost alone.
- **The later period was much harder for every model.** All of them scored far lower on the last eight time steps than on the seven before (XGBoost: 0.94, then 0.56).

## How it works

1. **Data.** 203,769 Bitcoin transactions, 234,355 payment links between them, 165 anonymized features per transaction, spread over 49 time steps. 46,564 transactions are labeled illicit or licit (9.8% of those are illicit); the rest are unknown.
2. **Features.** I added simple link counts (incoming, outgoing and total) to each transaction's features.
3. **Split by time.** Train on steps 1-34, tune on 35-41, test on 42-49. Only labeled transactions count in training and scoring; the graph models still pass information through the unlabeled ones.
4. **Models.**
   - XGBoost with class weighting, tuned over 30 settings on the validation period.
   - Graph neural networks: GraphSAGE, GAT and GATv2, plus a time-aware GATv2 that also learns from each transaction's time step. The sweeps varied size, depth, dropout, learning rate and loss function (weighted cross-entropy or focal loss).
   - A weighted blend of XGBoost and the time-aware model.
5. **Scores.** PR-AUC (average precision), recall at a 1% false-positive rate, and precision in the top 1% of scores.

Tools: Python, pandas, scikit-learn, XGBoost, PyTorch, PyTorch Geometric, Jupyter.

## Run it

Download the three Elliptic files (`elliptic_txs_features.csv`, `elliptic_txs_classes.csv`, `elliptic_txs_edgelist.csv`) into `data/raw/`, then:

```bash
conda env create -f environment.yml   # Python 3.10; exported on macOS
conda activate elliptic-aml
# or install PyTorch yourself, then: pip install -r requirements.txt

bash scripts/run_all_smoke.sh              # quick 2-epoch check of each step
DEVICE=cuda bash scripts/run_all_full.sh   # full run, set up for one RTX 4090
python src/evaluation/leaderboard.py --metric pr_auc --top-k 20
```

The exploratory analysis is in `notebooks/01_eda.ipynb`.

## Results in more detail

Test period: time steps 42-49, with 8,841 labeled transactions, 408 of them illicit. Random guessing would score a PR-AUC of about 0.05 here.

| Model | PR-AUC | Recall at 1% false positives | Precision in top 1% |
|---|---:|---:|---:|
| XGBoost | 0.558 | 0.485 | 1.000 |
| Best time-aware GATv2 | 0.500 | 0.414 | 0.989 |
| Best GATv2 | 0.492 | 0.414 | 0.955 |
| First GraphSAGE baseline | 0.342 | 0.240 | 0.830 |
| XGBoost + time-aware GATv2, 50/50 blend | 0.543 | 0.480 | 1.000 |

XGBoost was picked on its validation score. The graph sweeps rank their trials by test score, so the best graph rows are, if anything, flattering to the graph models. Every run's settings and scores are saved as JSON in `experiments/`; `experiments/ensemble_weight_sweep.json` has the blend at every weight from 0 to 1.

The full script also trains a graph transformer and a TGN (temporal graph network); their results are not saved in this repo.

## Data

[Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), published by Elliptic on Kaggle. It is not included in this repo.

## Author

Nathan Sankaran · [swaminathansankaran.com](https://www.swaminathansankaran.com) · [GitHub](https://github.com/jinnn11)
