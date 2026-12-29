# Starbucks Drinks — Decision Tree Classification

A complete machine-learning assignment notebook that uses a **Decision Tree classifier** on the Kaggle **Starbucks Menu Nutrition** dataset to predict a drink's **Beverage category** from its nutrition facts.

**Open in Colab:**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MBN4/starbucks-decision-tree/blob/main/starbucks_decision_tree.ipynb)

**Dataset (Kaggle):** [starbucks/starbucks-menu](https://www.kaggle.com/datasets/starbucks/starbucks-menu) — `starbucks_drinkMenu_expanded.csv` (242 drinks, 9 beverage categories, 15 nutrition columns), downloaded automatically with `kagglehub`.

## Requirements covered (from assignment list)

| # | Task | Notebook section |
|---|------|------------------|
| 1 | Download Starbucks dataset from Kaggle | Step 1 — `kagglehub.dataset_download("starbucks/starbucks-menu")` |
| 2 | General analysis of data | Step 2 — shape, dtypes, missing values, duplicates, summary |
| 3 | EDA on data + preprocessing | Step 3 — class balance, distributions, correlation heatmap, cleaning, numeric conversion, target encoding |
| 4 | Use Google Colab | Step 4 — Colab runtime check |
| 5 | Upload/load data | Step 5 — dataset loaded in Colab + class mapping + sample rows |
| 6 | Decision Tree + 70/20/10 split + accuracy | Step 6 — stratified 70% train / 20% test / 10% validation, `DecisionTreeClassifier`, accuracy |
| 7 | Classification report | Step 7 — precision, recall, F1-score per class + confusion matrix |
| 8 | Training/testing accuracy graph & loss | Step 8 — accuracy and loss/error vs tree depth plots |
| 9 | 10 test drinks predictions | Step 9 — table + visual of 10 test drinks with actual vs predicted labels and confidence |
| Bonus | Model save/reload + visual workflow | Bonus — Joblib save/reload verification and workflow diagram |

## Results (from the executed Colab run)

| Metric | Value |
|---|---|
| Dataset rows | 242 drinks |
| Classes | 9 beverage categories |
| Training accuracy | 97.02% |
| Validation accuracy | 80.00% |
| Testing accuracy | **79.59%** |
| Testing loss (1 − accuracy) | 0.2041 |
| 10 test drinks (sample) | 8 / 10 correct |
| Model save & reload | identical predictions |
| Model size | 11.76 KB |

The executed notebook (with all plots and outputs) is committed as `starbucks_decision_tree.ipynb`.

![Training/testing accuracy and loss graph](results/step8_accuracy_loss_graph.png)

![Confusion matrix](results/step7_confusion_matrix.png)

![10 test drinks predictions](results/step9_10_drink_predictions.png)

## How to run

### Google Colab (recommended)
1. Click the **Open in Colab** badge above.
2. `Runtime → Run all` (CPU runtime is sufficient for Decision Trees).
3. The dataset downloads automatically with `kagglehub`.

### Kaggle Notebooks
1. Create a new Kaggle notebook and upload `starbucks_decision_tree.ipynb` (`File → Import Notebook`).
2. Enable Internet in Settings if prompted.
3. `Run All`.

### Local
```bash
pip install -r requirements.txt
jupyter notebook starbucks_decision_tree.ipynb
```

## Outputs

- `results/starbucks_cleaned.csv`
- `results/step2_class_distribution.png`
- `results/step3_nutrition_distributions.png`
- `results/step3_correlation_heatmap.png`
- `results/step6_accuracy_metrics.csv`
- `results/step7_classification_report.csv`
- `results/step7_confusion_matrix.png`
- `results/step8_accuracy_loss_by_depth.csv`
- `results/step8_accuracy_loss_graph.png`
- `results/step9_10_drink_predictions.csv`
- `results/step9_10_drink_predictions.png`
- `results/step10_workflow_diagram.png`
- `results/bonus_save_reload_summary.json`
- `models/starbucks_decision_tree.joblib` (generated when you run the notebook)
- `models/class_names.json`

## Files

- `starbucks_decision_tree.ipynb` — main notebook (Colab & Kaggle compatible)
- `requirements.txt` — Python dependencies
- `results/` — generated plots, reports and CSV/JSON outputs
