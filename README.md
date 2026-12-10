# Recipe site traffic: which recipes bring high traffic?

By Maria Berti.

This project was originally carried out for the DataCamp Data Scientist Professional certification. The original data are not published: this repository presents an analogous version of the same analysis on a **synthetic data set** (`data/raw/recipe_site_traffic_synthetic.csv`), so all numbers and figures refer to synthetic data.

- **Start here:** [`summary.ipynb`](summary.ipynb), a short summary with the main figures and results.
- **Explore the data:** [`explorer/index.html`](explorer/index.html), an interactive page (filter by category and servings, nutrient distributions, recipe table).
- **Details:** one folder per step, each with Python scripts, notebooks and figures.

## Main results

- `category` is the main driver of high traffic (Vegetable, Pork, Potato > 90%; Beverages 5%); nutrients and servings add little.
- Logistic regression (baseline) vs decision tree (comparison): both reach a test precision of 0.85 (target 80%); the logistic regression ranks recipes better (ROC AUC 0.88 vs 0.82) and is recommended.
- KPI = share of homepage recipes with high traffic: ~60% now, ~85% expected with the model.

## Reproduce

```bash
conda env create -f environment.yml
conda activate datacamp-exam
python 01_data_validation/clean.py
```

Then run the notebooks of each step folder in order.

---

*AI assistance (Claude, by Anthropic) was used in this project.*
