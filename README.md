# A simple business problem: which recipes bring more traffic on a foodie website?

By Maria Berti.

This project was originally carried out for the DataCamp Data Scientist Professional certification. This repository presents an analogous version of the same analysis on a **synthetic data set** (`data/raw/recipe_site_traffic_synthetic.csv`) created to mimic the original data.

- **Start here:** [`summary.ipynb`](summary.ipynb), a short summary of the project.
- **Explore the project interactively:** [live data explorer](https://mberti94.github.io/recipe-traffic/explorer/) (source: [`explorer/index.html`](explorer/index.html)).

## Description

A recipe website features one recipe on its homepage every day, and a popular recipe can raise traffic to the whole site by up to 40%. The product team wants to know which recipes will bring high traffic, and to pick them correctly at least 80% of the time.

We clean and validate the data, explore which recipe features are linked to traffic, and compare two classification models: a logistic regression and a decision tree. The recipe category turns out to be what matters most: vegetable, pork and potato recipes almost always bring high traffic, beverages almost never, while nutrients and number of servings add little. Both models pick high-traffic recipes correctly 85% of the time, above the 80% target; we recommend the logistic regression, because it also ranks the recipes by category. Finally, we propose a metric for the business to monitor (the share of homepage recipes with high traffic, about 60% today and about 85% expected with the model) and give recommendations for next steps.

## Reproduce

```bash
conda env create -f environment.yml
conda activate datacamp-exam
python 01_data_validation/clean.py
```

Then run the notebooks of each step folder in order.

---

*AI assistance (Claude, by Anthropic) was used in this project.*
