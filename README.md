# 🏦 Bank Customer Churn Predictor

**Predicts which bank customers are about to leave and explains, customer by customer, *why*, so a retention team knows who to call and what to offer.**

[![Live app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bank-churn-ai-predictor.streamlit.app)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syedhusain-max/bank-churn-predictor/blob/main/notebooks/train_colab.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-SHAP-green)

![App screenshot](docs/app.png)

---

## The business problem

Winning a new bank customer costs far more than keeping an existing one. A churn model is only useful if the people acting on it can trust it. So this project answers two questions for every customer:
1. **How likely are they to leave?** (a probability and a risk level)
2. **Why?** (the top factors for *this* customer, using SHAP, plus a suggested retention action)

## What the app does

| Tab | What you can do |
|---|---|
| **Single customer** | Enter details (or load an example) → chance of leaving, risk level, a chart of the reasons, suggested actions |
| **Score a file** | Upload a CSV of customers → everyone scored and ranked by risk, downloadable |
| **How good is the model?** | Comparison of all three models, ROC/PR curves, SHAP summary, confusion matrix |

## How it's built

| Step | Details |
|---|---|
| **Data** | 10,000 customers of a European bank (public Kaggle dataset), about 20% of whom churned |
| **Features** | Credit score, age, tenure, balance, products, card, activity, salary, gender, country (one-hot) |
| **Split** | 70% train / 15% validation / 15% test, stratified so each part has the same churn rate |
| **Models compared** | Logistic regression (baseline) · **XGBoost** with early stopping · Keras neural network (2 hidden layers, dropout) |
| **Class imbalance** | Class weights / `scale_pos_weight`. The decision threshold is tuned on validation to maximise F1, not left at 0.5 |
| **Explainability** | Exact TreeSHAP values from XGBoost, per customer and across the whole test set |
| **Deployment** | Streamlit Community Cloud, deployed straight from this repo (no TensorFlow needed at serving time) |

## Results (held-out test set)

Test set: 1,500 customers the models never saw during training (churn rate 20.3%).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic regression | 0.795 | 0.507 | 46.56% | 55.41% | 0.506 |
| **XGBoost** | **0.874** | **0.738** | **60.98%** | **69.18%** | **0.648** |
| Neural network (Keras) | 0.867 | 0.726 | 59.71% | 67.54% | 0.634 |

**Business view (XGBoost):** contacting the riskiest **10%** of customers reaches **43%** of all churners; the riskiest **20%** reaches **65%**.

<p float="left">
  <img src="outputs/model_comparison.png" width="58%" />
  <img src="outputs/shap_summary.png" width="40%" />
</p>

**Why does the app serve XGBoost and not the neural network?** On small tabular datasets like this one, gradient-boosted trees usually match or beat neural networks. They also give exact, fast SHAP explanations, which is what a business user needs to see.

## Honest limitations

- One public dataset from one bank. A real deployment would retrain on the bank's own data and monitor for drift.
- It uses **gender and country**. A real bank would need a fairness review, possibly removing them and checking performance across groups.
- The suggested actions are simple rules built on top of SHAP, not a tested retention strategy.

## Project structure

```
bank-churn-predictor/
├── streamlit_app.py            # the live app
├── src/features.py             # one place for data preparation (shared by training and app)
├── src/train.py                # trains and compares 3 models, writes models/ and outputs/
├── notebooks/train_colab.ipynb # one-click training in Google Colab
├── models/                     # xgb_model.json + model_info.json (used by the app)
├── outputs/                    # charts, metrics.json, RESULTS.md
├── data/sample_customers.csv   # example file for the batch tab
├── requirements.txt            # app (Streamlit Cloud)
└── requirements-train.txt      # training
```

## Run it yourself

```bash
pip install -r requirements-train.txt
python src/train.py --data path/to/Churn_Modelling.csv
streamlit run streamlit_app.py
```

## Tech stack

Python · pandas · scikit-learn · XGBoost · TensorFlow / Keras · SHAP · Matplotlib · Streamlit · Google Colab

## Credits

Dataset: "Churn Modelling" on [Kaggle](https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling). Only a 50-row sample, without names, is included here.

Built by **Syed Mudassir Husain** · [LinkedIn](https://www.linkedin.com/in/syedmudassirhusain)
