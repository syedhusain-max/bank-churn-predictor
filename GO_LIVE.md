# How to put the Churn Predictor live: step by step

Total time: about **1 hour**. Training takes only ~5 minutes, and no GPU is needed. Everything is free.

---

## Step 1: Put the code on GitHub (10 min)

1. github.com → **+** → **New repository** → name it **`bank-churn-predictor`** → **Public** → **Create repository**.
2. Click **"uploading an existing file"**.
3. Unzip `bank-churn-predictor.zip`, open the folder and drag **everything inside it** into the upload box: the folders `src`, `notebooks`, `models`, `outputs` and `data`, plus all the files. On Mac, press `Cmd + Shift + .` in Finder to show the hidden `.gitignore`.
4. Click **Commit changes**.

## Step 2: Train in Colab (10 min)

1. In your repo, open `notebooks/train_colab.ipynb` and click **Open in Colab**. Or go to colab.research.google.com → **GitHub** tab → paste your repo link.
2. In the first code cell, change `YOUR-USERNAME` to your GitHub username.
3. **Runtime → Run all**. No GPU is needed.
4. **The dataset step:** if a file picker appears, the automatic download didn't work. In that case:
   - Go to https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling (free sign-in), click **Download** and unzip it.
   - Upload `Churn_Modelling.csv` in the picker.
5. At the end it downloads **`churn-results.zip`**.

> Any red error? Copy it and send it to me.

## Step 3: Add the trained model to GitHub (5 min)

1. Unzip `churn-results.zip`. It contains `models`, `outputs` and `data`.
2. In your repo: **Add file → Upload files**. Drag in the three folders **`models`**, **`outputs`** and **`data`**. GitHub asks before replacing the placeholder files there; let it.
3. **Commit changes.**

## Step 4: Deploy the live app (10 min)

1. Go to **share.streamlit.io** and sign in **with GitHub**.
2. Click **Create app** → **Deploy a public app from GitHub**.
   - Repository: `YOUR-USERNAME/bank-churn-predictor`
   - Branch: `main`
   - Main file path: `streamlit_app.py`
   - App URL: pick something like `bank-churn-predictor`
   - **Advanced settings → Python version: 3.12**
3. Click **Deploy**. The first start takes 2–4 minutes. You then have a live link like `https://bank-churn-predictor.streamlit.app`.
4. Test it:
   - Click **"Example: at-risk customer"** and check the reasons make sense.
   - On the **Score a file** tab, download the sample file and upload it back.

## Step 5: Finish the README (15 min)

1. Take a screenshot of the app showing the at-risk example. Save it as **`app.png`** and upload it into a new **`docs`** folder. To make the folder, type `docs/app.png` as the file name when uploading, or create `docs/README.md` first.
2. Edit `README.md`:
   - Paste the table from `outputs/RESULTS.md` into **Results**, and fill in the business-view line.
   - Replace `YOUR-APP`, `YOUR-USERNAME` and `YOUR-LINKEDIN`.
3. Repo page → ⚙️ next to **About** → set the Website to your app link. Add these topics: `machine-learning`, `xgboost`, `shap`, `explainable-ai`, `streamlit`, `churn-prediction`.

## Step 6: Resume and LinkedIn

**Resume bullet.** Use your real numbers from `RESULTS.md`:

> **Bank Customer Churn Predictor**: Built an explainable churn model on 10,000 bank customers. Compared logistic regression, XGBoost and a Keras neural network; XGBoost reached **X ROC-AUC**, and targeting the top 10% riskiest customers reaches **X%** of churners. Added per-customer SHAP explanations and suggested retention actions, and deployed it as a live Streamlit app with batch CSV scoring. *[Live app] · [GitHub]*

**LinkedIn post (short):**

> A churn model is only useful if the retention team trusts it. So I built one that explains itself. 🏦
> • Compared logistic regression vs XGBoost vs a Keras neural network
> • XGBoost won (X ROC-AUC). On tabular data, trees often beat deep learning.
> • Every prediction shows *why*, using SHAP, plus a suggested action
> • Live demo: [link] · Code: [link]

## Interview prep: likely questions

- **Why PR-AUC and not just accuracy?** Only ~20% of customers churn. A model that says "nobody leaves" is 80% accurate and useless. PR-AUC measures how well it finds the minority class.
- **Why tune the threshold?** 0.5 is arbitrary. I picked the threshold that maximised F1 on validation data, and only then measured on the test set, so the result isn't over-optimistic.
- **What is SHAP?** It splits a prediction into how much each feature pushed it up or down compared with the average customer, based on game theory (Shapley values).
- **Why did the neural network not win?** With 10,000 rows and 10 features there's little for a deep model to learn that trees can't. Trees also handle feature interactions and skewed values with no scaling.
- **What about gender and country?** They're legally sensitive. I'd run a fairness check, compare performance by group, and probably drop them in production.
- **How would you put this into production?** Retrain monthly, monitor drift in the inputs and the churn rate, and A/B test the retention actions to prove they actually reduce churn.
