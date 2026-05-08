# Smart-Buffer Optimizer

Predicting worst-case delivery time for a quick-commerce app using Quantile Regression.

---

## The Problem

Quick-commerce lives and dies by one promise: fast, reliable delivery. Predicting the *average* delivery time is not good enough operationally. If you tell a customer "your order arrives in 9.5 minutes" and half your deliveries take longer, half your customers are disappointed — every single day.

This project builds a model that predicts the **90th percentile** of delivery time instead of the mean. In plain terms: "There is a 90% chance your order arrives within X minutes." When X is shown to the customer as the ETA, approximately 9 in 10 orders arrive on time or early. That is the Smart Buffer.

---

## Approach

Instead of minimising Mean Squared Error (which targets the average), the model minimises the **Pinball Loss** at quantile q = 0.90:

```
L(y, y_hat) = 0.90 * (y - y_hat)      if y >= y_hat  (underprediction)
L(y, y_hat) = 0.10 * (y_hat - y)      if y  < y_hat  (overprediction)
```

This asymmetric loss function forces the model to lean toward higher predictions — because underestimating the buffer (and disappointing the customer) is penalised nine times more heavily than overestimating it.

---

## Project Structure

```
smart-buffer-optimizer/
│
├── smart_buffer_optimizer.ipynb    # Main notebook — full end-to-end project
├── README.md                       # This file
└── requirements.txt                # Python dependencies
```

The notebook is self-contained. It generates its own synthetic dataset, so no external data download is needed.

---

## Notebook Walkthrough

**Step 1 — Environment Setup**
All imports with inline comments explaining why each library is included.

**Step 2 — Synthetic Data Generation**
5000 synthetic delivery orders with 10 features: distance, traffic index, rain intensity, hour of day, peak hour flag, items count, day of week, store prep time, rider experience, and payment method. The data generating process uses realistic distributions (exponential for distance, beta for traffic, gamma for prep time) and a multiplicative log-normal noise model to produce right-skewed delivery times that mirror real-world behaviour.

**Step 3 — Data Cleaning**
Five explicit quality checks: shape and dtypes, missing value audit, duplicate detection, business logic constraints (no negative distances, valid rain codes, delivery time within operational bounds), and a full descriptive statistics review.

**Step 4 — Exploratory Data Analysis**
Five targeted plots, each answering a specific question about the data. The most important is the Rain x Traffic interaction chart, which shows that bad weather on congested roads compounds into worst-case delivery scenarios — the key insight driving the model design.

**Step 5 — Feature Engineering**
New features created from domain knowledge: explicit rain-traffic interaction term, cyclical sine/cosine encoding for hour and day of week (so the model understands that 11pm and 7am are temporally adjacent), experience-adjusted distance, a composite delivery difficulty index, and a night delivery flag.

**Step 6 — Train-Test Split**
80/20 random split with distribution checks on both halves to confirm the split is representative.

**Step 7 — Model Selection and Mathematical Foundation**
Derivation of the Pinball Loss, intuition for why it produces quantile predictions, and justification for choosing XGBoost over linear quantile regression (non-linear interactions, native quantile support, SHAP compatibility).

**Step 8 — Model Training**
XGBoost with `objective='reg:quantile'` and `quantile_alpha=0.90`. All hyperparameters commented with justification. A constant-prediction baseline is established first so there is a reference to beat.

**Step 9 — Model Evaluation**
Three metrics: Pinball Loss (the training objective), Coverage Rate (fraction of actual delivery times below the predicted buffer — target ~90%), and MAE for intuitive error magnitude. Visualisations include actual vs predicted scatter, residual distribution, and smart buffer ETA distribution.

**Step 10 — Cross-Validation**
5-fold cross-validation to confirm model stability. Low standard deviation across folds confirms the model is not overfit to a particular random split.

**Step 11 — SHAP Interpretability**
Four SHAP plots: summary beeswarm (feature importance + direction of impact), global importance bar chart, waterfall plot for a single high-buffer order ("why did this order get a 20-minute buffer?"), and dependence plots showing the rain-traffic interaction in SHAP space.

**Step 12 — Quantile vs Mean Comparison**
Direct business comparison: mean-predicting model achieves ~50% on-time rate; Smart Buffer model achieves ~90%. The difference — roughly 400 fewer disappointed customers per 1000 orders — is visualised and quantified.

**Step 13 — Conclusions and Next Steps**
Summary table, business recommendations (store prep time as the top actionable lever), honest caveats about synthetic data and model drift, and a roadmap for production deployment.

---

## Key Results

| Metric | Baseline (constant) | Mean XGBoost | Smart Buffer (q=0.90) |
|---|---|---|---|
| Customer on-time rate | ~50% | ~50% | ~90% |
| Pinball Loss | higher | moderate | lowest |
| Coverage Rate | fixed | ~50% | ~90% |
| Explainable | no | no | yes (SHAP) |

---

## Tech Stack

| Tool | Role |
|---|---|
| Python 3.10 | Core language |
| NumPy / Pandas | Data generation and manipulation |
| Matplotlib / Seaborn | Visualisation |
| SciPy | Statistical tests (skewness, KDE) |
| Scikit-learn | Train-test split, cross-validation, baseline metrics |
| XGBoost | Quantile regression model (`reg:quantile`) |
| SHAP | Model interpretability (TreeExplainer) |

---

## How to Run

**1. Clone or download the repository**

```bash
git clone https://github.com/your-username/smart-buffer-optimizer.git
cd smart-buffer-optimizer
```

**2. Create a virtual environment (recommended)**

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Launch Jupyter**

```bash
jupyter notebook smart_buffer_optimizer.ipynb
```

**5. Run all cells**

Use Kernel > Restart and Run All. The notebook generates its own data, so no external files are needed.

---

## Concepts Covered

- Quantile regression and the Pinball Loss function
- XGBoost gradient boosting internals and hyperparameter tuning
- SHAP (SHapley Additive exPlanations) from game theory to model interpretability
- Cyclical feature encoding with sine/cosine transformation
- Feature interaction engineering from domain knowledge
- Coverage rate as a business metric for quantile models
- Cross-validation for model stability assessment
- Synthetic data generation with realistic statistical distributions

---

## Limitations

This project is a portfolio demonstration built on synthetic data. Before production use:

- Validate on real historical delivery data from your operations system
- Replace random train-test split with chronological split to prevent data leakage
- Add formal hyperparameter tuning (Optuna or similar)
- Build a monitoring pipeline to track coverage rate drift over time and trigger retraining

---

## Author
Sandipan Acharjee,
Built as a Data Science portfolio project demonstrating end-to-end ML workflow for a quick-commerce last-mile delivery context.
