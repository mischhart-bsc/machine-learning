# Machine Learning Projects

A collection of three end-to-end machine-learning projects, each worked through as a full workflow — from data exploration to from-scratch model implementations and comparisons with standard libraries. Several core algorithms (Ridge Regression, a Multi-Layer Perceptron, k-Nearest-Neighbours, PCA and K-Means) are implemented from scratch following the scikit-learn estimator API, alongside benchmarks against established scikit-learn models.

The notebooks are written as narrative walkthroughs: each section states the problem, shows the approach and code, and discusses the results.

## Projects

### [01 — Regression](01_regression/01_regression.ipynb)
**Predicting used-motorcycle prices.**
Exploratory data analysis, a from-scratch **Ridge Regression** (batch & stochastic gradient descent and the normal equation), a from-scratch **k-Nearest-Neighbours regressor**, model selection with cross-validation, and a benchmark of standard regressors (Ridge, Lasso, kNN, Random Forest, Gradient Boosting). Covers regularization, the bias-variance trade-off and learning curves.
*Dataset: `moto.csv` (included).*

### [02 — Classification & Neural Networks](02_classification-and-neural-networks/02_classification-and-neural-networks.ipynb)
**Classifying wine quality from physico-chemical measurements.**
Data cleaning and EDA on a strongly imbalanced, multi-class target, a logistic-regression baseline, a from-scratch **Multi-Layer Perceptron** (forward pass + backpropagation, fully vectorized, with gradient checking), a from-scratch **kNN classifier**, and a comparison with SVC, Random Forest, Extra Trees and Gradient Boosting. The target metric is the macro F1-score throughout.
*Datasets: `weine_train.csv`, `weine_test.csv`, `dev_data.csv` (included).*

### [03 — Unsupervised Learning](03_unsupervised-learning/03_unsupervised-learning.ipynb)
**Exploring the structure of ~790,000 solar spectra (NASA IRIS mission).**
A from-scratch **PCA** (via SVD) implemented as a scikit-learn transformer, **Non-negative Matrix Factorization**, a from-scratch **K-Means**, **Gaussian Mixture Models** with model selection via BIC, and likelihood-based **anomaly detection** of the most atypical spectra.
*Dataset: the large `iris_sun_spectra.npy` array (≈ 790k × 240) is **not included**; the notebook ships with its computed outputs so all figures are visible. To re-run, place the file at `/data/iris_sun_spectra.npy`.*

## Running the notebooks

The notebooks are saved **with their computed outputs**, so all plots and results are visible without executing anything.

To re-run them you need Python with `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, and additionally `mlxtend` (for the decision-region plot in project 02) and `tqdm`. Project 03 also requires the external IRIS dataset (see above).

## A note on the code

Each project implements several algorithms from scratch (with NumPy) to demonstrate the underlying mechanics, and then compares them against the equivalent scikit-learn implementations. The from-scratch classes follow the scikit-learn estimator API (`fit` / `predict` / `transform`), so they drop into `Pipeline` and `GridSearchCV` like any built-in estimator.
