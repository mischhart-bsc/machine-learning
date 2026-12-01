# Machine Learning Projects

Three end-to-end ML projects. Each is a narrative walkthrough — problem, approach, code, discussion — and implements core algorithms **from scratch** (scikit-learn estimator API) alongside benchmarks against standard libraries.

| # | Project | Task | From scratch | Also used | Data |
|---|---------|------|--------------|-----------|------|
| 01 | [Regression](01_regression/01_regression.ipynb) | Predict used-motorcycle prices | Ridge Regression (BGD/SGD/normal eq.), kNN regressor | Ridge, Lasso, RF, Gradient Boosting | `moto.csv` ✅ |
| 02 | [Classification & Neural Networks](02_classification-and-neural-networks/02_classification-and-neural-networks.ipynb) | Classify wine quality (imbalanced, multi-class) | MLP (forward + backprop, vectorized), kNN classifier | Logistic Reg., SVC, RF, Extra Trees, Gradient Boosting | `weine_*.csv` ✅ |
| 03 | [Unsupervised Learning](03_unsupervised-learning/03_unsupervised-learning.ipynb) | Explore ~790k solar spectra (NASA IRIS) | PCA (via SVD), K-Means | NMF, Gaussian Mixture Models, anomaly detection | `iris_sun_spectra.npy` ⚠️ |

✅ included · ⚠️ not included (≈790k×240 array; notebooks keep their saved outputs — place at `/data/iris_sun_spectra.npy` to re-run)

---

## 01 — [Regression](01_regression/01_regression.ipynb)

Predicting used-motorcycle prices. A from-scratch **Ridge Regression** (batch & stochastic gradient descent and the normal equation) and **kNN regressor**, then cross-validated model selection and a benchmark of standard regressors — covering regularization, the bias-variance trade-off and learning curves.

| All optimizers converge to the same fit | Learning curve of the best model |
|:--:|:--:|
| <img src="assets/01_optimization-methods.png" width="420"> | <img src="assets/01_learning-curve.png" width="420"> |

## 02 — [Classification & Neural Networks](02_classification-and-neural-networks/02_classification-and-neural-networks.ipynb)

Classifying wine quality from physico-chemical measurements on a strongly imbalanced, multi-class target. A from-scratch **Multi-Layer Perceptron** (forward pass + backpropagation, fully vectorized, with gradient checking) and **kNN classifier**, benchmarked against logistic regression, SVC and tree ensembles. Target metric: macro F1.

| Decision regions learned by the from-scratch MLP | Confusion matrix on the test set |
|:--:|:--:|
| <img src="assets/02_decision-regions.png" width="420"> | <img src="assets/02_confusion-matrix.png" width="360"> |

## 03 — [Unsupervised Learning](03_unsupervised-learning/03_unsupervised-learning.ipynb)

Exploring the structure of ~790,000 solar spectra from NASA's IRIS mission. A from-scratch **PCA** (via SVD) and **K-Means**, plus **NMF**, **Gaussian Mixture Models** (model selection via BIC) and likelihood-based **anomaly detection**.

| Spectra projected onto the first two principal components | K-Means centroids (K=5) |
|:--:|:--:|
| <img src="assets/03_pca-density.png" width="420"> | <img src="assets/03_kmeans-centroids.png" width="420"> |

*NMF reconstruction — originals (blue) vs. 6-component reconstruction (green) for 100 spectra:*

<img src="assets/03_nmf-reconstruction.png" width="860">

---

## Running

Notebooks are saved **with outputs**, so all plots and results are visible without executing. To re-run: Python with `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, plus `mlxtend` and `tqdm` (and the IRIS dataset for project 03).
