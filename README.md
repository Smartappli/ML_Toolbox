# ML Toolbox

Three desktop interfaces let you explore PyCaret experiments on example datasets. Start with a question about a table of observations, then open the tool for its task.

| Task | Run from the repository root | Data used by the interface |
| --- | --- | --- |
| Regression or classification | `python ml_toolbox1.py` | Predict charges in `insurance` or the class label in `diabetes` |
| Time-series forecasting | `python ml_toolbox2.py` | Compare forecasts on the `airline` series with a three-period forecast horizon |
| Clustering or anomaly detection | `python ml_toolbox3.py` | Select models and initialize PyCaret with `jewellery` or `anomaly` |

## Installation status

The current requirements cannot resolve together. PyCaret 3.3.2's `parallel` extra requires Werkzeug earlier than 3.0, while this repository requires Werkzeug 3.1.8 or later. A compatible dependency set is needed before starting a fresh installation. [Project requirements](requirements.txt) · [PyCaret 3.3.2 on PyPI](https://pypi.org/project/pycaret/3.3.2/)

## Application entry point

Use a Python environment compatible with PyCaret 3.3.2 and a graphical desktop with Tk. From an activated virtual environment, install the [project requirements](requirements.txt).

```sh
python -m pip install -r requirements.txt
python ml_toolbox1.py
```

## First experiment

In the supervised tool, choose two regression models and click **Run Comparison**. The script loads the PyCaret insurance dataset, sets `charges` as the target and compares the selected models. You can request residual or prediction error plots. Keep the terminal open for the model output. PyCaret's example dataset loader needs access to its data source on the first run.

The scripts load the dataset names listed above directly. To use your own table, change the relevant dataset-loading and setup calls, including the target for a supervised experiment. The clustering and anomaly panels currently collect choices and initialize PyCaret. Their run buttons do not yet fit or rank the selected models.

## Regression & Classification (`ml_toolbox1.py`)

### Regression model choices

- Linear Regression (lr)
- Lasso Regression (lasso)
- Ridge Regression (ridge)
- Elastic Net (en)
- Least Angle Regression (lar)
- Lasso Least Angle Regression (llar)
- Orthogonal Matching Pursuit (omp)
- Bayesian Ridge (br)
- Automatic Relevance Determination (ard)
- Passive Aggressive Regressor (par)
- Random Sample Consensus (ransac)
- TheilSen Regressor (tr)
- Huber Regressor (huber)
- Kernel Ridge (kr)
- Support Vector Regression (svm)
- K Neighbors Regressor (knn)
- Decision Tree Regressor (dt)
- Random Forest Regressor (rf)
- Extra Trees Regressor (et)
- AdaBoost Regressor (ada)
- Gradient Boosting Regressor (gbr)
- MLP Regressor (mlp)
- Extreme Gradient Boosting (xgboost)
- Light Gradient Boosting Machine (lightgbm)
- CatBoost (catboost)
- Dummy Regressor (dummy)
- Bagging Regressor (bagging)
- Stacking Regressor (stacking)
- Voting Regressor (voting)

### Classification model choices

- Logistic Regression (lr)
- K Neighbors Classifier (knn)
- Gaussian Naive Bayes (nb)
- Decision Tree Classifier (dt)
- SVM - Linear Kernel (svm)
- SVM - Radial Kernel (rbfsvm)
- Gaussian Process Classifier (gpc)
- MLP Classifier (mlp)
- Ridge Classifier (ridge)
- Random Forest Classifier (rf)
- Quadratic Discriminant Analysis (qda)
- Ada Boost Classifier (ada)
- Gradient Boost Classifier (bgc)
- Linear Discriminant Analysis (lda)
- Extra Trees Classifier (et)
- Extreme Gradient Boosting (xgboost)
- Light Gradient Boosting Machine (lightgbm)
- CatBoost Classifier (catboost)
- Dummy Classifier (dummy)



## Time Series (`ml_toolbox2.py`)

### Forecasting model choices

- Naive Forecaster (naive)
- Grand Means Forecaster (grand_means)
- Seasonal Naive Forecaster (snaive)
- Polynomial Trend Forecaster (polytrend)
- ARIMA (arima)
- Auto ARIMA (auto_arima)
- Exponential Smoothing (exp_smooth)
- ETS (ets)
- Theta Forecaster (theta)
- STLF (stlf)
- Croston (croston)
- BATS (bats)
- TBATS (tbats)
- Prophet (prophet)
- Linear w/ Cond. Deseasonalize & Detrending (lr_cds_dt)
- Elastic Net w/ Cond. Deseasonalize & Detrending (en_cds_dt)
- Ridge w/ Cond. Deseasonalize & Detrending (ridge_cds_dt)
- Lasso w/ Cond. Deseasonalize & Detrending (lasso_cds_dt)
- Least Angular Regressor w/ Cond. Deseasonalize & Detrending (lar_cds_dt)
- Lasso Least Angular Regressor w/ Cond. Deseasonalize & Detrending (llar_cds_dt)
- Bayesian Ridge w/ Cond. Deseasonalize & Detrending (bs_cds_dt)
- Huber w/ Cond. Deseasonalize & Detrending (huber_cds_dt)
- Passive Aggressive w/ Cond. Deseasonalize & Detrending (par_cds_dt)
- Orthogonal Matching Pursuit w/ Cond. Deseasonalize & Detrending (omp_cds_dt)
- K Neighbors w/ Cond. Deseasonalize & Detrending (knn_cds_dt)
- Decision Tree w/ Cond. Deseasonalize & Detrending (dt_cds_dt)
- Random Forest w/ Cond. Deseasonalize & Detrending (rf_cds_dt)
- Extra Trees w/ Cond. Deseasonalize & Detrending (et_cds_dt)
- Gradient Boosting w/ Cond. Deseasonalize & Detrending (gbr_cds_dt)
- AdaBoost w/ Cond. Deseasonalize & Detrending (ada_cds_dt)
- Extreme Gradient Boosting w/ Cond. Deseasonalize & Detrending (xgboost_cds_dt)
- Light Gradient Boosting w/ Cond. Deseasonalize & Detrending (lightgbm_cds_dt)
- CatBoost Regressor w/ Cond. Deseasonalize & Detrending (catboost_cds_dt)



## Clustering & Anomaly Detection (`ml_toolbox3.py`)

### Clustering model choices

- K-Means Clustering (kmeans)
- Affinity Propagation (ap)
- Mean Shift Clustering (meanshift)
- Spectral Clustering (sc)
- Agglomerative Clustering (hclust)
- Density-Based Spatial Clustering (dbscan)
- OPTICS Clustering (optics)
- Birch Clustering (birch)
- K-Modes Clustering (kmodes)

### Anomaly detection model choices

- Angle-based Outlier Detection (abod)
- Clustering-Based Local Outlier (cluster)
- Connectivity-Based Local Outlier (cof)
- Isolation Forest (iforest)
- Histogram-based Outlier Detection (histogram)
- K-Nearest Neighbors Detector (knn)
- Local Outlier Factor (lof)
- One-class SVM detector (svm)
- Principal Component Analysis (pca)
- Minimum Covariance Determinant (mcd)
- Subspace Outlier Detection (sod)
- Stochastic Outlier Selection (sos)

## License

The original ML Toolbox code is licensed under the GNU Affero General Public License, version 3 only (`AGPL-3.0-only`). See the [full license](LICENSE). PyCaret, other third-party libraries and datasets you load retain their respective licenses and attribution requirements.
