# Statistics for Data Analysis & AI/ML (NumPy, Pandas & Polars)

Hands-on `.ipynb` curriculum bridging your whiteboard notes in `assets/` with **real-life datasets** and **AI/ML pipelines** using **NumPy**, **Pandas**, and **Polars**.

## Notebooks & Asset Mapping

| Notebook | Covers `assets/` | Real-Life Examples | AI / ML Examples |
| :--- | :--- | :--- | :--- |
| [01_statistics_foundations_and_variables.ipynb](./01_statistics_foundations_and_variables.ipynb) | `02` Whiteboard, `03` Population vs Sample, `08` Variables, `09` Random Variables | College height survey, election exit poll sampling bias, delivery SLA probabilities | Random vs stratified train/test split, one-hot vs ordinal feature encoding, discrete classification vs continuous regression targets |
| [02_central_tendency_and_dispersion.ipynb](./02_central_tendency_and_dispersion.ipynb) | `04` Central Tendency, `05` Dispersion, `06` Sample Variance ($n-1$), `07` Std Dev | Startup salary outliers (Mean vs Median), courier SLA consistency, hospital readmissions | Leakage-free imputation, `StandardScaler` (Z-score), KNN distance distortion, `VarianceThreshold` pruning, Monte Carlo proof of Bessel's correction |
| [03_distributions_quantiles_and_outliers.ipynb](./03_distributions_quantiles_and_outliers.ipynb) | `10` Histograms & KDE, `11` Percentiles & Quartiles, `12` 5-Number Summary & IQR | Bimodal user sessions, API latency SLAs (`P50`/`P95`/`P99`), IoT sensor spikes, fintech fraud outliers | Gaussian KDE from scratch, log-transforming skewed regression targets (`log1p`), `RobustScaler` vs `StandardScaler`, Winsorization, `qcut` binning |
| [04_covariance_correlation_and_feature_selection.ipynb](./04_covariance_correlation_and_feature_selection.ipynb) | `13` Covariance, Pearson, Spearman & Feature Selection | Study hours vs score, house pricing, marketing ad diminishing returns, temperature confounder trap | Filter feature selection (`|r|` threshold), Spearman for non-linear monotonic features, multicollinearity instability in OLS regression |
| [05_inferential_stats_ab_testing_and_ml_eval.ipynb](./05_inferential_stats_ab_testing_and_ml_eval.ipynb) | `02` Inferential branch (Z-test, experiments) | E-commerce skewed AOV CLT, delivery time bootstrap CI, checkout UPI A/B test, A/A false positive trap | Test accuracy CI vs test-set size, paired bootstrap & permutation tests to check if Model B significantly beats Model A |

## Library Gotcha Quick-Reference

| Statistic | NumPy | Pandas | Polars | Watch Out! |
| :--- | :--- | :--- | :--- | :--- |
| Variance / Std | `np.var(x, ddof=1)` | `s.var()` (`ddof=1`) | `pl.col("x").var()` (`ddof=1`) | NumPy defaults to `ddof=0` (population); Pandas & Polars default to `ddof=1` (sample)! |
| Skewness | — | `s.skew()` | `pl.col("x").skew(bias=False)` | Polars defaults to `bias=True`; pass `bias=False` to match Pandas! |
| Quantiles | `np.quantile(x, q)` | `s.quantile(q)` | `pl.col("x").quantile(q, interpolation="linear")` | `df.describe()` in Polars uses `nearest` interpolation! |
| Spearman Rank | Rank with `argsort` + `np.corrcoef` | `df.rank().corr()` | `pl.corr(x, y, method="spearman")` | Pandas `corr(method="spearman")` requires `scipy`; `.rank().corr()` and Polars work without `scipy`! |
