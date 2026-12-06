# Data Distributions & Normalization Study Notes

## 1. Core Distribution Types
A probability distribution shows all possible values a variable can take and how likely they are.

### Discrete (Countable Whole Numbers)
* **Bernoulli:** Single yes/no trial (`0` or `1`).
* **Binomial:** Count of successes in $n$ trials (e.g., conversions out of 100 clicks).
* **Poisson:** Count of events in a fixed time/space (e.g., orders per hour).

### Continuous (Measurable Ranges)
* **Normal (Gaussian):** Symmetric bell curve; values cluster around the mean.
* **Uniform:** Every value in a range has an equal probability.
* **Exponential:** Time between events in a Poisson process.
* **Log-Normal:** Right-skewed data (`> 0`) whose log is normal (e.g., prices, income).

---

## 2. Identifying Distributions in Python
* **Visuals:**
  * Histogram: `sns.histplot(x, kde=True)` to inspect overall shape.
  * Q-Q Plot: `scipy.stats.probplot(x, plot=plt)` to test normality against a straight diagonal line.
* **Skewness:** `df['col'].skew()` (`0` = symmetric, `> 1` or `< -1` = heavily skewed).
* **Auto-fit:** `Fitter(data, distributions=['norm', 'lognorm', 'expon']).fit()` ranks closest matches by error.

---

## 3. Converting to Normal (Transformations)

| Method | Input Constraint | Best For | Limitation |
| :--- | :--- | :--- | :--- |
| **Log (`np.log1p`)** | `>= 0` (with `log1p`) | Quick fix for right skew | Fixed strength; doesn't fix left skew |
| **Box-Cox** | Strictly `> 0` | Single-peaked skewed data | Fails on `<= 0`, multi-modal, or uniform data |
| **Yeo-Johnson** | Any number (`-, 0, +`) | Single-peaked data with zeros/negatives | Fails on multi-modal or heavy zero-spikes |
| **QuantileTransformer** | Any number | Multi-modal, uniform, or extreme outliers | Distorts distances; overfits on small data |

---

## 4. Key Implementation Details

* **Prevent Data Leakage:** Always fit transformers **only on `X_train`**, then call `.transform()` on `X_test`. Never fit on the full dataset before splitting.
* **Model Dependency:**
  * **Use transforms for:** Linear models, logistic regression, neural networks, KNN, and PCA.
  * **Skip transforms for:** Tree-based models (`RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`).
* **Small Dataset Warning (`QuantileTransformer`):** Default `n_quantiles=1000` triggers warnings or overfits if training rows < 1,000; lower `n_quantiles` (e.g., `100`).

### Target Variable ($y$) Transforms
Use `TransformedTargetRegressor` when transforming a skewed target $y$ so predictions automatically inverse-transform back to original units:

```python
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PowerTransformer

model = TransformedTargetRegressor(
    regressor=Ridge(),
    transformer=PowerTransformer(method="yeo-johnson")
)
model.fit(X_train, y_train)
preds = model.predict(X_test)
```

### Column-Specific Pipelines
Use `ColumnTransformer` to apply different transformations to specific columns:

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import PowerTransformer, QuantileTransformer

preprocessor = ColumnTransformer(
    transformers=[
        ("power", PowerTransformer(), ["price", "income"]),
        ("quantile", QuantileTransformer(output_distribution="normal", n_quantiles=100), ["bimodal_col"]),
    ],
    remainder="passthrough",
)
```
