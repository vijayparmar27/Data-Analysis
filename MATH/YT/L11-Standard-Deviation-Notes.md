# L-11: Variance, Standard Deviation & MAD — Video Notes (Data Dissection)

> **Video:** [L-11 | Standard Deviation in Hindi | Data Science, AI, Machine Learning (`kdqTXtomMT8`)](https://www.youtube.com/watch?v=kdqTXtomMT8)
> **Channel:** [Data Dissection](https://www.youtube.com/@DataDissection) · **Duration:** `8:25` (`505s`)
> **Series Position:** Directly follows **L-10** in [L10-Mean-Median-Mode-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L10-Mean-Median-Mode-Notes.md) (and complements [05. Measures of Spread.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/Statistics/Notes/05.%20Measures%20of%20Spread.md)). Transcript verified verbatim against the `01:45:22–01:53:46` segment.

---

## Contents

1. [Intuition, Variance ($\sigma^2$) & Standard Deviation ($\sigma$)](#1-intuition-variance-sigma2--standard-deviation-sigma)
2. [Mean Absolute Deviation ($\text{MAD}_{\text{mean}}$)](#2-mean-absolute-deviation-textmad_textmean)
3. [Why Square Deviations? (Car Company Example)](#3-why-square-deviations-car-company-example)
4. [Median Absolute Deviation — Ignoring Outliers](#4-median-absolute-deviation--ignoring-outliers)
5. [Master Comparison & AI/ML Connections](#5-master-comparison--aiml-connections)
6. [How to Pronounce the Math](#6-how-to-pronounce-the-math)
7. [Quick Self-Check](#7-quick-self-check)

---

## 1. Intuition, Variance ($\sigma^2$) & Standard Deviation ($\sigma$)

The **mean** tells you the *center* of a dataset; **standard deviation** tells you, on average, **how far points sit away from that mean**.

### Worked Dataset (`01:45:34–01:47:40`)
Data: $\{8, 9, 10, 11, 12\}$, with $n = 5$ and mean $\bar{x} = 10$.

- Raw deviations $(x_i - \bar{x})$: $-2,\; -1,\; 0,\; +1,\; +2$.
- Problem: They sum to **`0`**! Positive and negative distances cancel each other out.
- **Solution 1 (Variance):** Square each deviation before averaging:

$$
\sigma^2 = \frac{1}{n} \sum_{i=1}^{n} (x_i - \bar{x})^2 = \frac{(-2)^2 + (-1)^2 + 0^2 + 1^2 + 2^2}{5} = \frac{4 + 1 + 0 + 1 + 4}{5} = \frac{10}{5} = \mathbf{2.0}
$$

- **Standard Deviation ($\sigma$):** Take the **square root** of variance to bring spread **back to the original units** (undoes the squaring):

$$
\sigma = \sqrt{\sigma^2} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (x_i - \bar{x})^2} = \sqrt{2} \approx \mathbf{1.4142}
$$

> **Sample vs. Population Note:** The lecture uses denominator $n$ (**population variance**, $\sigma^2 = 2.0$). When estimating population variance from a **sample**, apply **Bessel's correction** ($n - 1$): $s^2 = \dfrac{10}{5 - 1} = 2.5$ and $s = \sqrt{2.5} \approx 1.581$ — see [05. Measures of Spread.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/Statistics/Notes/05.%20Measures%20of%20Spread.md).

---

## 2. Mean Absolute Deviation ($\text{MAD}_{\text{mean}}$)

Instead of squaring, you can remove minus signs with **absolute value** $\lvert x_i - \bar{x} \rvert$ (`01:48:06–01:49:23`):

$$
\text{MAD}_{\text{mean}} = \frac{1}{n} \sum_{i=1}^{n} \lvert x_i - \bar{x} \rvert = \frac{\lvert 8 - 10 \rvert + \lvert 9 - 10 \rvert + \lvert 10 - 10 \rvert + \lvert 11 - 10 \rvert + \lvert 12 - 10 \rvert}{5} = \frac{2 + 1 + 0 + 1 + 2}{5} = \frac{6}{5} = \mathbf{1.2}
$$

![Deviations from Mean showing raw cancellation and Absolute vs Squared bars](./assets/31_l11_deviations_from_mean.svg)

---

## 3. Why Square Deviations? (Car Company Example)

Why prefer **standard deviation** over $\text{MAD}_{\text{mean}}$ (`01:49:30–01:51:08`)?

- Suppose a **car company** analyzes how many cars each person buys. Most people buy $1$–$2$, while a few collectors/politicians buy **$50$–$100$** cars. The company still wants to know how extreme demand can swing.
- Compare the penalty contributed by a $100$-car outlier when mean $\bar{x} = 10$:
  - **Absolute (linear):** $\lvert 100 - 10 \rvert = \mathbf{90}$
  - **Squared (quadratic):** $(100 - 10)^2 = 90^2 = \mathbf{8{,}100}$ (**$90\times$ larger!**)
- **Squaring amplifies large deviations**, making Variance and SD deliberately **sensitive to extremes/outliers**.
- **Bonus ML Reason:** The squared function $d^2$ is smooth and differentiable everywhere (clean gradients at $d = 0$), whereas $\lvert d \rvert$ has a sharp V-shaped kink at $0$.

![Linear vs Squared Deviation Penalty Curve and Car Buyer Example](./assets/32_l11_linear_vs_squared_penalty.svg)

---

## 4. Median Absolute Deviation — Ignoring Outliers

Now flip the scenario (`01:51:08–01:53:45`): suppose you are running a **survey** (not selling luxury fleets!) and want the typical person's car ownership *without* letting `100` or `95`-car owners distort the spread.

Replace the **mean** $\bar{x}$ with the **median** $x_m$ ($\tilde{x}$):

- **Formula shown in the video (`01:53:19` — Mean Absolute Deviation about the Median):**
  $$
  \text{MeanAD}_{\text{median}} = \frac{1}{n} \sum_{i=1}^{n} \lvert x_i - x_m \rvert
  $$
- **Standard textbook definition (Median Absolute Deviation — fully outlier-proof):**
  $$
  \text{MAD}_{\text{median}} = \operatorname{median}_{i}\bigl(\lvert x_i - \tilde{x} \rvert\bigr)
  $$

### Side-by-Side Test: Adding Outlier `100` to `{8, 9, 10, 11, 12}`
*(Dataset becomes $\{8, 9, 10, 11, 12, 100\}$, mean $= 25.0$, median $\tilde{x} = 10.5$.)*

- **Population SD ($\sigma$):** $1.41 \longrightarrow \mathbf{33.57}$ *(huge jump — flags extremes!)*
- **$\text{MAD}_{\text{mean}}$:** $1.20 \longrightarrow \mathbf{25.00}$ *(pulled by shifted mean + $75$ distance)*
- **$\text{MeanAD}_{\text{median}}$ (video formula):** $1.20 \longrightarrow \mathbf{16.00}$ *(still pulled by $89.5/6$!)*
- **Standard $\text{MAD}_{\text{median}}$:** $1.00 \longrightarrow \mathbf{1.50}$ *(immune to a single extreme outlier!)*

![Comparison of all 4 Spread Measures on normal data vs Outlier 100](./assets/33_l11_spread_measures_comparison.svg)

---

## 5. Master Comparison & AI/ML Connections

| Measure | Formula (Population) | Outlier Sensitivity | Original Units? | Best Used When |
| :--- | :--- | :---: | :---: | :--- |
| **Variance ($\sigma^2$)** | $\dfrac{1}{n}\sum (x_i - \bar{x})^2$ | **Very High** | No (squared) | Math derivations, ANOVA, covariance |
| **Std. Deviation ($\sigma$)** | $\sqrt{\dfrac{1}{n}\sum (x_i - \bar{x})^2}$ | **High** | **Yes** | Symmetric data, Z-scores, tracking extremes |
| **$\text{MAD}_{\text{mean}}$** | $\dfrac{1}{n}\sum \lvert x_i - \bar{x} \rvert$ | Moderate | **Yes** | Linear error interpretation (analog of MAE) |
| **$\text{MeanAD}_{\text{median}}$** *(video)* | $\dfrac{1}{n}\sum \lvert x_i - x_m \rvert$ | Moderate | **Yes** | Spread around median when tail counts slightly |
| **Std. $\text{MAD}_{\text{median}}$** | $\operatorname{median}_i \lvert x_i - \tilde{x} \rvert$ | **None (robust)** | **Yes** | Robust outlier detection (Modified Z-score) |

### ML Connections
- **MSE vs. MAE Loss Functions:** Squaring errors in **MSE** ($\frac{1}{n}\sum(y_i - \hat{y}_i)^2$) mirrors **Variance** (penalizes big errors heavily), while **MAE** ($\frac{1}{n}\sum \lvert y_i - \hat{y}_i \rvert$) mirrors **MAD** (more robust to outliers).
- **Feature Standardization (Z-score):** $z = \dfrac{x - \mu}{\sigma}$ scales features to mean $0$ and SD $1$ for SVM, KNN, Logistic Regression, and Neural Networks.
- **Robust Scaling:** `sklearn.preprocessing.RobustScaler` centers by the **median** and scales by IQR (same outlier-resistant mindset as $\text{MAD}_{\text{median}}$).

---

## 6. How to Pronounce the Math

### A. Symbol-by-Symbol Pronunciation Guide

| Symbol / Term | Name | How to Say It | Example |
| :--- | :--- | :--- | :--- |
| $\sigma$ | Lowercase Greek sigma | *"sigma"* (`/ˈsɪɡmə/`) — population SD | $\sigma \approx 1.414$ |
| $\sigma^2$ | Sigma squared | *"sigma squared"* — population variance | $\sigma^2 = 2.0$ |
| $s$, $s^2$ | Sample SD / variance | *"s"*, *"s squared"* | $s^2 = 2.5$ |
| $\sqrt{\sigma^2}$ | Square root | *"the square root of sigma squared"* | $\sqrt{2} \approx 1.414$ |
| $(x_i - \bar{x})^2$ | Squared deviation | *"the quantity x-sub-i minus x bar, squared"* | $(100 - 10)^2 = 8{,}100$ |
| $\lvert x_i - \bar{x} \rvert$ | Absolute deviation | *"the absolute value of x-sub-i minus x bar"* | $\lvert 8 - 10 \rvert = 2$ |
| $x_m$ or $\tilde{x}$ | Median notation | *"x sub m"* or *"x tilde"* | $x_m = 10.5$ |
| $n - 1$ | Bessel's denominator | *"n minus one"* (degrees of freedom) | Sample variance |
| **MAD** | Acronym | *"M-A-D"* (or *"mad"*) — always clarify *mean* vs *median*! | $\text{MAD}_{\text{median}}$ |
| $\operatorname{median}_i$ | Median operator | *"the median over all i of..."* | $\operatorname{median}_i \lvert x_i - \tilde{x} \rvert$ |

### B. Full Equations Read Aloud

| Equation | Spoken English |
| :--- | :--- |
| $\sigma^2 = \dfrac{1}{n}\sum_{i=1}^{n}(x_i - \bar{x})^2$ | *"Sigma squared equals one over n times the sum from i equals one to n of the quantity x-sub-i minus x bar, squared."* |
| $\sigma = \sqrt{\sigma^2} = \sqrt{2} \approx 1.414$ | *"Sigma equals the square root of sigma squared, which is the square root of two, approximately one point four one four."* |
| $\text{MAD}_{\text{mean}} = \dfrac{1}{n}\sum_{i=1}^{n}\lvert x_i - \bar{x} \rvert = 1.2$ | *"Mean absolute deviation equals one over n times the sum of the absolute value of x-sub-i minus x bar, which equals one point two."* |
| $\text{MAD}_{\text{median}} = \operatorname{median}_i\bigl(\lvert x_i - \tilde{x} \rvert\bigr)$ | *"Median absolute deviation equals the median over i of the absolute value of x-sub-i minus x tilde."* |

### C. Quick Watchlist
- **$\Sigma$ (capital Sigma) vs. $\sigma$ (lowercase sigma):**
  - **$\Sigma$** = **summation** (*"sum of"*).
  - **$\sigma$** = **standard deviation**.
  - **$\sigma^2$** = **variance**.
- **Ambiguity of `"MAD"`:** Both *Mean Absolute Deviation* and *Median Absolute Deviation* share the acronym `MAD` — always specify which one you mean!
- **Units Check:** Variance has **squared units** (e.g., $\text{rupees}^2$); Standard Deviation restores the **original units** (e.g., $\text{rupees}$).

---

## 7. Quick Self-Check

1. **Why can't we just average the raw deviations $(x_i - \bar{x})$ to measure spread?**
   *Answer:* Negative and positive deviations around the mean always sum to **zero** ($\sum (x_i - \bar{x}) = 0$).
2. **Compute population variance and SD of $\{4, 6, 8\}$ ($\bar{x} = 6$).**
   *Answer:* $\sigma^2 = \frac{(-2)^2 + 0^2 + 2^2}{3} = \frac{8}{3} \approx 2.67$, $\sigma = \sqrt{8/3} \approx 1.63$.
3. **Why did the car company prefer SD over MAD while the household survey preferred median-based deviation?**
   *Answer:* The car company wants sensitivity to large fleet buyers (`50`–`100` cars) so squaring amplifies them; the survey wants typical ownership (`1`–`2` cars) without extreme outliers distorting the spread.
4. **For `{8, 9, 10, 11, 12, 100}`, verify that standard `MAD_median = 1.5`.**
   *Answer:* $\tilde{x} = 10.5$. Absolute deviations: $\{2.5, 1.5, 0.5, 0.5, 1.5, 89.5\}$. Sorted: $\{0.5, 0.5, \mathbf{1.5}, \mathbf{1.5}, 2.5, 89.5\} \implies \text{median} = \frac{1.5 + 1.5}{2} = \mathbf{1.5}$.
