# L-15: Pearson's Correlation Coefficient — Scale Invariance, Proofs & Quiz (Data Dissection)

> **Video:** [L-15 | Correlation in Hindi | Data Science, AI, Machine Learning (`XyfKR5kgIiQ`)](https://www.youtube.com/watch?v=XyfKR5kgIiQ)
> **Channel:** [Data Dissection](https://www.youtube.com/@DataDissection) · **Duration:** `10:21` (`621s`)
> **Series Position:** Directly follows **L-14** in [L14-Covariance-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L14-Covariance-Notes.md) (and complements [13. Correlation-And-Coefficient.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/Statistics/Notes/13.%20Correlation-And-Coefficient.md)). Transcript verified verbatim against the `02:18:22–02:28:43` segment.

---

## Contents

1. [Key Definitions & Core Explanations](#1-key-definitions--core-explanations)
2. [Why Covariance Isn't Enough — Scale Dependence (INR vs. USD)](#2-why-covariance-isnt-enough--scale-dependence-inr-vs-usd)
3. [Pearson's Correlation Formula & Range](#3-pearsons-correlation-formula--range)
4. [Proof: Any Straight Line $y = mx + c$ Gives $r = \pm 1$](#4-proof-any-straight-line-y--mx--c-gives-r--pm-1)
4. [Intuition & Correlation Spectrum ($r \in [-1, +1]$)](#4-intuition--correlation-spectrum-r-in--1-1)
6. [Worked Two-Part Visual Quiz: Steep Line A vs. Shallow Line B](#6-worked-two-part-visual-quiz-steep-line-a-vs-shallow-line-b)
7. [Covariance vs. Correlation & AI/ML Connections](#7-covariance-vs-correlation--aiml-connections)
8. [How to Pronounce the Math](#8-how-to-pronounce-the-math)
9. [Quick Self-Check](#9-quick-self-check)

---

## 1. Key Definitions & Core Explanations

- **Pearson Correlation ($\rho_{X,Y}$ / $r_{X,Y}$)**: Standardized covariance: $\frac{\text{Cov}(X, Y)}{\sigma_X \sigma_Y}$, always inside $[-1, +1]$.
  - *Intuition:* Measures **both direction and tightness** of a straight-line relationship, free of units!
- **Normalization (Standardizing)**: Dividing by $\sigma_X \sigma_Y$ — equivalent to taking covariance of the **Z-scores** of $X$ and $Y$.
  - *Intuition:* Puts every feature on a universal `[-1, +1]` ruler so you can compare apples, rupees, and years.
- **Scale & Shift Invariance**: Adding constants ($X + b$) or multiplying by positive constants ($aX$, $a > 0$) leaves $r$ unchanged.
  - *Intuition:* Converting salary from INR to USD (`÷ 80`) or °C to °F never changes how tightly linear the data is!
- **Unitless Quantity**: Numerator and denominator carry identical product units ($\text{unit}_X \cdot \text{unit}_Y$), canceling completely.
  - *Intuition:* `r = 0.85` is a pure number — never write `"0.85 meters"` or `"0.85 INR"`.
- **Cauchy–Schwarz Inequality**: $\lvert \text{Cov}(X, Y) \rvert \le \sigma_X \sigma_Y$ for all finite-variance random variables.
  - *Intuition:* The exact mathematical guarantee proving Pearson correlation can **never** exceed `+1` or drop below `−1`.
- **Sign Function ($\operatorname{sign}(m)$)**: $+1$ if $m > 0$, $-1$ if $m < 0$, $0$ if $m = 0$.
  - *Intuition:* Why *every* tilted straight line yields $r = +1$ or $-1$, regardless of how steep or shallow it is!
- **Multicollinearity**: Two or more predictor features strongly linearly correlated with each other ($\lvert r \rvert$ close to `1`).
  - *Intuition:* Confuses linear regression coefficient weights (inflated variance / unstable signs).
- **Coefficient of Determination ($R^2$)**: Fraction of variance in $Y$ explained linearly by $X$; equals **$r^2$** in simple 1-feature OLS regression.
  - *Intuition:* If `r = 0.8`, then `64%` of $Y$'s variance tracks the straight-line trend with $X$.
- **Confounding Variable**: Hidden third variable driving both $X$ and $Y$ (e.g., *summer heat* driving ice-cream sales and drowning).
  - *Intuition:* The classic reason **correlation does not imply causation**!
- **Spearman Rank Correlation ($r_s$)**: Pearson correlation computed on the **ranks** of $X$ and $Y$ instead of raw values.
  - *Intuition:* Catches curved-but-monotonic trends (e.g., $y = e^x$ or $y = \log x$) and resists outliers!

> **Practical Strength Rule of Thumb (Context-Dependent!):**
> `|r| = 0.0–0.2` (negligible / very weak) · `0.2–0.5` (weak–moderate) · `0.5–0.8` (moderate–strong) · `0.8–1.0` (very strong). *(In noisy human behavior studies `r = 0.35` can be meaningful; in physics experiments `r = 0.95` might still look noisy!)*

---

## 2. Why Covariance Isn't Enough — Scale Dependence (INR vs. USD)

Before introducing correlation, the video highlights a major gap of **covariance** (`02:18:22–02:19:50`): **changing the units changes $\text{Cov}(X, Y)$!**

### Course Example: Age vs. Salary

- **Age ($X$):** $\{30, 35, 40\}$ years ($\bar{x} = 35$)
- **Salary in INR ($Y_{\text{INR}}$):** $\{₹10\text{L},\; ₹15\text{L},\; ₹20\text{L}\}$ ($\bar{y} = ₹15\text{L}$)

  $$
  \text{Cov}(X, Y_{\text{INR}}) = \frac{(-5)(-500{,}000) + 0 + (5)(500{,}000)}{3 - 1} = \mathbf{2{,}500{,}000} \;\text{INR}\cdot\text{yr}
  $$

- **Same Salary in USD ($Y_{\text{USD}} = Y_{\text{INR}} / 80$):** $\{\$12{,}500,\; \$18{,}750,\; \$25{,}000\}$

  $$
  \text{Cov}(X, Y_{\text{USD}}) = \frac{2{,}500{,}000}{80} = \mathbf{31{,}250} \;\text{USD}\cdot\text{yr}
  $$

Clearly $\text{Cov}(\text{Age}, \text{Salary}_{\text{INR}}) \neq \text{Cov}(\text{Age}, \text{Salary}_{\text{USD}})$ — even though the underlying relationship is **100% identical**! **Correlation** removes units completely, giving **`+1.00`** in both currencies.

![Scale Invariance of Pearson Correlation vs Covariance INR vs USD](./assets/40_l15_scale_invariance_inr_usd.svg)

---

## 3. Pearson's Correlation Formula & Range

**Pearson's correlation coefficient** ($\rho_{X, Y}$ for population, $r_{X, Y}$ for sample) divides covariance by the product of both standard deviations:

$$
\rho_{X, Y} = \frac{\text{Cov}(X, Y)}{\sigma_X \, \sigma_Y}
$$

Expanding the sample formula, the $\dfrac{1}{n-1}$ factors cancel cleanly between numerator and denominator (`02:23:04`):

$$
r_{X, Y} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \cdot \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}}
$$

- **Covariance range:** $(-\infty,\; +\infty)$ — unbounded, unit-dependent.
- **Correlation range:** **$[-1,\; +1]$** — bounded, **unitless**, and scale-invariant! *(By the Cauchy–Schwarz inequality, $\lvert \text{Cov}(X, Y) \rvert \le \sigma_X \sigma_Y$.)*

---

## 4. Proof: Any Straight Line $y = mx + c$ Gives $r = \pm 1$

Suppose every point lies on a straight line $y_i = mx_i + c$ with non-zero slope $m \neq 0$ (`02:21:42–02:24:05`). Then $\bar{y} = m\bar{x} + c$, so the intercept $c$ cancels:

$$
y_i - \bar{y} = (mx_i + c) - (m\bar{x} + c) = m(x_i - \bar{x})
$$

Substitute into $r_{X, Y}$:

$$
\begin{aligned}
r_{X, Y} &= \frac{\sum_{i=1}^{n} (x_i - \bar{x}) \cdot m(x_i - \bar{x})}{\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2} \cdot \sqrt{\sum_{i=1}^{n} m^2 (x_i - \bar{x})^2}} \\
         &= \frac{m \sum (x_i - \bar{x})^2}{\lvert m \rvert \sum (x_i - \bar{x})^2} = \frac{m}{\lvert m \rvert} = \operatorname{sign}(m) =
\begin{cases}
+1 & \text{if } m > 0 \\
-1 & \text{if } m < 0
\end{cases}
\end{aligned}
$$

> **Subtle Nuance:** Because $\sqrt{m^2} = \lvert m \rvert$ (always positive!), positive slopes give $+1$ and negative slopes give $-1$. For a perfectly flat line ($m = 0$), $\sigma_Y = 0$, so $r$ is **undefined** ($0/0$).

---

## 5. Intuition & Correlation Spectrum ($r \in [-1, +1]$)

**Whiteboard definition (`02:24:13–02:25:55`):**

> *"A statistical measure that expresses the extent to which two variables $X$ and $Y$ are **linearly related**."*

Practical reading: *"With how much accuracy can you **linearly** predict $Y$ if you know $X$?"*
- As points hug a straight line more tightly, $r$ moves toward $+1$ (or $-1$): e.g., $0.8 \to 0.9 \to 1.0$.

![Pearson Correlation Spectrum from minus 1 to plus 1](./assets/41_l15_correlation_spectrum.svg)

---

## 6. Worked Two-Part Visual Quiz: Steep Line A vs. Shallow Line B

Compare two perfect straight lines over the same $x$-spread (`02:26:03–02:28:40`) — e.g., **Line A** ($y = 3x$, steep) and **Line B** ($y = 0.5x$, shallow):

1. **Part 1 — Which has higher Covariance?**
   - **Answer: A.** Larger slope $m$ produces larger $y$-deviations: $\text{Cov}(X, mx + c) = m\,\text{Var}(X)$. (In the plot below: $7.50 > 1.25$.)
2. **Part 2 — Which has higher Correlation?**
   - **Answer: C ($A = B$).** Both are exact positive straight lines, so $m$ cancels out completely: $r_A = r_B = \mathbf{+1.00}$!

![Steep Line A vs Shallow Line B Covariance vs Correlation Quiz](./assets/42_l15_steep_vs_shallow_lines.svg)

---

## 7. Covariance vs. Correlation & AI/ML Connections

| Property | Covariance $\text{Cov}(X, Y)$ | Pearson Correlation $\rho_{X, Y}$ / $r$ |
| :--- | :---: | :---: |
| **Range** | $(-\infty,\; +\infty)$ | **$[-1,\; +1]$** |
| **Units** | Product of units (e.g., $\text{INR}\cdot\text{yr}$) | **Unitless** (pure number) |
| **Scale-Invariant?** | **No** (scales with units) | **Yes** (invariant to positive scaling) |
| **Slope-Sensitive on Lines?** | **Yes** ($\text{Cov} = m\,\text{Var}(X)$) | **No** (always $\pm 1$ for $m \neq 0$) |
| **Detects Non-Linear Curves?** | **No** ($y = x^2 \implies 0$) | **No** ($y = x^2 \implies 0$) |

### AI & Data Science Connections

- **Feature Selection & Multicollinearity:** Drop or combine highly correlated predictors ($\lvert r \rvert > 0.9$) in linear/logistic regression to stabilize coefficient estimates.
- **Simple Linear Regression $R^2$:** In single-feature OLS regression, the coefficient of determination equals **$R^2 = r^2$**!
- **Correlation $\neq$ Causation:** Ice-cream sales and drowning rates are strongly correlated only because *summer heat* drives both (confounding variable).
- **Non-Linear Alternative:** When relationships are curved (but monotonic), use **Spearman rank correlation ($r_s$)** instead of Pearson $r$.

---

## 8. How to Pronounce the Math

### A. Symbol-by-Symbol Pronunciation Guide

| Symbol / Term | Name | How to Say It | Example |
| :--- | :--- | :--- | :--- |
| $\rho_{X, Y}$ | Lowercase Greek rho | *"rho of X comma Y"* (`/roʊ/`, rhymes with *go*) | Population correlation |
| $r_{X, Y}$ | Sample Pearson $r$ | *"r of X comma Y"* (or just *"r"*) | $r = +0.90$ |
| $\sigma_X, \sigma_Y$ | Standard deviations | *"sigma sub X"*, *"sigma sub Y"* | Denominator of $\rho$ |
| $r \in [-1, +1]$ | Range membership | *"r lies in the closed interval from negative one to positive one"* | Bounded correlation |
| $\lvert m \rvert$ | Absolute value of $m$ | *"the absolute value of m"* | $\sqrt{m^2} = \lvert m \rvert$ |
| $\operatorname{sign}(m)$ | Sign function | *"the sign of m"* | $+1$ or $-1$ |
| $m \neq 0$ | Non-zero slope | *"m is not equal to zero"* | Avoids flat-line $0/0$ |
| $r_s$ | Spearman correlation | *"r sub s"* / *"Spearman's rho"* | Rank correlation |
| $R^2 = r^2$ | R-squared | *"capital R squared equals lowercase r squared"* | Simple OLS regression |
| **Cauchy–Schwarz** | Inequality name | *"KOH-shee shvarts"* | Proves $\lvert r \rvert \le 1$ |

### B. Full Equations Read Aloud

| Equation | Spoken English |
| :--- | :--- |
| $\rho_{X, Y} = \frac{\text{Cov}(X, Y)}{\sigma_X \, \sigma_Y}$ | *"Rho of X and Y equals the covariance of X and Y, divided by sigma sub X times sigma sub Y."* |
| $r = \frac{m}{\lvert m \rvert} = \operatorname{sign}(m)$ | *"r equals m over the absolute value of m, which is the sign of m."* |
| $\text{Cov}(X, mx + c) = m\,\text{Var}(X)$ | *"The covariance of X and m X plus c equals m times the variance of X."* |
| $\lvert \text{Cov}(X, Y) \rvert \le \sigma_X \sigma_Y$ | *"The absolute value of the covariance of X and Y is less than or equal to sigma sub X times sigma sub Y."* |

### C. Quick Watchlist

- **$\rho$ ("rho") vs. $p$ ("p-value"):** Greek $\rho$ looks like a rounded italic `p` — always pronounce it **"rho"** when talking about correlation!
- **Steeper slope $\neq$ higher correlation:** A $100\times$ steeper perfect line still has $r = +1.0$, not $r = +100$.
- **Zero correlation $\neq$ independence:** Just like covariance, Pearson $r = 0$ only rules out a **linear** trend (it still misses $y = x^2$).

---

## 9. Quick Self-Check

1. **You convert both `Height` (m $\to$ cm, $\times 100$) and `Weight` (kg $\to$ g, $\times 1{,}000$). What happens to Pearson $r$?**
   *Answer:* **Nothing** — $r$ stays **exactly the same** (positive scaling cancels out in numerator and denominator!).
2. **Every point satisfies $y = -5x + 12$. What is $r_{X, Y}$?**
   *Answer:* **$r = -1.00$** (since $m = -5 < 0$, $\operatorname{sign}(-5) = -1$).
3. **If $r = 0.85$ between `Study Hours` and `Exam Score`, what is $R^2$ for a simple linear regression?**
   *Answer:* $R^2 = r^2 = 0.85^2 = \mathbf{0.7225}$ ($72.25\%$ of variance explained linearly).
4. **Why is $r$ undefined for a horizontal line $y = 5$?**
   *Answer:* Because every $y_i = \bar{y} = 5$, so $\sigma_Y = 0$, causing division by zero ($0/0$).
