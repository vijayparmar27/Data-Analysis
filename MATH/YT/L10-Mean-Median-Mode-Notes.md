# L-10: Mean, Median, Mode & Weighted Mean — Video Notes (Data Dissection)

> **Video:** [L-10 | Mean,Median and Mode in Hindi | Data Science, AI, Machine Learning (`LFjkdZ9KWMo`)](https://www.youtube.com/watch?v=LFjkdZ9KWMo)
> **Channel:** [Data Dissection](https://www.youtube.com/@DataDissection) · **Duration:** `8:20` (`500s`)
> **Series Position:** Directly follows **L-9** in [L9-Random-Variables-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L9-Random-Variables-Notes.md) (and complements [04 Measures of Central Tendency in Statistics.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/Statistics/Notes/04%20Measures%20of%20Central%20Tendency%20in%20Statistics.md)). Transcript verified verbatim against the `01:37:01–01:45:22` segment.

---

## Contents

1. [Key Definitions & Core Explanations](#1-key-definitions--core-explanations)
2. [Mean (Arithmetic Average) & the Outlier Problem](#2-mean-arithmetic-average--the-outlier-problem)
3. [Median — Outlier-Robust Middle Value](#3-median--outlier-robust-middle-value)
4. [Mode — Most Frequently Occurring Value](#4-mode--most-frequently-occurring-value)
5. [Weighted Mean — College CGPA & Credit Sensitivity](#5-weighted-mean--college-cgpa--credit-sensitivity)
6. [When to Use Which & AI/ML Connections](#6-when-to-use-which--aiml-connections)
7. [How to Pronounce the Math](#7-how-to-pronounce-the-math)
8. [Quick Self-Check](#8-quick-self-check)

---

## 1. Key Definitions & Core Explanations

- **Measure of Central Tendency**: A single summary statistic locating the *"center"* or *"typical value"* of a distribution.
  - *Intuition:* One number trying to stand in for an entire column of data (mean, median, mode).
- **Arithmetic Mean ($\bar{x}$, $\mu$)**: Sum of all observations divided by count: $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$.
  - *Intuition:* The **seesaw balance point** of the data — every extreme value acts like a heavy weight pulling it!
- **Population ($\mu$) vs. Sample ($\bar{x}$)**: $\mu$ averages the *entire* population of size $N$; $\bar{x}$ averages an observed subset of size $n$.
  - *Intuition:* $\mu$ is usually unknown truth; $\bar{x}$ is our estimate from collected data.
- **Outlier**: An observation lying unusually far from the bulk of the remaining data (e.g., `1,000` fans vs. `8–12`).
  - *Intuition:* An extreme anomaly — can be a genuine rare case (billionaire income) or a data-entry typo.
- **Median ($\tilde{x}$)**: The `50th` percentile — middle value of the **sorted** data (average of middle two if $n$ is even).
  - *Intuition:* Splits the dataset strictly **50% below / 50% above**; ignores *how extreme* the outer values are!
- **Order Statistic ($x_{(k)}$)**: The $k$-th smallest observation after sorting $x_{(1)} \le x_{(2)} \le \dots \le x_{(n)}$.
  - *Intuition:* Formal label for *"sorted position #k"* used to define median and percentiles.
- **Mode**: The value(s) appearing with the **highest frequency** (`unimodal` = 1, `bimodal` = 2, `multimodal` = 3+).
  - *Intuition:* The *"most popular"* value — the only central measure that works on pure text labels!
- **Weighted Mean ($\bar{x}_w$)**: $\frac{\sum w_i x_i}{\sum w_i}$, where each observation $x_i$ carries importance weight $w_i \ge 0$.
  - *Intuition:* Like an ordinary mean where higher-credit courses (or larger groups) count more heavily.
- **Skewness**: Asymmetry of a distribution's tail (*right-skew*: long high tail; *left-skew*: long low tail).
  - *Intuition:* Tells you which way outliers are pulling the mean away from the median!
- **Robust Statistic**: A summary measure barely affected when a fraction of observations are corrupted or extreme.
  - *Intuition:* **Median** is robust (`50%` breakdown point); **Mean** has `0%` breakdown (one `∞` ruins it!).
- **Imputation**: Replacing missing (`NaN`) cells with a plausible substitute (mean, median, mode, or model prediction).
  - *Intuition:* Choosing **median** over mean for skewed income keeps missing-value fills realistic.

> **Skewness Rule of Thumb (How Mean, Median & Mode Line Up):**
> - **Symmetric (bell curve):** $\text{Mode} \approx \text{Median} \approx \text{Mean}$
> - **Right-skewed** (e.g., salaries, house prices — rare huge values pull right): $\text{Mode} < \text{Median} < \text{Mean}$
> - **Left-skewed** (e.g., easy exam scores — rare very low scores pull left): $\text{Mean} < \text{Median} < \text{Mode}$

---

## 2. Mean (Arithmetic Average) & the Outlier Problem

The **mean** summarizes a dataset with a single *"typical"* value — if you pick a random observation (e.g., student height or number of fans in a home), it gives the balancing point of the data:

$$
\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i = \frac{x_1 + x_2 + \dots + x_n}{n}
$$

*(For a full population, write $\mu = \dfrac{1}{N}\sum_{i=1}^{N} x_i$.)*

### Worked Example (`01:37:34–01:38:24`)

Dataset: $\{10, 11, 12, 9, 8\}$, with $n = 5$:

$$
\bar{x} = \frac{10 + 11 + 12 + 9 + 8}{5} = \frac{50}{5} = 10
$$

### The Flaw — Extreme Outliers (`01:38:33–01:39:31`)

Now include **Ambani's house**, which has **`1,000` fans**! The dataset becomes $\{8, 9, 10, 11, 12, 1000\}$ ($n = 6$):

$$
\bar{x}_{\text{with outlier}} = \frac{50 + 1000}{6} = \frac{1050}{6} = \mathbf{175}
$$

> **Exact Check (`01:39:04`):** YouTube's ASR miswrote `1050 / 6` as `150 / 6`, and the speaker mentally estimated *"around 180 / 170"* — the exact answer is **$175$** (a **$+1{,}650\%$** jump from $10$!).

An observation far above or below the general pattern (like $1{,}000$) is called an **outlier** *(formal mathematical definitions such as IQR fences and Z-scores come later alongside standard deviation)*. Clearly, $175$ does **not** represent a typical house ($9$–$10$ fans).

---

## 3. Median — Outlier-Robust Middle Value

The **median** ($\tilde{x}$) solves the outlier problem by focusing purely on **position** after sorting the data in ascending order: $x_{(1)} \le x_{(2)} \le \dots \le x_{(n)}$.

$$
\tilde{x} =
\begin{cases}
x_{\left(\frac{n+1}{2}\right)} & \text{if } n \text{ is odd} \\[6pt]
\dfrac{x_{\left(\frac{n}{2}\right)} + x_{\left(\frac{n}{2}+1\right)}}{2} & \text{if } n \text{ is even}
\end{cases}
$$

### Worked Examples (`01:39:41–01:40:33`)

1. **Odd $n = 5$ (no outlier):** Sort $\{11, 10, 12, 9, 8\} \to \{8, 9, \mathbf{10}, 11, 12\}$
   - Middle ($3$rd) value $\implies \tilde{x} = \mathbf{10}$.
2. **Even $n = 6$ (with Ambani's `1,000` outlier!):** Sorted $\{8, 9, \mathbf{10}, \mathbf{11}, 12, 1000\}$
   - Average the two middle values ($3$rd and $4$th):

     $$
     \tilde{x} = \frac{10 + 11}{2} = \mathbf{10.5}
     $$

While the **mean** explodes from $10 \to 175$, the **median** barely moves from $10 \to 10.5$ (**$+5\%$**)!

![Outlier Impact on Mean vs Median dot plot and before-after bar chart](./assets/28_l10_mean_vs_median_outlier.svg)

---

## 4. Mode — Most Frequently Occurring Value

The **mode** is the value with the **highest frequency (count)** in the dataset:

$$
\text{Mode}(X) = \arg\max_{x} \;\text{Count}(X = x)
$$

### Worked Example (`01:41:09–01:42:00`)

Fan counts observed across $n = 10$ homes (`2 + 1 + 3 + 2 + 2 = 10`):

| Fan Count ($x$) | `8` | `9` | **`10`** | `11` | `12` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Frequency** | `2` | `1` | **`3`** | `2` | `2` |

Since **`10`** occurs most often (`3` times), **$\text{Mode} = 10$**.

![Mode Frequency Bar Chart showing 10 as Mode with special cases](./assets/29_l10_mode_frequency_chart.svg)

---

## 5. Weighted Mean — College CGPA & Credit Sensitivity

When some observations matter **more** than others, assign a non-negative **weight** $w_i$ to each value $x_i$:

$$
\bar{x}_w = \frac{\sum_{i=1}^{n} w_i x_i}{\sum_{i=1}^{n} w_i}
$$

### Worked Example — College Grades (`01:42:05–01:45:18`)

Suppose you take **3 Core courses (`C1, C2, C3`)** and **2 Electives (`EC1, EC2`)**, graded out of `10`:

| Course | Type | Credits / Weight ($w_i$) | Grade ($x_i$) | Contribution ($w_i x_i$) | Share of Score |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `C1` | Core | $4$ | $8$ | $32$ | $31.7\%$ |
| `C2` | Core | $4$ | $8$ | $32$ | $31.7\%$ |
| `C3` | Core | $3$ | $7$ | $21$ | $20.8\%$ |
| `EC1` | Elective | $1$ | $9$ | $9$ | $8.9\%$ |
| `EC2` | Elective | $1$ | $7$ | $7$ | $6.9\%$ |
| **Total** | | **$\sum w_i = 13$** | | **$\sum w_i x_i = 101$** | **$100.0\%$** |

$$
\bar{x}_w = \frac{4(8) + 4(8) + 3(7) + 1(9) + 1(7)}{4 + 4 + 3 + 1 + 1} = \frac{32 + 32 + 21 + 9 + 7}{13} = \frac{101}{13} \approx \mathbf{7.77}
$$

*(Matches the video's `"7 point something, around 8"` at `01:44:18`.)*

### Weight Sensitivity Insight (`01:44:31–01:45:10`)

- **`C1` drops by `2` points (`8 → 6`):** Weighted score drops by $2 \times 4 = \mathbf{8}$ $\implies \dfrac{93}{13} \approx \mathbf{7.15}$ ($-0.62$ GPA).
- **`EC2` jumps by `3` points (`7 → 10`):** Weighted score rises by only $3 \times 1 = \mathbf{3}$ $\implies \dfrac{104}{13} = \mathbf{8.00}$ ($+0.23$ GPA).
- **Both together (`-8 + 3 = -5`):** $\dfrac{96}{13} \approx \mathbf{7.38}$ — GPA **still drops** because `C1` carries **$4\times$** the weight of `EC2`!

![Weighted Mean CGPA Course Contributions and What-If Sensitivity](./assets/30_l10_weighted_mean_gpa.svg)

---

## 6. When to Use Which & AI/ML Connections

| Measure | Robust to Outliers? | Works on Categorical Data? | Best Used For |
| :--- | :---: | :---: | :--- |
| **Mean ($\bar{x}$)** | **No** (pulled strongly) | No | Symmetric numerical data without outliers |
| **Median ($\tilde{x}$)** | **Yes** | Ordinal (if numeric rank) | Skewed data (income, house prices, latencies) |
| **Mode** | **Yes** | **Yes** (best for nominal!) | Most common class, categorical missing-value imputation |
| **Weighted Mean ($\bar{x}_w$)** | Depends on weights | No | GPA, portfolio returns, weighted F1 / class-imbalanced loss |

### ML Connections

- **Missing-Value Imputation:** Use **median** for skewed numeric columns (e.g., salary), **mean** for clean symmetric numeric columns, and **mode** for categorical columns (e.g., city).
- **Weighted Averages in Evaluation:** `weighted` Precision/Recall/F1 weight each class's score by its support ($w_i = n_i$), exactly like credit-weighted GPA!
- **Deep Learning:** Softmax-weighted averages (Attention in Transformers!) compute $\sum_i w_i \mathbf{v}_i$ where $\sum_i w_i = 1$.

---

## 7. How to Pronounce the Math

### A. Symbol-by-Symbol Pronunciation Guide

| Symbol / Term | Name | How to Say It | Example |
| :--- | :--- | :--- | :--- |
| $\bar{x}$ | x-bar | *"x bar"* (sample mean) | $\bar{x} = 10$ |
| $\mu$ | Lowercase Greek mu | *"myoo"* (`/mjuː/`) (population mean) | $\mu = \frac{1}{N}\sum x_i$ |
| $\tilde{x}$ | x-tilde | *"x tilde"* (`/ˈtɪldə/`) (sample median) | $\tilde{x} = 10.5$ |
| $\bar{x}_w$ | Weighted mean | *"x bar sub w"* | $\bar{x}_w \approx 7.77$ |
| $x_{(k)}$ | $k$-th order statistic | *"x sub (k)"* / *"the k-th smallest value"* | Sorted list position |
| $\sum_{i=1}^{n} x_i$ | Summation | *"the sum from i equals one to n of x-sub-i"* | Numerator of mean |
| $w_i x_i$ | Weighted term | *"w-sub-i times x-sub-i"* | Credits $\times$ grade |
| $\arg\max_{x}$ | Argument of maximum | *"arg max over x"* (*"the value of x that maximizes..."*) | Mode definition |
| **Outlier** | Extreme point | *"OUT-ly-er"* | `1,000` fans |
| **Unimodal / Bimodal** | Number of peaks | *"YOO-nih-moh-dul"* / *"BY-moh-dul"* | 1 mode vs. 2 modes |
| **CGPA** | Cumulative GPA | *"C-G-P-A"* | Weighted grade average |

### B. Full Equations Read Aloud

| Equation | Spoken English |
| :--- | :--- |
| $\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i$ | *"x bar equals one over n times the sum from i equals one to n of x-sub-i."* |
| $\tilde{x} = \frac{x_{(n/2)} + x_{(n/2+1)}}{2}$ | *"x tilde equals the average of the n-over-two-th and the n-over-two-plus-one-th sorted values."* |
| $\text{Mode}(X) = \arg\max_x \text{Count}(X = x)$ | *"The mode of X is the value of x that maximizes the count of observations equal to x."* |
| $\bar{x}_w = \frac{\sum_{i=1}^{n} w_i x_i}{\sum_{i=1}^{n} w_i} = \frac{101}{13} \approx 7.77$ | *"x bar sub w equals the sum of w-sub-i times x-sub-i, divided by the sum of w-sub-i, which is one hundred one over thirteen, approximately seven point seven seven."* |

### C. Quick Watchlist

- **Always sort before Median!** Never take the middle element of an unsorted list.
- **Note on `Mean` vs. `Weighted Mean`:** An ordinary mean is simply a weighted mean where all weights are equal ($w_i = 1$, so $\sum w_i = n$).
- **Don't confuse `argmax` with `max`:** $\max$ returns the **highest frequency** (`3`), whereas $\arg\max$ returns **which value** achieved it (`10` fans = the Mode!).

---

## 8. Quick Self-Check

1. **Find Mean, Median, and Mode of $\{2, 3, 3, 4, 100\}$.**
   *Answer:* Mean $= 112/5 = 22.4$ (skewed by `100`), Median $= 3$, Mode $= 3$.
2. **In the CGPA example, why did $+3$ on `EC2` fail to offset $-2$ on `C1`?**
   *Answer:* Net numerator change is $(+3 \times 1) + (-2 \times 4) = 3 - 8 = -5$, lowering GPA from $7.77$ to $7.38$.
3. **What is the median of the unsorted list $\{40, 10, 30, 20\}$?**
   *Answer:* Sort first: $\{10, 20, 30, 40\}$. Even $n = 4 \implies \frac{20 + 30}{2} = 25$.
4. **In `{8, 9, 10, 11, 12}` (every value appears once), what is the mode?**
   *Answer:* **No mode** (all values share the same frequency of `1`).
