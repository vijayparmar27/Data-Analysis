# L-17: Probability Distributions — PMF, PDF & CDF (Data Dissection)

> **Video:** [L-17 | Probability Distribution (PDF, CDF and PMF) in Hindi | Data Science, AI, Machine Learning (`_blV6Aacf3U`)](https://www.youtube.com/watch?v=_blV6Aacf3U)
> **Channel:** [Data Dissection](https://www.youtube.com/@DataDissection) · **Duration:** `20:56` (`1256s`)
> **Series Position:** Directly follows **L-16** in [L16-Binomial-Distribution-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L16-Binomial-Distribution-Notes.md) (and builds on [L9-Random-Variables-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L9-Random-Variables-Notes.md)). Transcript verified verbatim against the `02:34:41–02:55:36` segment.

---

## Contents

1. [Key Definitions & Core Explanations](#1-key-definitions--core-explanations)
2. [PMF — Probability Mass Function (Discrete)](#2-pmf--probability-mass-function-discrete)
3. [PDF — Probability Density Function (Continuous)](#3-pdf--probability-density-function-continuous)
4. [CDF — Cumulative Distribution Function (Both)](#4-cdf--cumulative-distribution-function-both)
5. [Worked 3-Part Example: Hitting a 3-Meter Rod (Uniform Distribution)](#5-worked-3-part-example-hitting-a-3-meter-rod-uniform-distribution)
6. [PMF vs. PDF vs. CDF Summary & AI/ML Connections](#6-pmf-vs-pdf-vs-cdf-summary--aiml-connections)
7. [Video Slips & ASR Clarifications](#7-video-slips--asr-clarifications)
8. [How to Pronounce the Math](#8-how-to-pronounce-the-math)
9. [Quick Self-Check](#9-quick-self-check)

---

## 1. Key Definitions & Core Explanations

- **PMF (Probability Mass Function)**: $p_X(k) = P(X = k)$ for **discrete** $X$; sums to `1` over all integer outcomes.
  - *Intuition:* *"How much probability **mass** sits directly on point $k$?"* Read straight off the bar height.
- **PDF (Probability Density Function)**: $f(x) \ge 0$ for **continuous** $X$; total integral $= 1$; $P(a \le X \le b) = \int_a^b f(x)\,dx$.
  - *Intuition:* *"How **crowded** (dense) are values near $x$?"* Like population density (people per km²): multiply density $\times$ width to get probability!
- **Density vs. Probability**: Density has units of `1 / unit(x)` and can exceed `1`; probability is unitless and always in `[0, 1]`.
  - *Intuition:* A flat PDF on `[0, 0.25]` has height `f(x) = 4`, yet its total probability area is `0.25 × 4 = 1.0`.
- **CDF (Cumulative Distribution Function)**: $F(x) = P(X \le x)$ — total probability accumulated from $-\infty$ up to $x$.
  - *Intuition:* A *"running total"* percentage — works cleanly for **both** discrete and continuous variables!
- **Definite Integral ($\int_a^b f(x)\,dx$)**: Signed area bounded by curve $f(x)$ and the x-axis between $a$ and $b$.
  - *Intuition:* Calculus equivalent of adding up infinitely many ultra-thin probability bars.
- **Derivative ($F'(x) = f(x)$)**: Slope (rate of change) of the CDF curve at point $x$ (continuous case).
  - *Intuition:* How fast cumulative probability is piling up right at $x$ — high PDF = steep CDF ramp!
- **Monotonically Non-Decreasing**: For any $x_1 < x_2$, $F(x_1) \le F(x_2)$ — never drops downward.
  - *Intuition:* Because you only ever *add* non-negative probabilities as you move right.
- **Right-Continuous Step Function**: Discrete CDF jumps upward at each integer; filled dot ($\bullet$) marks the included value, open dot ($\circ$) the excluded limit.
  - *Intuition:* Means $F(3)$ already *includes* $P(X = 3)$ — that's why it's defined as $P(X \le x)$, not $P(X < x)$!
- **Saturation**: As $x \to +\infty$, $F(x)$ approaches and stays flat at **`1.0` (`100%`)**.
  - *Intuition:* Once you've passed every possible outcome, you've accounted for `100%` of probability.
- **Continuous Uniform Distribution $U(a, b)$**: Constant density $f(x) = \frac{1}{b - a}$ across $[a, b]$, zero elsewhere.
  - *Intuition:* *"Every sub-interval of equal length is equally likely"* — exact model for the 3-meter rod!
- **Normal (Gaussian) Distribution**: Symmetric bell curve parameterized by mean $\mu$ and SD $\sigma$.
  - *Intuition:* Ubiquitous in nature and ML (measurement noise, CLT, z-scores).
- **Quantile / Inverse CDF (`ppf`)**: Given probability $q \in (0, 1)$, returns $x$ such that $F(x) = q$ (*percent-point function*).
  - *Intuition:* Reverses the question: *"Below what delivery time do `95%` of orders arrive?"*

> **Everyday Analogy (`Mass` vs. `Density`):** Imagine a 3-meter steel rod weighing `1 kg`.
> - **Mass at a single spot (PDF analogy):** An infinitely thin razor slice weighs **`0 kg`** — you must specify a *length* (say `0.3 m` slice $\to 0.3 \times \frac{1}{3} = 0.1\text{ kg}$).
> - **Linear density:** `1/3 kg/m` everywhere along the rod.
> - **Cumulative mass from `0` to `x` (CDF analogy):** `x / 3 kg`, smoothly climbing to **`1 kg`** at `x = 3 m`!

---

## 2. PMF — Probability Mass Function (Discrete)

A **PMF** assigns an exact probability $P(X = k)$ to every possible value of a **discrete random variable** (`02:35:04–02:37:35`):

$$
p_X(k) = P(X = k), \qquad 0 \le P(X = k) \le 1, \qquad \sum_{k} P(X = k) = 1
$$

- **Key intuition:** Outcomes are isolated integers — you **cannot** score `2.5` or `1.33` goals in football, so $P(X = 2.5) = 0$.
- **Reading the graph:** You read the probability of any specific value **directly from the bar height**.

### Course Example: Football Match Goals

The video lists match counts `{0: 10, 1: 30, 2: 50, 3: 10, 4: 5}` *(these sum to `105` matches — normalized below so total probability equals `1.0000`)*:

| Goals $k$ | Matches (Video Counts) | Normalized PMF $P(X = k)$ | Percentage |
| :---: | :---: | :---: | :---: |
| $0$ | $10$ | $10 / 105$ | $9.52\%$ |
| $1$ | $30$ | $30 / 105$ | $28.57\%$ |
| **$2$** | **$50$** | **$50 / 105$** | **$47.62\%$** *(mode)* |
| $3$ | $10$ | $10 / 105$ | $9.52\%$ |
| $4$ | $5$ | $5 / 105$ | $4.76\%$ |
| **Total** | **$105$** | **$105 / 105 = 1$** | **$100.00\%$** |

![PMF Probability Mass Function for Football Match Goals](./assets/46_l17_pmf_football_goals.svg)

---

## 3. PDF — Probability Density Function (Continuous)

A **PDF** $f(x)$ describes a **continuous random variable** — values that can fall anywhere on a real interval, like food delivery times (`30`, `40`, `40.55`, `41.33` min) (`02:37:45–02:43:08`).

### Core Properties

$$
f(x) \ge 0, \qquad \int_{-\infty}^{+\infty} f(x)\,dx = 1, \qquad P(a \le X \le b) = \int_{a}^{b} f(x)\,dx
$$

- **Area = Probability, NOT Height:** $f(x)$ is **probability density** (probability per unit of $x$ — it can even exceed `1`!).
- **Single point = zero:** For any continuous variable,

  $$
  P(X = 40.00) = \int_{40}^{40} f(x)\,dx = 0
  $$

  That is why you ask for an **interval** (*"between `50` and `60` minutes"*) instead of an exact instant.

### Course Example: Zomato / Swiggy Delivery Time

Using an illustrative Normal curve with mean $\mu = 60\text{ min}$ and standard deviation $\sigma = 10\text{ min}$, the **Normal (Gaussian) PDF** is:

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}}\, \exp\!\left(-\frac{1}{2}\left(\frac{x - \mu}{\sigma}\right)^2\right)
$$

The probability that food arrives between `50` and `60` minutes is the shaded integral:

$$
P(50 \le X \le 60) = \int_{50}^{60} f(x)\,dx \approx \mathbf{0.3413} \;\;(34.13\%)
$$

> **Practical Python Tip (`scipy.stats`):**
> - `norm.pdf(x, loc=60, scale=10)` returns the **curve height** $f(x)$ — *not* an interval probability!
> - To get the **shaded area** $P(50 \le X \le 60)$, subtract two CDF calls:
>   ```python
>   from scipy.stats import norm
>   prob = norm.cdf(60, loc=60, scale=10) - norm.cdf(50, loc=60, scale=10)  # 0.3413
>   ```

![PDF Probability Density Function for Food Delivery Time](./assets/47_l17_pdf_zomato_delivery_time.svg)

---

## 4. CDF — Cumulative Distribution Function (Both)

The **CDF** $F(x)$ gives the probability that $X$ takes a value **less than or equal to $x$** (`02:43:08–02:50:29`):

$$
F(x) = P(X \le x) =
\begin{cases}
\displaystyle\sum_{t \le x} P(X = t) & \text{(discrete)} \\[10pt]
\displaystyle\int_{-\infty}^{x} f(t)\,dt & \text{(continuous)}
\end{cases}
$$

- **Always non-decreasing** (monotonically increasing — you only add non-negative probabilities).
- **Starts at $0$** ($\lim_{x \to -\infty} F(x) = 0$) and **saturates at $1$** ($\lim_{x \to +\infty} F(x) = 1$).
- **Range:** $[0, 1]$ always (even when a continuous PDF's height exceeds `1`!).
- **Inverse relationship (continuous):** $f(x) = \dfrac{d}{dx} F(x)$.

### Course Example: Drawing `n = 5` Balls (Red Count $X$)

The video pairs the Binomial setup ($p = L/M$, `L` red balls out of `M` total) with an illustrative PMF for $k \in \{0, 1, 2, 3, 4, 5\}$ *(adjusted from `0.21` to `0.20` at `k = 4` so the PMF sums to exactly `1.00` instead of `1.01`)*:

| $k$ (Red Balls) | $0$ | $1$ | $2$ | $3$ | $4$ | $5$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PMF** $P(X = k)$ | $0.05$ | $0.10$ | $0.25$ | $0.30$ | $0.20$ *(video: `0.21`)* | $0.10$ |
| **CDF** $F(k) = P(X \le k)$ | $0.05$ | $0.15$ | $0.40$ | **$0.70$** | $0.90$ | **$1.00$** |

Notice how $P(X \le 3) = P(0) + P(1) + P(2) + P(3) = 0.05 + 0.10 + 0.25 + 0.30 = \mathbf{0.70}$ — you read it straight off the staircase at $x = 3$!

![PMF vs CDF Cumulative Probability Step Function for Red Balls](./assets/48_l17_cdf_red_balls_step.svg)

---

## 5. Worked 3-Part Example: Hitting a 3-Meter Rod (Uniform Distribution)

A person strikes a **3-meter rod** uniformly at random anywhere along $[0, 3]$ (`02:50:52–02:55:31`). Because position $x$ is **continuous**, the probability **density** is constant:

$$
f(x) =
\begin{cases}
\dfrac{1}{3}\;\text{m}^{-1} & \text{if } 0 \le x \le 3 \\[8pt]
0 & \text{otherwise}
\end{cases}
$$

1. **Part 1 — Probability of hitting between `0.2 m` and `0.5 m`:**

   $$
   P(0.2 \le X \le 0.5) = \text{width} \times \text{height} = (0.5 - 0.2) \times \frac{1}{3} = 0.3 \times \frac{1}{3} = \mathbf{0.1} \;\;(10\%)
   $$

2. **Part 2 — Probability of hitting the entire rod ($X \le 3$):**

   $$
   P(X \le 3) = (3 - 0) \times \frac{1}{3} = \mathbf{1} \;\;(100\%)
   $$

3. **Part 3 — CDF $F(x) = P(X \le x)$:**
   - $F(1) = 1 \cdot \frac{1}{3} = \frac{1}{3}$
   - $F(2) = 2 \cdot \frac{1}{3} = \frac{2}{3}$
   - $F(3) = 3 \cdot \frac{1}{3} = 1$

   $$
   F(x) =
   \begin{cases}
   0 & x < 0 \\
   x / 3 & 0 \le x \le 3 \\
   1 & x > 3
   \end{cases}
   $$

   *(A straight ramp from `(0, 0)` to `(3, 1)`, then flat at `1` forever!)*

![3-Meter Rod Continuous Uniform PDF and Piecewise Linear CDF](./assets/49_l17_uniform_rod_pdf_cdf.svg)

---

## 6. PMF vs. PDF vs. CDF Summary & AI/ML Connections

| Feature | PMF $P(X = k)$ | PDF $f(x)$ | CDF $F(x) = P(X \le x)$ |
| :--- | :---: | :---: | :---: |
| **Variable Type** | Discrete only | Continuous only | **Both** discrete & continuous |
| **Y-Axis Meaning** | Exact probability | **Density** (not probability!) | Cumulative probability |
| **Can Y Exceed `1`?** | **No** ($[0, 1]$) | **Yes** (if narrow interval!) | **No** ($[0, 1]$) |
| **How to Get $P(a \le X \le b)$** | Sum bars $\sum_{a}^{b}$ | Integrate area $\int_{a}^{b} f(x)\,dx$ | **$F(b) - F(a)$** (one subtraction!) |
| **Total Measure** | $\sum P(X = k) = 1$ | $\int_{-\infty}^{\infty} f(x)\,dx = 1$ | Saturates at $\lim_{x \to \infty} F(x) = 1$ |
| **Typical Plot** | Separated bars / stems | Smooth continuous curve | Non-decreasing step or S-curve |

### AI & Data Science Connections

- **Interval probabilities in Python:** `scipy.stats.<dist>.cdf(b) - .cdf(a)` works cleanly without numerical integration.
- **Density estimation (KDE):** `seaborn.kdeplot()` estimates a smooth PDF from finite continuous samples.
- **Sampling & Inverse Transform (`ppf`):** Inverting the CDF ($F^{-1}(u)$) powers random number generators and quantile calculations (`norm.ppf(0.95) ≈ 1.645`).
- **Up next in the series (`02:55:31`):** **Z-scores & the Standard Normal Distribution**.

---

## 7. Video Slips & ASR Clarifications

Quick fact-checks from reading the full Hindi transcript verbatim:
- **`02:37:48` (Naming):** Video calls PDF *"Probability **Distribution** Function"*. Standard name is **Probability _Density_ Function** (*CDF* is *Cumulative Distribution Function*).
- **`02:36:01–02:36:33` (Counts sum):** Speaker mentions `"100"` games, then gives counts `10, 30, 50, 10, 5`, which sum to **`105`** (normalized over `105` in Section 1).
- **`02:41:06` (ASR):** Auto-caption writes `"15 to 60 minutes"`, while the speaker clearly meant **`50 to 60 minutes`** (as stated at `02:40:07`, `02:40:20`, `02:40:34`).
- **`02:41:54` (`norm.pdf` vs `norm.cdf`):** `scipy.stats.norm.pdf()` returns **density height $f(x)$**, *not* the integrated area. Use `norm.cdf(b) - norm.cdf(a)` for interval probability.
- **`02:42:25–02:42:42` (ASR Gaussian formula):** Transcribed as `"e / 2π σ²"`; exact formula has **`1` in the numerator and a square root** $\dfrac{1}{\sigma\sqrt{2\pi}} e^{-\frac{1}{2}\left(\frac{x-\mu}{\sigma}\right)^2}$.
- **`02:45:51–02:46:08` (PMF sum):** Illustrative values `0.05, 0.10, 0.25, 0.30, 0.21, 0.10` sum to **`1.01`** (adjusted to `0.20` at `k = 4` in our chart so $\sum P = 1.00$). Also at `02:46:58`, `P(X = 0)` was omitted verbally when stating $P(X \le 3)$, though it *was* included in the running table (`0.05 → 0.15 → 0.40 → ...`).
- **`02:48:12` (Phrasing):** $P(X \le 5) = 1$ means *"out of `5` balls drawn, getting **0 to 5** red balls is guaranteed"*, not that all 5 balls are guaranteed to be red!
- **`02:51:01–02:51:43` (ASR & Density wording):** `"रोड"` = **rod**, `"बाहर"` = **bar**. Saying *"probability `1/3` at any point"* formally means **probability _density_ `1/3` per meter** (any exact point still has probability `0`).

---

## 8. How to Pronounce the Math

### A. Symbol-by-Symbol Pronunciation Guide

| Symbol / Term | Name | How to Say It | Example |
| :--- | :--- | :--- | :--- |
| $p_X(k) = P(X = k)$ | PMF | *"p sub X of k equals the probability that X equals k"* | Discrete bar height |
| $f(x)$ | PDF | *"f of x"* (probability density at $x$) | Height, NOT probability |
| $F(x) = P(X \le x)$ | CDF | *"capital F of x equals the probability that X is less than or equal to x"* | Note capital `F` vs. lowercase `f`! |
| $\int_a^b f(x)\,dx$ | Definite integral | *"the integral from a to b of f of x, d x"* | Area under PDF on $[a, b]$ |
| $\lim_{x \to +\infty} F(x) = 1$ | Limit at infinity | *"the limit as x approaches positive infinity of capital F of x equals one"* | CDF saturation |
| $\frac{d}{dx} F(x)$ | Derivative | *"d by d x of capital F of x"* (or *"F prime of x"*) | Recovers PDF from CDF |
| $\exp(\cdot)$ | Exponential | *"e to the power of..."* | $\exp(-z^2/2) = e^{-z^2/2}$ |
| $\text{m}^{-1}$ | Per meter | *"per meter"* / *"inverse meters"* | Density unit on a rod |
| $F(b) - F(a)$ | Interval probability | *"capital F of b minus capital F of a"* | Equals $P(a \le X \le b)$ |

### B. Full Equations Read Aloud

| Equation | Spoken English |
| :--- | :--- |
| $P(a \le X \le b) = \displaystyle\int_a^b f(x)\,dx = F(b) - F(a)$ | *"The probability that X lies between a and b equals the integral from a to b of f of x d x, which equals capital F of b minus capital F of a."* |
| $f(x) = \frac{1}{\sigma\sqrt{2\pi}}\,e^{-\frac{1}{2}\left(\frac{x-\mu}{\sigma}\right)^2}$ | *"f of x equals one over sigma times the square root of two pi, times e to the negative one-half times the quantity x minus mu over sigma, squared."* |
| $P(0.2 \le X \le 0.5) = (0.5 - 0.2) \cdot \frac{1}{3} = 0.1$ | *"The probability that X is between zero point two and zero point five equals zero point five minus zero point two, times one-third, which equals zero point one."* |

### C. Quick Watchlist

- **Lowercase `f(x)` vs. Capital `F(x)`:** Lowercase **`f`** = **PDF** (density curve); capital **`F`** = **CDF** (cumulative curve). Always say *"capital F"* aloud when reading CDF equations!
- **PDF $\neq$ "Probability Distribution Function":** Say **"Probability _Density_ Function"** for continuous PDFs, and **"Probability _Mass_ Function"** for discrete PMFs.
- **Density can exceed `1`:** A uniform distribution on $[0, 0.5]$ has constant PDF $f(x) = 2$ — completely valid because $0.5 \times 2 = 1$!

---

## 9. Quick Self-Check

1. **For a continuous random variable `X` (height in cm), what is $P(X = 170.000\ldots)$?**
   *Answer:* **`0`** — single points have zero width, so zero area under a PDF.
2. **A uniform PDF is defined on `[0, 0.5]` with constant height `f(x) = 2`. Is this valid even though `f(x) > 1`?**
   *Answer:* **Yes!** Total area $= (0.5 - 0) \times 2 = \mathbf{1.0}$. Densities only need $f(x) \ge 0$ and total area $= 1$.
3. **In the 3-meter rod problem, what is $P(1 \le X \le 2.5)$ using the CDF $F(x) = x/3$?**
   *Answer:* $F(2.5) - F(1) = \frac{2.5}{3} - \frac{1}{3} = \frac{1.5}{3} = \mathbf{0.5}$ (`50%`).
4. **Which `scipy.stats.norm` method returns $P(a \le X \le b)$ directly?**
   *Answer:* **`norm.cdf(b, mu, sigma) - norm.cdf(a, mu, sigma)`** (NOT `norm.pdf`).
