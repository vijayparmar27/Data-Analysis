# L-12 & L-13: Expectation (Expected Value) & Linearity Properties (Data Dissection)

> **Videos Reviewed (`12:17` combined, exact match to `01:53:46–02:06:04`):**
>
> | Lecture | Title | Duration | Segment |
> | :--- | :--- | :---: | :--- |
> | **L-12** | [Expectation in Hindi (`ANT5BKtVatE`)](https://www.youtube.com/watch?v=ANT5BKtVatE) | `6:37` (`397s`) | `01:53:46–02:00:23` |
> | **L-13** | [Expectation Properties in Hindi (`hsn5tDoDbOk`)](https://www.youtube.com/watch?v=hsn5tDoDbOk) | `5:40` (`340s`) | `02:00:23–02:06:04` |
>
> **Channel:** [Data Dissection](https://www.youtube.com/@DataDissection) · **Series Position:** Directly follows **L-11** in [L11-Standard-Deviation-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L11-Standard-Deviation-Notes.md) (lays the foundation for Covariance and Correlation next).

---

## Contents

1. [Key Definitions & Core Explanations](#1-key-definitions--core-explanations)
2. [L-12: What Is Expectation? (Probability-Weighted Average)](#2-l-12-what-is-expectation-probability-weighted-average)
3. [L-12: Worked Example — Dice Gambling Game (+₹100 / −₹10)](#3-l-12-worked-example--dice-gambling-game-100--10)
4. [L-12: Large-Sample Link to Population Mean ($\mu$)](#4-l-12-large-sample-link-to-population-mean-mu)
5. [L-13: Properties of Expectation (Scaling & Linearity)](#5-l-13-properties-of-expectation-scaling--linearity)
6. [AI & Data Science Connections](#6-ai--data-science-connections)
7. [How to Pronounce the Math](#7-how-to-pronounce-the-math)
8. [Quick Self-Check](#8-quick-self-check)

---

## 1. Key Definitions & Core Explanations

- **Expectation / Expected Value ($E[X]$)**: Probability-weighted average of every possible value of $X$: $\sum_i x_i P(X = x_i)$ (discrete) or $\int x f(x)\,dx$ (continuous).
  - *Intuition:* The **long-run average payoff** if you repeated the random game infinitely many times.
- **Weighted Average Link**: Special case of weighted mean $\bar{x}_w$ where weights are probabilities $w_i = P(X = x_i)$ summing to `1`.
  - *Intuition:* Because $\sum P(X = x_i) = 1$, there's no need to divide by $\sum w_i$!
- **Payoff vs. Probability**: Probability measures *how often* an event happens; payoff $x_i$ measures *how big* the reward or cost is.
  - *Intuition:* A rare catastrophic loss (`1% × −₹10,000 = −₹100`) outweighs a frequent tiny gain (`99% × +₹1 = +₹0.99`)!
- **Law of Large Numbers (LLN)**: Sample average $\bar{x}_n = \frac{1}{n}\sum_{i=1}^n X_i$ converges to $E[X] = \mu$ as $n \to \infty$.
  - *Intuition:* Why casinos and insurance companies make predictable profits despite random individual bets.
- **Constant Expectation ($E[c] = c$)**: A non-random constant $c$ always takes value $c$ with probability `1`, so $E[c] = c \cdot 1 = c$.
  - *Intuition:* Adding a guaranteed `₹10` entry fee shifts expected payoff by exactly `−₹10`.
- **Scaling Property ($E[aX]$)**: $E[aX] = a\,E[X]$ for any constant $a \in \mathbb{R}$.
  - *Intuition:* Converting payoff from USD to INR (`× 80`) simply multiplies expected value by `80`.
- **Additivity ($E[X + Y]$)**: $E[X + Y] = E[X] + E[Y]$ for **any** two random variables (dependent or independent!).
  - *Intuition:* Expected sum always equals the sum of expectations — one of the most useful shortcuts in probability.
- **Linearity of Expectation**: Combined rule: $E[aX + bY + c] = a\,E[X] + b\,E[Y] + c$.
  - *Intuition:* Lets you pass $E[\,\cdot\,]$ straight through constants and `+`/`−` signs!
- **Marginal Probability**: $P(X = x_i) = \sum_j P(X = x_i, Y = y_j)$, obtained by summing a joint table across the other variable.
  - *Intuition:* Collapses a 2D table back down to one variable — why additivity works even when $X, Y$ are dependent!
- **$k$-th Moment ($E[X^k]$)**: Expected value of $X$ raised to power $k$ ($k=1$ is mean; $k=2$ is used in Variance).
  - *Intuition:* Building blocks describing a distribution's center ($k=1$), spread ($k=2$), skew ($k=3$), and tails ($k=4$).

> **Why $E[X]$ Can Be a Value You Can _Never_ Get:** In a single coin flip (`1` for Heads, `0` for Tails), $E[X] = 0.5$ — even though you can never flip half a head! Think of $E[X]$ as the **center of mass** of the probability distribution, not a promised single-trial outcome.

---

## 2. L-12: What Is Expectation? (Probability-Weighted Average)

In Hindi, *expectation* means **उम्मीद** (*"what should we expect on average?"*). Mathematically, **expected value** is a **probability-weighted average** of all possible outcomes:

$$
E[X] = \sum_{i} x_i \cdot P(X = x_i) \qquad \Bigl(\text{continuous: } E[X] = \int_{-\infty}^{+\infty} x\,f(x)\,dx\Bigr)
$$

where $x_i$ is the numeric **value / weight / payoff** of outcome $i$, and $P(X = x_i)$ is its probability.

### Why Probability Alone Isn't Enough (`01:54:47–01:56:35`)

The lecture illustrates this with a playful **risk analogy** (Shraddha Kapoor vs. The Great Khali, $10$ turns total):
- **Outcome A (Shraddha):** $9/10$ ($90\%$) chance, low impact ($m_n$ = face intact).
- **Outcome B (Khali):** $1/10$ ($10\%$) chance, severe impact ($m$ = face broken).

Looking *only* at probability predicts Outcome A. Expectation combines **probability AND severity**:

$$
E = \frac{9}{10}\,m_n + \frac{1}{10}\,m
$$

![Probability vs Impact Expected Value Intuition](./assets/35_l12_prob_vs_severity_matrix.svg)

---

## 3. L-12: Worked Example — Dice Gambling Game (+₹100 / −₹10)

Roll a fair 6-sided die (`01:56:40–01:58:35`):
- If **`3`** appears ($P = 1/6$): **Win `+₹100`**
- If **`1, 2, 4, 5, or 6`** appears (total $P = 5/6$): **Lose `−₹10`**

Compute the expected payoff per roll:

$$
E[X] = \underbrace{\frac{1}{6}(-10) + \frac{1}{6}(-10) + \frac{1}{6}(-10) + \frac{1}{6}(-10) + \frac{1}{6}(-10)}_{\text{faces } 1,\,2,\,4,\,5,\,6} + \underbrace{\frac{1}{6}(100)}_{\text{face } 3}
$$

$$
E[X] = -\frac{50}{6} + \frac{100}{6} = \frac{50}{6} = \frac{25}{3} \approx \mathbf{+₹8.33 \text{ per roll}}
$$

*(Matches the video's `"50/6 ≈ ₹8 something"`. Because $E[X] > 0$, this game is **profitable in the long run** — even though you lose `₹10` on 5 out of 6 rolls!)*

![Dice Game Weighted Contributions and 500-Roll Convergence Simulation](./assets/34_l12_dice_gambling_expectation.svg)

---

## 4. L-12: Large-Sample Link to Population Mean ($\mu$)

In a body-weight example (`50, 70, 80, 110, 125 kg`) across **`1 lakh` (`100,000`) people** (`01:58:35–01:59:40`):
- Rare extreme weights ($110, 125\text{ kg}$) occur with very small probabilities, so their weights settle smoothly into the overall average.
- As sample size $n \to \infty$, the sample average converges to the **expected value**, which equals the **population mean $\mu$**:

$$
E[X] = \mu \qquad \text{and} \qquad \lim_{n \to \infty} \bar{x}_n = E[X] = \mu
$$

---

## 5. L-13: Properties of Expectation (Scaling & Linearity)

### Property 1 — Scaling by a Constant (`02:00:34–02:01:48`)

For any constant $a \in \mathbb{R}$:

$$
E[aX] = a\,E[X]
$$

**Proof:** Multiplying every outcome by $a$ does not change its probability, so factor $a$ straight out of the summation:

$$
E[aX] = \sum_{i} (a x_i)\,P(X = x_i) = a \sum_{i} x_i\,P(X = x_i) = a\,E[X]
$$

*(Audio/ASR note: at `02:01:45` the transcript briefly says `"e ax = ax"` instead of `a E[X]` — corrected at `02:05:47` as `"a ex"`.)*

### Property 2 — Additivity (`02:01:56–02:05:35`)

For any two random variables $X$ and $Y$:

$$
E[X + Y] = E[X] + E[Y]
$$

**Proof (from video, assuming independence $P(x_i, y_j) = P(x_i)P(y_j)$):**

$$
\begin{aligned}
E[X + Y] &= \sum_{i}\sum_{j} (x_i + y_j)\,P(X = x_i, Y = y_j) \\
         &= \sum_{i} x_i P(x_i)\underbrace{\sum_{j} P(y_j)}_{1} + \sum_{j} y_j P(y_j)\underbrace{\sum_{i} P(x_i)}_{1} \\
         &= E[X] + E[Y]
\end{aligned}
$$

> **Important Generalization (Interview Bonus!):** $E[X + Y] = E[X] + E[Y]$ **does NOT actually require independence!** Even if $X$ and $Y$ are strongly dependent, summing the joint distribution over $j$ *always* collapses to the marginal $\sum_j P(x_i, y_j) = P(x_i)$ (see the $2 \times 2$ grid in the figure below).

### General Linearity of Expectation (Combined Rule)

For any constants $a, b, c \in \mathbb{R}$ and any random variables $X, Y$:

$$
E[c] = c \qquad \text{and} \qquad E[aX + bY + c] = a\,E[X] + b\,E[Y] + c
$$

![Properties of Expectation: Scaling E(aX) and Joint Marginal Collapse](./assets/36_l13_linearity_of_expectation.svg)

---

## 6. AI & Data Science Connections

- **Expectation Unlocks Variance & Covariance (next chapters!):**
  - $\text{Var}(X) = E\bigl[(X - \mu)^2\bigr] = E[X^2] - \bigl(E[X]\bigr)^2$
  - $\text{Cov}(X, Y) = E\bigl[(X - \mu_X)(Y - \mu_Y)\bigr] = E[XY] - E[X]\,E[Y]$
- **Machine Learning Loss = Expected Risk:** Training minimizes the empirical expectation of the loss $\frac{1}{n}\sum_{i=1}^n L\bigl(y_i, \hat{y}_i\bigr) \approx E\bigl[L(Y, \hat{Y})\bigr]$.
- **Reinforcement Learning & Business Decisions:** RL optimizes expected cumulative reward $E[\sum \gamma^t R_t]$; A/B tests and fraud teams compute **expected value** (probability $\times$ revenue/cost) rather than raw accuracy alone.

---

## 7. How to Pronounce the Math

### A. Symbol-by-Symbol Pronunciation Guide

| Symbol / Term | Name | How to Say It | Example |
| :--- | :--- | :--- | :--- |
| $E[X]$ | Expected value | *"E of X"* / *"the expected value of X"* | $E[X] \approx 8.33$ |
| $E[aX]$ | Scaled expectation | *"E of a X"* | $E[aX] = a\,E[X]$ |
| $E[X + Y]$ | Sum expectation | *"E of X plus Y"* | $E[X + Y] = E[X] + E[Y]$ |
| $\sum_i \sum_j$ | Double summation | *"the double sum over i and j"* | Joint expectation proof |
| $P(X = x_i, Y = y_j)$ | Joint PMF | *"the probability that X equals x-sub-i and Y equals y-sub-j"* | $2 \times 2$ joint table |
| $\mu$ | Greek mu | *"myoo"* (`/mjuː/`) — population mean | $E[X] = \mu$ |
| $E[X^2]$ vs. $(E[X])^2$ | Second moment vs. squared mean | *"E of X squared"* vs. *"E of X, quantity squared"* | Variance identity |
| $\int_{-\infty}^{+\infty} x f(x)\,dx$ | Continuous expectation | *"the integral from negative infinity to positive infinity of x times f of x, d x"* | Continuous PDF |
| **Linearity** | Operator property | *"LIN-ee-AIR-ih-tee"* | Scaling + additivity |

### B. Full Equations Read Aloud

| Equation | Spoken English |
| :--- | :--- |
| $E[X] = \sum_i x_i \cdot P(X = x_i)$ | *"The expected value of X equals the sum over i of x-sub-i times the probability that X equals x-sub-i."* |
| $E[X] = \frac{50}{6} = \frac{25}{3} \approx +₹8.33$ | *"E of X equals fifty-sixths, or twenty-five thirds, approximately positive eight rupees and thirty-three paise."* |
| $E[aX] = a\,E[X]$ | *"The expected value of a times X equals a times the expected value of X."* |
| $E[aX + bY + c] = a\,E[X] + b\,E[Y] + c$ | *"The expected value of a X plus b Y plus c equals a times E of X, plus b times E of Y, plus c."* |

### C. Quick Watchlist

- **Expected value might NEVER happen on one trial!** In the dice game, you can never win `₹8.33` on a single roll (you only ever get `+₹100` or `−₹10`) — $E[X]$ is the **long-run average**.
- **$E[XY] \neq E[X]\,E[Y]$ in general!** Additivity ($E[X+Y] = E[X]+E[Y]$) *always* holds, whereas **multiplicativity** ($E[XY] = E[X]E[Y]$) holds when $X$ and $Y$ are independent (or uncorrelated).
- **Parentheses matter:** $E[X^2]$ (*square first, then average*) is different from $(E[X])^2$ (*average first, then square*) — their difference is literally **Variance**!

---

## 8. Quick Self-Check

1. **You flip a fair coin: Heads = `+₹20`, Tails = `−₹10`. What is $E[X]$?**
   *Answer:* $E[X] = 0.5(20) + 0.5(-10) = 10 - 5 = \mathbf{+₹5}$ per toss.
2. **If $E[X] = 4$ and $E[Y] = 10$, find $E[2X - 3Y + 5]$.**
   *Answer:* By linearity: $2(4) - 3(10) + 5 = 8 - 30 + 5 = \mathbf{-17}$.
3. **Does $E[X + Y] = E[X] + E[Y]$ still work if $X$ and $Y$ are dependent (e.g., height and weight)?**
   *Answer:* **Yes!** Linearity of expectation holds universally, with or without independence.
4. **If the dice game in L-12 costs `₹10` to play on *top* of losing `₹10` on non-3s (`+₹90` net on 3, `−₹20` otherwise), is it still favorable?**
   *Answer:* New $E[X_{\text{net}}] = E[X] - 10 \approx 8.33 - 10 = \mathbf{-₹1.67}$ per roll — **no**, now unfavorable!
