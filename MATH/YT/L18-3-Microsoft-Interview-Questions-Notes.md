# L-18(3): Microsoft Data Science Interview Questions — Expectation Variance & 3-Friends Bayes Trap (Data Dissection)

> **Video:** [L-18(3) Data Science Interview questions by Microsoft (`PfEc8aBHg98`)](https://www.youtube.com/watch?v=PfEc8aBHg98)
> **Channel:** [Data Dissection](https://www.youtube.com/@DataDissection) · **Duration:** `10:49` (`649s`)
> **Series Position:** Directly follows **L-18** in [L18-Z-Score-Bell-Curve-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L18-Z-Score-Bell-Curve-Notes.md). Prerequisite lectures linked in the video description: [L12-L13-Expectation-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L12-L13-Expectation-Notes.md) and [L11-Standard-Deviation-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L11-Standard-Deviation-Notes.md) (plus [L6-Bayes-Theorem-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L6-Bayes-Theorem-Notes.md) for Q2's Bayesian analysis). Transcript verified verbatim against the `03:08:23–03:19:12` segment.

---

## Contents

1. [Key Definitions & Core Explanations](#1-key-definitions--core-explanations)
2. [Q1: Fair Die Payout — Find Variance Using Expectation](#2-q1-fair-die-payout--find-variance-using-expectation)
3. [Q2: Three Friends & Rain — Video Answer (`8/27`) vs. Bayes Answer (`8/9`)](#3-q2-three-friends--rain--video-answer-827-vs-bayes-answer-89)
4. [Bonus Interview Follow-Up: Prior Rain Probability $p$](#4-bonus-interview-follow-up-prior-rain-probability-p)
5. [Video Slips & ASR Clarifications](#5-video-slips--asr-clarifications)
6. [How to Pronounce the Math](#6-how-to-pronounce-the-math)
7. [Quick Self-Check](#7-quick-self-check)

---

## 1. Key Definitions & Core Explanations

- **Variance via Expectation**: $\operatorname{Var}(X) = E[(X - \mu)^2] = E[X^2] - (E[X])^2$.
  - *Intuition:* Often *much* faster than computing every $(x_i - \mu)^2$ — just find $E[X]$ and $E[X^2]$!
- **First Moment ($E[X]$)**: Mean / balance point of the random variable's distribution.
  - *Intuition:* Average payout per die roll (`₹3.50`).
- **Second Moment ($E[X^2]$)**: Expected value of the **squared** variable: $\sum x_i^2 P(X = x_i)$.
  - *Intuition:* Always $\ge (E[X])^2$; the gap between them equals the variance!
- **Standard Deviation ($\sigma$)**: $\sqrt{\operatorname{Var}(X)}$ — restores spread to the **original units** (`₹`, not `₹²`).
  - *Intuition:* Typical swing around the mean (`₹1.71` for a fair die).
- **Unconditional vs. Conditional Probability**: $P(A)$ averages over the *entire* sample space; $P(A \mid B)$ restricts strictly to worlds where $B$ actually happened.
  - *Intuition:* Crucial Q2 distinction: `8/27` ignores that all 3 friends agreed; `8/9` conditions on it!
- **Prior (Base Rate) $p$**: Background probability $P(\text{Rain})$ *before* asking any friend.
  - *Intuition:* Necessary for any honest Bayes answer — why desert vs. monsoon shifts the posterior dramatically.
- **Posterior $P(\text{Rain} \mid \text{all YES})$**: Updated probability after observing unanimous agreement across 3 independent witnesses.
  - *Intuition:* `8/9` for equal prior (`p = 0.5`); `8p / (7p + 1)` in general!
- **Tipping Point (Break-Even Prior)**: Prior $p$ where posterior equals exactly `50%` ($8p / (7p + 1) = 0.5 \implies p = 1/9 \approx 11.1\%$).
  - *Intuition:* Even if a city only rains `1` in `8` days (`12.5%`), 3 YESes push rain odds above `50%`!
- **Exhaustive Agreement**: Once all 3 friends say `"YES"`, only `TTT` (if Rain) or `LLL` (if No Rain) remain logically consistent.
  - *Intuition:* Mixed events (`TTL`, `TLT`, etc.) require at least one `"NO"` — so they vanish from the denominator!

> **Interview Golden Habit (For Both Q1 and Q2):**
> - **For Q1:** Always derive $E[X^2] - (E[X])^2$ aloud in 3 lines using linearity of expectation — interviewers love seeing the proof before the arithmetic.
> - **For Q2:** Always ask *"Are we assuming equal prior $P(\text{Rain}) = 0.5$, and independent truth-telling?"* Stating assumptions explicitly separates senior DS candidates from rote memorizers!

---

## 2. Q1: Fair Die Payout — Find Variance Using Expectation

> **Problem (`03:08:25–03:08:55`):** You roll a fair 6-sided die and win ₹ equal to the number rolled ($X \in \{1, 2, 3, 4, 5, 6\}$, each with probability $1/6$). Find the **variance $\operatorname{Var}(X)$ using expectation**.

### Step 1: Derive the Variance–Expectation Identity (`03:09:46–03:13:15`)

Starting from variance as the **expected squared deviation** from the mean $\mu = E[X]$ and using **linearity of expectation**:

$$
\begin{aligned}
\operatorname{Var}(X)
  &= E\big[(X - \mu)^2\big] \\
  &= E\big[X^2 - 2\mu X + \mu^2\big] \\
  &= E[X^2] - 2\mu\,E[X] + \mu^2 \\
  &= E[X^2] - 2\mu^2 + \mu^2 \\
  &= E[X^2] - \mu^2 = \mathbf{E[X^2] - \big(E[X]\big)^2}
\end{aligned}
$$

### Step 2: Compute $E[X]$ and $E[X^2]$ (`03:13:16–03:16:17`)

- **Expected payout $E[X]$:**

  $$
  E[X] = \sum_{x=1}^{6} x \cdot \frac{1}{6} = \frac{1 + 2 + 3 + 4 + 5 + 6}{6} = \frac{21}{6} = \mathbf{₹3.50}
  $$

  *(Matches the arithmetic mean $\mu = 21/6 = 3.5$ because all 6 faces are equally likely.)*

- **Second moment $E[X^2]$:**

  $$
  E[X^2] = \sum_{x=1}^{6} x^2 \cdot \frac{1}{6} = \frac{1^2 + 2^2 + 3^2 + 4^2 + 5^2 + 6^2}{6} = \frac{1 + 4 + 9 + 16 + 25 + 36}{6} = \frac{\mathbf{91}}{6} \approx \mathbf{15.1667}
  $$

- **Exact Variance & Standard Deviation:**

  $$
  \operatorname{Var}(X) = \frac{91}{6} - (3.5)^2 = \frac{91}{6} - \frac{49}{4} = \frac{182 - 147}{12} = \frac{\mathbf{35}}{12} \approx \mathbf{2.9167}\;\text{₹}^2
  $$

  $$
  \sigma = \sqrt{\frac{35}{12}} \approx \mathbf{₹1.71}
  $$

![Microsoft Q1 Fair Die Payout Variance via Expectation](./assets/53_l18_3_dice_variance_expectation.svg)

---

## 3. Q2: Three Friends & Rain — Video Answer (`8/27`) vs. Bayes Answer (`8/9`)

> **Problem (`03:16:31–03:17:25`):** You independently ask 3 friends whether it will rain. **All 3 say "YES."** Each friend independently lies with probability $1/3$ (and tells the truth with probability $2/3$). **What is the probability that it will actually rain?**

Because this is a famous **Microsoft / InterviewBit** question with a subtle conditioning trap, keep **both** solutions straight:

### A. Video Solution (`03:17:33–03:19:08`) — Unconditional `P(TTT)`

The video multiplies the probability that each friend tells the truth:

$$
P(T_1 \cap T_2 \cap T_3) = \frac{2}{3} \times \frac{2}{3} \times \frac{2}{3} = \mathbf{\frac{8}{27} \approx 29.63\%}
$$

- **Why interviewers push back:** That denominator (`27`) still includes the `18` mixed cases (`TTL, TLT, LTT, TLL, LTL, LLT`) where the friends **disagree** — even though you *already observed* all 3 say **"YES"**!

### B. Full Bayesian Solution (Recommended for Interviews!)

Assume an equal prior $P(\text{Rain}) = P(\text{No Rain}) = 0.5$. Once **all 3 agree on "YES"**, only two worlds are possible:
- **Rain & all 3 tell truth (`TTT`):** $P(\text{Rain}) \cdot \left(\frac{2}{3}\right)^3 = 0.5 \cdot \frac{8}{27}$
- **No Rain & all 3 lie (`LLL`):** $P(\text{No Rain}) \cdot \left(\frac{1}{3}\right)^3 = 0.5 \cdot \frac{1}{27}$

By **Bayes' Theorem**:

$$
P(\text{Rain} \mid \text{all 3 say YES}) = \frac{0.5 \cdot \frac{8}{27}}{0.5 \cdot \frac{8}{27} + 0.5 \cdot \frac{1}{27}} = \frac{8}{8 + 1} = \mathbf{\frac{8}{9} \approx 88.89\%}
$$

> **Watch out for the `26/27` blog trap!** Some online posts write $1 - (1/3)^3 = 26/27 \approx 96.3\%$. That answers *"what is $P(\text{at least one friend tells the truth})$?"* — NOT *"it rains given all 3 agreed on YES"*, where mixed truth/lie combinations are impossible!

![Microsoft Q2 Three Friends and Rain Video 8/27 vs Bayes 8/9](./assets/54_l18_3_three_friends_bayes_tree.svg)

---

## 4. Bonus Interview Follow-Up: Prior Rain Probability $p$

A strong interviewer will immediately ask: *"What if we are in a desert where it rarely rains?"* Let $p = P(\text{Rain})$ be the prior (base rate):

$$
P(\text{Rain} \mid \text{all 3 say YES}) = \frac{p \cdot \frac{8}{27}}{p \cdot \frac{8}{27} + (1 - p) \cdot \frac{1}{27}} = \frac{8p}{8p + (1 - p)} = \frac{8p}{7p + 1}
$$

| Regime | Prior $p = P(\text{Rain})$ | Posterior $P(\text{Rain} \mid \text{all YES})$ | Takeaway |
| :--- | :---: | :---: | :--- |
| **Desert** | $0.10$ | $0.8 / 1.7 \approx \mathbf{47.06\%}$ | Still *less than 50%* despite 3 YESes! |
| **Equal prior** | $0.50$ | $4.0 / 4.5 = 8/9 \approx \mathbf{88.89\%}$ | Standard InterviewBit answer |
| **Monsoon** | $0.80$ | $6.4 / 6.6 \approx \mathbf{96.97\%}$ | Strong prior + 3 YESes $\implies$ near certain |

![Bonus Insight How Prior Rain Probability p Changes Bayes Posterior](./assets/55_l18_3_bayes_prior_sensitivity.svg)

---

## 5. Video Slips & ASR Clarifications

- **`03:09:10` (Variance vs. SD wording):** Speaker says *"if mean is ₹10 and variance is 2, values hover between 8 and 12"* — formally, **standard deviation $\sigma = \sqrt{\operatorname{Var}(X)}$** (not variance!) shares the same units as ₹. For the die example, mean is `₹3.50` and typical spread is **`σ ≈ ₹1.71`** (whereas variance is `2.9167 ₹²`).
- **`03:12:00` (Minor slip):** When pulling constant $\mu^2$ outside $E[\mu^2]$, speaker briefly says `"μ"` instead of `"μ²"`, then correctly writes `+ μ²` at `03:12:26`.
- **`03:13:53`:** Speaker catches missing $\sum$ symbol in $E[X] = \sum x P(X = x)$ and adds it right away.
- **`03:16:04` (ASR):** Auto-caption transcribes `"इंटू 3.5 का स्क्वायर"` (*into*), but the formula **subtracts** $3.5^2$: $\frac{91}{6} - 3.5^2 = \frac{35}{12} \approx 2.9167$.
- **`03:18:52–03:19:08` (Conditioning nuance):** Video reports `8/27 ≈ 29.6%` ($P(TTT)$). Mentioning **Bayes' Theorem → `8/9 ≈ 88.9%`** (equal prior) in a live interview shows complete mastery of conditional probability.

---

## 6. How to Pronounce the Math

### A. Symbol-by-Symbol Pronunciation Guide

| Symbol / Term | Name | How to Say It | Example |
| :--- | :--- | :--- | :--- |
| $\operatorname{Var}(X)$ | Variance of $X$ | *"var of X"* / *"the variance of X"* | $\operatorname{Var}(X) = 35/12$ |
| $E[X^2]$ | Second moment | *"E of X squared"* (square **before** taking expectation!) | $91/6 \approx 15.17$ |
| $(E[X])^2$ | Square of the mean | *"E of X, quantity squared"* (expectation **first**, then square!) | $3.5^2 = 12.25$ |
| $E[(X - \mu)^2]$ | Expected squared dev. | *"E of the quantity X minus mu, squared"* | Definition of variance |
| $P(T_1 \cap T_2 \cap T_3)$ | Joint probability | *"the probability of T one and T two and T three"* | $(2/3)^3 = 8/27$ |
| $P(\text{Rain} \mid \text{all YES})$ | Posterior probability | *"the probability of rain, given all three say yes"* | $8/9 \approx 88.89\%$ |
| $\frac{8p}{7p + 1}$ | Odds-weighted posterior | *"eight p over seven p plus one"* | General-prior solution |

### B. Full Equations Read Aloud

| Equation | Spoken English |
| :--- | :--- |
| $\operatorname{Var}(X) = E[X^2] - (E[X])^2$ | *"The variance of X equals the expected value of X squared, minus the square of the expected value of X."* |
| $\operatorname{Var}(X) = \frac{91}{6} - (3.5)^2 = \frac{35}{12} \approx 2.9167$ | *"Variance equals ninety-one sixths minus three point five squared, which equals thirty-five twelfths, or about two point nine two."* |
| $P(\text{Rain} \mid \text{all YES}) = \frac{8/27}{8/27 + 1/27} = \frac{8}{9}$ | *"The probability of rain given all three say yes equals eight twenty-sevenths divided by eight twenty-sevenths plus one twenty-seventh, which equals eight ninths."* |

### C. Quick Watchlist

- **$E[X^2]$ vs. $(E[X])^2$:** Saying *"E of X squared"* for both is ambiguous! Say **"E of X squared"** for $E[X^2]$ and **"E of X, quantity squared"** for $(E[X])^2$. Because $\operatorname{Var}(X) \ge 0$, **$E[X^2] \ge (E[X])^2$ always**!
- **Variance units:** Variance is in **squared units** (`₹²`); take $\sqrt{\cdot}$ to get standard deviation in **`₹`**.
- **In interviews, always state your prior $p$:** Whenever a Bayes question omits the base rate (like rain probability), explicitly say *"Assuming an equal prior $P(\text{Rain}) = 0.5$, the answer is `8/9`; for a general prior $p$, it is $8p/(7p + 1)$."*

---

## 7. Quick Self-Check

1. **You win `₹10` if a fair die rolls `6`, and `₹0` otherwise. Compute $E[X]$ and $\operatorname{Var}(X)$ using $E[X^2] - (E[X])^2$.**
   *Answer:* $E[X] = 10 \cdot \frac{1}{6} = \frac{5}{3} \approx \mathbf{₹1.67}$; $E[X^2] = 100 \cdot \frac{1}{6} = \frac{50}{3}$; $\operatorname{Var}(X) = \frac{50}{3} - \frac{25}{9} = \frac{125}{9} \approx \mathbf{13.89}\;\text{₹}^2$ *(check via Bernoulli: $10^2 \cdot \frac{1}{6} \cdot \frac{5}{6} = \frac{500}{36} = \frac{125}{9}$ ✓)*.
2. **In Q2, suppose `4` independent friends (instead of `3`) all say "YES," each lying with probability `1/3`, equal prior `p = 0.5`. What is $P(\text{Rain} \mid \text{all 4 YES})$?**
   *Answer:* $\dfrac{(2/3)^4}{(2/3)^4 + (1/3)^4} = \dfrac{16}{16 + 1} = \mathbf{\frac{16}{17} \approx 94.12\%}$.
3. **Why can't $E[X^2] - (E[X])^2$ ever be negative?**
   *Answer:* Because it equals $\operatorname{Var}(X) = E[(X - \mu)^2]$, an average of **non-negative squares** — it is `0` only when $X$ is constant!
4. **If `P(Rain) = 0.2` (dry climate) and `3` friends all say YES (`p_lie = 1/3`), is it more likely to rain or NOT rain?**
   *Answer:* $P(\text{Rain} \mid \text{all YES}) = \dfrac{8(0.2)}{7(0.2) + 1} = \dfrac{1.6}{2.4} = \mathbf{\frac{2}{3} \approx 66.67\%}$ — **more likely to rain!** *(The tipping point where posterior = `50%` is $p = 1/9 \approx 11.1\%$!)*
