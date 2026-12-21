# L-18(2): PhonePe & PayPal Data Science Interview Questions — Base-Rate Fallacy & Boy–Girl Paradox (Data Dissection)

> **Video:** [L-18(2) Data Science Interview questions asked in PayPal and PhonePe (`-6Wi5wtccME`)](https://www.youtube.com/watch?v=-6Wi5wtccME)
> **Channel:** [Data Dissection](https://www.youtube.com/@DataDissection) · **Duration:** `6:44` (`404s`)
> **Series Position:** Directly follows **L-18(3)** in [L18-3-Microsoft-Interview-Questions-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L18-3-Microsoft-Interview-Questions-Notes.md) — and wraps up the **Probability** module before Statistics! Related foundations: [L6-Bayes-Theorem-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L6-Bayes-Theorem-Notes.md) and [L4-Conditional-Probability-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L4-Conditional-Probability-Notes.md). Transcript verified verbatim against the `03:19:12–03:25:56` segment.

---

## Contents

1. [Key Definitions & Core Explanations](#1-key-definitions--core-explanations)
2. [Q1 (PhonePe): Rare Disease Test & The Base-Rate Fallacy](#2-q1-phonepe-rare-disease-test--the-base-rate-fallacy)
3. [Why Precision Collapses When Prevalence Is Low (ML Connection)](#3-why-precision-collapses-when-prevalence-is-low-ml-connection)
4. [Q2 (PayPal): The Boy–Girl Paradox ("At Least One Is a Boy")](#4-q2-paypal-the-boygirl-paradox-at-least-one-is-a-boy)
5. [Video Slips & ASR Clarifications](#5-video-slips--asr-clarifications)
6. [How to Pronounce the Math](#6-how-to-pronounce-the-math)
7. [Quick Self-Check](#7-quick-self-check)

---

## 1. Key Definitions & Core Explanations

- **Base-Rate Fallacy**: Cognitive error of judging $P(D \mid +)$ solely by test accuracy while ignoring how rare $D$ actually is ($P(D)$).
  - *Intuition:* Even a `95%`-specific test produces mostly *false alarms* when hunting a `1-in-1,000` needle in a haystack!
- **Prevalence (Base Rate)**: Fraction of the total population that truly has the condition: $p = P(D)$.
  - *Intuition:* Controls the size of the healthy crowd generating false positives (`999` vs. `1`).
- **True Positive (`TP`) / False Positive (`FP`)**: `TP`: sick & tests `+`. `FP`: healthy & wrongly tests `+` (*Type I error / false alarm*).
  - *Intuition:* Precision measures how many `+` flags are `TP` instead of `FP`.
- **True Negative (`TN`) / False Negative (`FN`)**: `TN`: healthy & tests `−`. `FN`: sick & wrongly tests `−` (*Type II error / missed case*).
  - *Intuition:* Recall measures how many real `D` cases are caught (`TP`) instead of missed (`FN`).
- **Sensitivity / Recall (`TPR`)**: $P(+ \mid D) = \frac{\text{TP}}{\text{TP} + \text{FN}}$ — share of actual sick people correctly caught.
  - *Intuition:* Here `100%` — misses zero sick people, yet still yields poor precision!
- **Specificity (`TNR`)**: $P(- \mid \neg D) = \frac{\text{TN}}{\text{TN} + \text{FP}}$ — share of healthy people correctly cleared.
  - *Intuition:* Here `95%` (`1 − FPR = 1 − 0.05`).
- **False Positive Rate (`FPR`)**: $P(+ \mid \neg D) = \frac{\text{FP}}{\text{FP} + \text{TN}} = 1 - \text{Specificity}$.
  - *Intuition:* Share of *healthy* people falsely flagged (`5%` of `999 ≈ 50` false alarms!).
- **Precision (`PPV`)**: $P(D \mid +) = \frac{\text{TP}}{\text{TP} + \text{FP}}$ — share of positive flags that are truly sick.
  - *Intuition:* Answers *"I just tested positive — what are my real odds?"* (`1.96%`!).
- **Class Imbalance**: Dataset where one class is far rarer than another (e.g., `0.1%` fraud vs. `99.9%` normal).
  - *Intuition:* Exact ML parallel of rare disease prevalence; makes raw **accuracy** dangerously misleading!
- **Natural Frequencies**: Converting abstract percentages into concrete counts out of `1,000` (or `10,000`) people.
  - *Intuition:* Makes Bayes' Theorem effortless to solve mentally without formulas or decimals.
- **PR-AUC**: Area under the **Precision–Recall curve** across all classification thresholds.
  - *Intuition:* Preferred metric over ROC-AUC when the positive class is very rare (because ROC uses FPR, hiding huge FP counts!).
- **Ordered Sample Space**: Lists pairs with position preserved: `(older, younger)` treats `BG` and `GB` as **two distinct** equally likely outcomes.
  - *Intuition:* Crucial for the Boy–Girl Paradox — forgetting order wrongly treats `{BB, BG, GG}` as `1/3` each!
- **Boy–Girl Paradox**: Famous puzzle showing that **how** you learn *"a boy exists"* (`at least one` vs. `older child`) changes the posterior probability.
  - *Intuition:* Adding specific identifying info eliminates extra mixed cases, shifting `1/3 → 1/2`!

> **Why Accuracy Lies Under `0.1%` Prevalence:** A *"dumb"* model that predicts **"Healthy" for everyone** gets **`99.9%` accuracy** — beating the PhonePe test's `95.005%` accuracy! That is why **Precision**, **Recall**, and **PR-AUC** matter far more than accuracy on imbalanced problems.

---

## 2. Q1 (PhonePe): Rare Disease Test & The Base-Rate Fallacy

> **Problem (`03:19:14–03:21:15`):** A medical test has:
> - **True Positive Rate (Sensitivity / Recall):** $P(+ \mid D) = 100\% = 1.00$
> - **False Positive Rate (FPR):** $P(+ \mid \neg D) = 5\% = 0.05$
> - **Prevalence (Base Rate):** $P(D) = \dfrac{1}{1{,}000} = 0.001$ (so $P(\neg D) = 0.999$)
>
> **Question:** If a randomly chosen person tests **positive (`+`)**, what is the probability they **actually have the condition** $P(D \mid +)$?

### Exact Bayes' Theorem Solution

$$
\begin{aligned}
P(D \mid +)
  &= \frac{P(+ \mid D)\,P(D)}{P(+ \mid D)\,P(D) + P(+ \mid \neg D)\,P(\neg D)} \\
  &= \frac{1 \times 0.001}{(1 \times 0.001) + (0.05 \times 0.999)} \\
  &= \frac{0.001}{0.001 + 0.04995} = \frac{1}{50.95} \approx \mathbf{0.01963} \;\;(1.96\%)
\end{aligned}
$$

### Natural Frequencies Shortcut (Video Method, `03:21:22–03:23:32`)

Out of `1,000` people:
- **`1` sick person** $\to$ **`1` True Positive** (since sensitivity is `100%`).
- **`999` healthy people** (video approximates as `1,000`) $\to$ $999 \times 5\% = 49.95 \approx \mathbf{50}$ **False Positives**.
- Total positive tests $\approx 1 + 50 = 51$:

  $$
  P(D \mid +) \approx \frac{1}{51} \approx \mathbf{0.01961} \approx \mathbf{0.02} \;\;(2.0\%)
  $$

![PhonePe Q1 Natural Frequencies Tree for 1000 People](./assets/56_l18_2_phonepe_natural_frequencies.svg)

---

## 3. Why Precision Collapses When Prevalence Is Low (ML Connection)

In binary classification, **$P(D \mid +)$ is literally Precision** (also called **Positive Predictive Value, PPV**):

$$
\text{Precision} = \text{PPV} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{p}{p + 0.05(1 - p)}
$$

Even with **100% recall** and **95% specificity**, rare events drown real positives under false alarms (**Base-Rate Fallacy**):

| Prevalence $p = P(D)$ | Exact Precision $P(D \mid +)$ | Real-World ML Parallel |
| :---: | :---: | :--- |
| $0.1\%$ (`1 in 1,000`) | **$1.96\%$** | Credit-card fraud / rare disease screening |
| $1\%$ (`1 in 100`) | $16.81\%$ | Rare ad clicks / anomaly detection |
| $5\%$ (`1 in 20`) | **$51.28\%$** | Barely better than a coin flip! |
| $20\%$ (`1 in 5`) | $83.33\%$ | Balanced diagnostic setting |

> **Interview takeaway:** For heavily imbalanced datasets (fraud, rare diseases, churn), **never trust accuracy or FPR alone** — always inspect **Precision**, **PR-AUC**, and the **base rate**!

![Base-Rate Fallacy Precision vs Disease Prevalence Curve](./assets/57_l18_2_prevalence_vs_precision.svg)

---

## 4. Q2 (PayPal): The Boy–Girl Paradox ("At Least One Is a Boy")

> **Problem (`03:23:58–03:24:29`):** A friend has **2 children** (each equally likely Boy or Girl independently, $p = 0.5$). You are told **at least one of them is a boy**. What is the probability that **the other child is also a boy**?

### Step-by-Step Sample Space Reduction (`03:24:29–03:25:39`)

Write all **ordered** pairs `(older, younger)`:

$$
S = \{\text{BB},\; \text{BG},\; \text{GB},\; \text{GG}\} \qquad \text{(4 equally likely outcomes, } 1/4 \text{ each)}
$$

Condition on **$A =$ "at least one is a boy"** — this eliminates **`GG`**, leaving **3 equally likely outcomes**:

$$
A = \{\text{BB},\; \text{BG},\; \text{GB}\} \implies P(\text{BB} \mid A) = \frac{P(\text{BB} \cap A)}{P(A)} = \frac{1/4}{3/4} = \mathbf{\frac{1}{3} \approx 33.33\%}
$$

### Why NOT `1/4` and NOT `1/2`?

- **`1/4`** ignores the clue that at least one child is a boy (keeps `GG`).
- **`1/2`** solves a **different** question where the specific child is identified — e.g., *"the **older** child is a boy"* removes `GB` *and* `GG`, leaving `{BB, BG}` $\implies \mathbf{1/2}$!
- **Bonus interview twist (*"at least one boy born on a Tuesday"*):**

  $$
  P(\text{BB} \mid \ge 1\text{ boy born on Tue}) = \frac{\frac{1}{4}\left(1 - \left(\frac{6}{7}\right)^2\right)}{1 - \left(\frac{13}{14}\right)^2} = \frac{13}{27} \approx \mathbf{48.15\%}
  $$

  *(Adding a rare specific attribute shrinks `BG`/`GB` relative to `BB`, pushing the answer back toward `1/2`!)*

![PayPal Q2 Boy-Girl Paradox 3 Conditioning Scenarios](./assets/58_l18_2_paypal_boy_girl_paradox.svg)

---

## 5. Video Slips & ASR Clarifications

- **`03:19:34–03:19:59` (Illustrative example):** Speaker uses `"105 people, 100 COVID, 5 healthy"` to explain 5% FPR intuitively — mathematically, a 5% FPR means **5 out of every 100 _healthy_ people** (not 5 out of 5!) falsely test positive, which the speaker immediately corrects at `03:20:07` (`50 out of 1,000`).
- **`03:20:20` (ASR):** `"1ाउ"` = **`1/1,000`** (*"one in a thousand"*).
- **`03:21:58` (Rounding):** `999 × 0.05 = 49.95` healthy false positives, cleanly approximated as `50` (`1/51 ≈ 1.961%` vs. exact `1/50.95 ≈ 1.963%` — both round to `0.02` / `2%`).
- **`03:23:41` (Label slip):** Speaker briefly says *"PayPal"* right after finishing the **PhonePe** question, then introduces the **PayPal** Boy–Girl question immediately at `03:23:58`.
- **`03:24:44`:** Speaker briefly says `"बॉय बॉय ओ सॉरी गर्ल गर्ल"` (correcting the 4th pair to `GG`).

---

## 6. How to Pronounce the Math

### A. Symbol-by-Symbol Pronunciation Guide

| Symbol / Term | Name | How to Say It | Example |
| :--- | :--- | :--- | :--- |
| $P(D \mid +)$ | Posterior / Precision | *"the probability of disease, given a positive test"* | `≈ 1.96%` |
| $P(+ \mid D)$ | Sensitivity / Recall | *"the probability of a positive test, given disease"* | `100%` |
| $P(+ \mid \neg D)$ | False positive rate | *"the probability of a positive test, given no disease"* | `5%` |
| $\text{PPV}$ | Positive predictive value | *"P-P-V"* (same as Precision!) | `TP / (TP + FP)` |
| $\text{FPR}$ / $\text{TNR}$ | False pos. / True neg. rate | *"F-P-R"* / *"T-N-R"* (`TNR` = Specificity) | `5%` / `95%` |
| $P(\text{BB} \mid \ge 1\text{ B})$ | Conditional Boy–Girl | *"the probability of boy-boy, given at least one boy"* | `1/3` |
| $\text{PR-AUC}$ | Precision–Recall AUC | *"P-R A-U-C"* (*"area under the precision-recall curve"*) | Best for rare classes |

### B. Full Equations Read Aloud

| Equation | Spoken English |
| :--- | :--- |
| $P(D \mid +) = \frac{0.001}{0.001 + 0.05 \times 0.999} = \frac{1}{50.95} \approx 1.96\%$ | *"The probability of disease given a positive test equals zero point zero zero one over zero point zero zero one plus zero point zero five times zero point nine nine nine, which equals one over fifty point nine five, or about one point nine six percent."* |
| $\text{PPV} = \frac{\text{TP}}{\text{TP} + \text{FP}}$ | *"Positive predictive value equals true positives divided by true positives plus false positives."* |
| $P(\text{BB} \mid \text{at least one B}) = \frac{1/4}{3/4} = \frac{1}{3}$ | *"The probability of two boys given at least one boy equals one-fourth divided by three-fourths, which equals one-third."* |

### C. Quick Watchlist

- **Don't flip $P(D \mid +)$ and $P(+ \mid D)$:** Confusing the **sensitivity** (`100%`) with the **precision** (`1.96%`) is literally the *prosecutor's / base-rate fallacy*!
- **"At least one" vs. "Older / First":** Listen carefully to the exact wording in Boy–Girl questions — **"at least one"** gives **`1/3`**; specifying **which** child (older/younger/left) gives **`1/2`**!

---

## 7. Quick Self-Check

1. **Same PhonePe test (`100%` sensitivity, `5%` FPR), but now the disease affects `1%` of people (`1 in 100`). What is $P(D \mid +)$?**
   *Answer:* $\dfrac{0.01}{0.01 + 0.05(0.99)} = \dfrac{0.01}{0.0595} \approx \mathbf{16.81\%}$ *(still under 1 in 5!)*.
2. **A spam detector catches `99%` of spam and falsely flags `1%` of real email. Only `1%` of incoming mail is spam. If an email is flagged, what is $P(\text{Spam} \mid \text{Flagged})$?**
   *Answer:* $\dfrac{0.99 \times 0.01}{(0.99 \times 0.01) + (0.01 \times 0.99)} = \mathbf{50.0\%}$! *(Even a `99%` accurate model is just a coin flip at `1%` prevalence!)*
3. **A family has `3` children and _at least one_ is a girl. What is the probability all `3` are girls?**
   *Answer:* $2^3 - 1 = 7$ outcomes remain (removing `BBB`), only `1` is `GGG` $\implies \mathbf{1/7 \approx 14.29\%}$.
4. **A family has `2` children and the *younger* child is a girl. What is the probability both are girls?**
   *Answer:* Specific child named $\to$ remaining ordered pairs `{BG, GG}` $\implies \mathbf{1/2 = 50\%}$.
