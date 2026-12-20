# L-4: Conditional Probability & Joint Probability — Video Notes (Data Dissection)

> **Video:** [L-4 | Conditional Probability in Hindi | Data Science, AI, Machine Learning in Hindi (`fG6MV62Oy4g`)](https://www.youtube.com/watch?v=fG6MV62Oy4g)
> **Channel:** [Data Dissection](https://www.youtube.com/@DataDissection) · **Duration:** `11:08` (`668s`)
> **Series Position:** Directly follows **L-1 to L-3** in [Probability-L1-to-L3-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/Probability-L1-to-L3-Notes.md). *(Matches chapter `00:25:39–00:36:46` in the 19-hour compilation [Complete-ML-with-Math-Course-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/Complete-ML-with-Math-Course-Notes.md), from which the clean, punctuated Hindi transcript was cross-checked.)*

---

## Contents

1. [Joint Probability & the Malaria Case Study](#1-joint-probability--the-malaria-case-study)
2. [Logic Check: `AND` ($\cap$) vs. `OR` ($\cup$) — Worked Fair-Die Exercise](#2-logic-check-and-cap-vs-or-cup--worked-fair-die-exercise)
3. [Conditional Probability: Definition, Formula & Derivation](#3-conditional-probability-definition-formula--derivation)
4. [Did the Medicine Help? Cohort Comparison & Analyst Note](#4-did-the-medicine-help-cohort-comparison--analyst-note)
5. [Real-World & AI/ML Connections](#5-real-world--aiml-connections)
6. [How to Pronounce the Math](#6-how-to-pronounce-the-math)
7. [Quick Self-Check](#7-quick-self-check)

---

## 1. Joint Probability & the Malaria Case Study

Before defining **conditional probability**, the video introduces **joint probability** — the chance that **two events occur together** (`AND`, set intersection $\cap$).

### Case Study Setup
Suppose a new medicine for malaria is being tested on a cohort of patients:

| Set / Event | Meaning | Count |
| :--- | :--- | ---: |
| $U$ | All malaria patients (universal set / sample space) | $n(U) = 500$ |
| $M$ | Patients who were **given the medicine** | $n(M) = 50$ |
| $S$ | Patients who **survived** | $n(S) = 200$ |
| $M \cap S$ | Patients who were **given the medicine AND survived** | $n(M \cap S) = 25$ |

*(Derived counts for completeness: $M$ only $= 50 - 25 = 25$; $S$ only $= 200 - 25 = 175$; neither $= 500 - 225 = 275$.)*

### Joint Probability Formula & Symmetry
In English, *"the patient is given the medicine **and** also survives"* requires **both** statements to be true at the same time. Order does not matter for `AND`:

$$
P(M \text{ and } S) = P(M \cap S) = P(S \cap M) = \frac{n(M \cap S)}{n(U)}
$$

Substituting the malaria cohort counts:

$$
P(M \cap S) = \frac{25}{500} = \frac{1}{20} = 0.05 = 5\%
$$

> **Takeaway:** Only $5\%$ of **all** $500$ malaria patients both received the medicine and survived — this number alone does **not** tell you how well the medicine worked, because only $50$ patients received it in the first place!

---

## 2. Logic Check: `AND` ($\cap$) vs. `OR` ($\cup$) — Worked Fair-Die Exercise

The lecture pauses to sharpen the exact logical distinction before introducing conditioning:

| Operator | Set Symbol | Truth Rule |
| :--- | :---: | :--- |
| **`AND`** | $\cap$ (Intersection) | **Both** conditions must be true simultaneously |
| **`OR`** | $\cup$ (Union) | Left is true, **or** right is true, **or** both are true (at least one) |

### Problem Setup (`00:29:05–00:32:41`)
Roll a fair 6-sided die: $S = \{1, 2, 3, 4, 5, 6\}$, with $n(S) = 6$. Define three events:

- **$A$ (Even number):** $A = \{2, 4, 6\}$, $\; n(A) = 3$
- **$B$ (Prime number):** $B = \{2, 3, 5\}$, $\; n(B) = 3$ *(note: **$1$ is not prime**)*
- **$C$ (Odd number):** $C = \{1, 3, 5\}$, $\; n(C) = 3$

#### Part (a): Find $P(A \cap B \cap C)$ *(Even AND Prime AND Odd)*
Check which numbers appear in **all three** sets simultaneously:

$$
A \cap B \cap C = \emptyset \quad \Longrightarrow \quad n(A \cap B \cap C) = 0
$$

$$
P(A \cap B \cap C) = \frac{0}{6} = 0 \quad (\text{impossible})
$$

#### Part (b): Find $P(A \cup B)$ *(Even OR Prime)*
Count every outcome that is even, prime, or both — without double-counting $2$:
- In **both** $A$ and $B$: $\{2\}$ ($1$ outcome)
- In **$A$ only** (even, not prime): $\{4, 6\}$ ($2$ outcomes)
- In **$B$ only** (prime, not even): $\{3, 5\}$ ($2$ outcomes)
- Excluded ($1$ is neither even nor prime): $\{1\}$

$$
A \cup B = \{2, 3, 4, 5, 6\}, \qquad n(A \cup B) = n(A) + n(B) - n(A \cap B) = 3 + 3 - 1 = 5
$$

$$
P(A \cup B) = \frac{n(A \cup B)}{n(S)} = \frac{5}{6} \approx 0.8333 = 83.33\%
$$

![Fair Die AND vs OR Venn Diagrams](./assets/12_l4_and_or_dice_venn.svg)

---

## 3. Conditional Probability: Definition, Formula & Derivation

### Meaning of $P(S \mid M)$
Read $P(S \mid M)$ as:
> *"The probability that the patient **survives**, **given that** the patient has been administered the medicine."*

A fact ($M$: *"medicine was given"*) has **already happened**. So we throw away everyone who did *not* get the medicine and compute the probability of $S$ strictly inside $M$.

### General Formula & Step-by-Step Cancellation

$$
P(S \mid M) = \frac{P(S \cap M)}{P(M)} \qquad (\text{for } P(M) > 0)
$$

Expand both numerator and denominator using $n(U)$ — notice how **$n(U)$ cancels out**:

$$
P(S \mid M) = \frac{n(S \cap M) / n(U)}{n(M) / n(U)} = \frac{n(S \cap M)}{n(M)}
$$

### Applied to the Malaria Study

$$
P(S \mid M) = \frac{25 / 500}{50 / 500} = \frac{25}{50} = \frac{1}{2} = 0.50 = 50\%
$$

![Joint vs Conditional Probability 100-Cell Waffle Chart](./assets/13_l4_joint_vs_conditional.svg)

> **Visual Intuition (Waffle Chart Above):**
> Out of all $100$ cells ($500$ patients), only $5$ purple cells ($25$ patients) are in $M \cap S$, giving **joint** probability $5\%$. When you condition on $M$, you **zoom in** to just the $10$ red-boxed medicine cells ($50$ patients), where $5$ of $10$ are purple — giving **conditional** probability $50\%$ (**$10\times$ larger**!).

> **Important Asymmetry:** In general, $P(S \mid M) \neq P(M \mid S)$!
> - $P(S \mid M) = \dfrac{25}{50} = 50\%$ *(survival rate among medicated patients)*
> - $P(M \mid S) = \dfrac{25}{200} = 12.5\%$ *(share of survivors who had received the medicine)*

---

## 4. Did the Medicine Help? Cohort Comparison & Analyst Note

*(Bonus check derived directly from the lecture's counts: $n(U)=500, n(M)=50, n(S)=200, n(M \cap S)=25$.)*

Let $M^c$ represent patients who did **not** receive the medicine:
- $n(M^c) = 500 - 50 = 450$
- Survivors without medicine: $n(S \cap M^c) = 200 - 25 = 175$

$$
P(S \mid M^c) = \frac{175}{450} = \frac{7}{18} \approx 0.3889 = 38.9\%
$$

![Malaria Survival Rate Comparison Bar Chart](./assets/14_l4_medicine_survival_rates.svg)

Comparing $P(S \mid M) = 50.0\%$ against $P(S \mid M^c) = 38.9\%$ shows an observed lift of **$+11.1$ percentage points** (vs. $40.0\%$ overall baseline).

> **Practical Data-Science Caution:** Because $n(M) = 50$ is relatively small and the cohort wasn't explicitly randomized in the problem statement, you should check **statistical significance** (e.g., two-proportion z-test / $\chi^2$ test) and **confounding variables** (e.g., age or severity) before concluding causation.

---

## 5. Real-World & AI/ML Connections

- **Vaccine / Drug Efficacy (mentioned at `00:36:34`):** Clinical efficacy reports compare conditional infection/survival rates between vaccinated and control groups ($P(\text{disease} \mid \text{vaccinated})$ vs. $P(\text{disease} \mid \text{unvaccinated})$).
- **Bridge to Bayes' Theorem (L-5 / Next Video):** Rearranging $P(S \mid M) = \frac{P(S \cap M)}{P(M)}$ yields the multiplication rule and Bayes' Theorem — see [Complete-ML-with-Math-Course-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/Complete-ML-with-Math-Course-Notes.md#13-co-joint-product-rule--bayes-theorem-004332010050) and [2. Probability-Multiplication-Rule.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/Probability/Notes/2.%20Probability-Multiplication-Rule.md).
- **Supervised ML Classifiers:** Every classifier predicts a conditional probability $P(Y = 1 \mid \mathbf{X} = \mathbf{x})$ (e.g., probability of fraud *given* transaction features).
- **SQL / Pandas Intuition:** Conditioning on $M$ is literally a **`WHERE M = TRUE`** filter in SQL (or `df[df["medicine"] == 1]["survived"].mean()` in Pandas) — it shrinks the denominator to matching rows!

---

## 6. How to Pronounce the Math

### A. Symbol-by-Symbol Pronunciation Guide

| Symbol | Name | How to Say It | Example |
| :--- | :--- | :--- | :--- |
| $P(M \cap S)$ | Joint probability | *"P of M intersect S"* / *"probability of M and S"* | $P(M \cap S) = 0.05$ |
| $P(S \mid M)$ | Conditional probability | *"P of S **given** M"* / *"probability of S given that M occurred"* | $P(S \mid M) = 0.50$ |
| $\mid$ | Vertical bar / pipe | ***"given"*** or ***"given that"*** *(called "pipe", **not** $\pi$!)* | $S \mid M$ |
| $M^c$ | Complement of $M$ | *"M complement"* or *"not M"* | $n(M^c) = 450$ |
| $A \cap B \cap C$ | Triple intersection | *"A intersect B intersect C"* / *"A and B and C"* | $A \cap B \cap C = \emptyset$ |
| $A \cup B$ | Union | *"A union B"* / *"A or B"* | $P(A \cup B) = \frac{5}{6}$ |
| $\emptyset$ | Empty / null set | *"the empty set"* or *"the null set"* | $A \cap B \cap C = \emptyset$ |
| $\neq$ | Not equal to | *"is not equal to"* | $P(S \mid M) \neq P(M \mid S)$ |
| $\approx$ | Approximately equal | *"is approximately equal to"* | $\frac{5}{6} \approx 0.8333$ |
| $\implies$ | Implies | *"implies"* / *"therefore"* | $n(A \cap B \cap C) = 0 \implies P = 0$ |
| $\text{pp}$ | Percentage points | *"percentage points"* *(absolute difference between two percentages)* | $50.0\% - 38.9\% = +11.1\text{ pp}$ |

> **Video Audio Catch (`00:33:18`):** YouTube's Hindi ASR transcribes the vertical bar symbol $\mid$ as *"पाई"* (*"pi"*), which is a mishearing of **"pipe"** (or bar). Always say ***"given"*** when reading $P(S \mid M)$ aloud — never confuse $\mid$ with Greek $\pi$ (*"pi"*, $3.14159\dots$).

### B. Full Equations Read Aloud

| Equation | Spoken English |
| :--- | :--- |
| $P(M \cap S) = \dfrac{n(M \cap S)}{n(U)} = \dfrac{25}{500} = 0.05$ | *"The probability of M and S equals n of M intersect S over n of U, which is twenty-five over five hundred, or zero point zero five."* |
| $P(A \cap B \cap C) = \dfrac{0}{6} = 0$ | *"The probability of A and B and C equals zero over six, which is zero."* |
| $P(A \cup B) = \dfrac{3 + 3 - 1}{6} = \dfrac{5}{6} \approx 0.8333$ | *"The probability of A or B equals three plus three minus one over six, which is five-sixths, approximately zero point eight three three three."* |
| $P(S \mid M) = \dfrac{P(S \cap M)}{P(M)}$ | *"The probability of S given M equals the probability of S and M divided by the probability of M."* |
| $P(S \mid M) = \dfrac{n(S \cap M) / n(U)}{n(M) / n(U)} = \dfrac{n(S \cap M)}{n(M)}$ | *"P of S given M equals n of S and M over n of U, all divided by n of M over n of U; the n of U terms cancel, leaving n of S and M over n of M."* |
| $P(S \mid M^c) = \dfrac{175}{450} \approx 38.9\%$ | *"The probability of survival given no medicine equals one hundred seventy-five over four hundred fifty, approximately thirty-eight point nine percent."* |

### C. Quick Watchlist
- **Order matters for $\mid$, NOT for $\cap$:**
  - $P(M \cap S) = P(S \cap M)$ — symmetric (*"M and S"* = *"S and M"*).
  - $P(S \mid M) \neq P(M \mid S)$ — asymmetric (denominator changes from $n(M) = 50$ to $n(S) = 200$!).
- **Condition is always on the RIGHT of $\mid$:** In $P(\text{target} \mid \text{known condition})$, the right side becomes your **new denominator**.

---

## 7. Quick Self-Check

1. **In a fair die roll, why is $1$ NOT inside event $B$ (prime numbers)?**
   *Answer:* Prime numbers have **exactly two** distinct positive divisors ($1$ and themselves); $1$ has only one divisor, so $B = \{2, 3, 5\}$.
2. **Why does $P(A \cup B) = 5/6$ instead of $3/6 + 3/6 = 1$ in the even-or-prime die problem?**
   *Answer:* The number $2$ is both even and prime, so adding $n(A) + n(B)$ counts $2$ twice. Subtracting $n(A \cap B) = 1$ gives $5/6$.
3. **Why does $n(U)$ disappear when computing $P(S \mid M)$?**
   *Answer:* Both $P(S \cap M) = \frac{n(S \cap M)}{n(U)}$ and $P(M) = \frac{n(M)}{n(U)}$ share the same denominator $n(U)$, so it cancels out cleanly: $\frac{n(S \cap M)}{n(M)}$.
4. **Using the malaria cohort numbers, compute $P(M \mid S)$ and explain what it means in plain English.**
   *Answer:* $P(M \mid S) = \frac{n(M \cap S)}{n(S)} = \frac{25}{200} = 0.125 = 12.5\%$ — meaning only $12.5\%$ of the patients who survived had actually received the medicine (very different from $P(S \mid M) = 50\%$).
