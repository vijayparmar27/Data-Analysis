# L-7 & L-8: Combinatorics — Counting, Permutations & Combinations (Data Dissection)

> **Videos Reviewed (`31:15` combined, exact match to `01:00:50–01:32:05` in the 19-hour compilation):**
>
> | Lecture | Title | Duration | Chapter in Compilation |
> | :--- | :--- | :---: | :--- |
> | **L-7** | [Combinatorics -1 in Hindi (`k4N0B9ZSKCQ`)](https://www.youtube.com/watch?v=k4N0B9ZSKCQ) | `12:01` (`721s`) | `01:00:50–01:12:51` |
> | **L-8** | [Combinatorics -2 in Hindi (`vz-9G5c44ZY`)](https://www.youtube.com/watch?v=vz-9G5c44ZY) | `19:14` (`1,154s`) | `01:12:51–01:32:05` |
>
> **Channel:** [Data Dissection](https://www.youtube.com/@DataDissection) · **Series Position:** Directly follows **L-6** in [L6-Bayes-Theorem-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/L6-Bayes-Theorem-Notes.md) and wraps up Phase 1 of Probability (before Random Variables & Distributions). Transcripts read verbatim from the punctuated compilation snapshot in [Complete-ML-with-Math-Course-Notes.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/YT/Complete-ML-with-Math-Course-Notes.md).

---

## Contents

1. [L-7: Fundamental Counting Principle (Multiplication Rule)](#1-l-7-fundamental-counting-principle-multiplication-rule)
2. [L-7: Factorials & Permutations ($^nP_r$, Order Matters)](#2-l-7-factorials--permutations-npr-order-matters)
3. [L-8: Combinations ($^nC_r$, Order Does Not Matter)](#3-l-8-combinations-ncr-order-does-not-matter)
4. [L-8: Identity 1 — Sum of All Combinations Equals $2^n$ (and $0! = 1$)](#4-l-8-identity-1--sum-of-all-combinations-equals-2n-and-0--1)
5. [L-8: Identity 2 — Symmetry Property $\binom{n}{r} = \binom{n}{n-r}$](#5-l-8-identity-2--symmetry-property-binomnr--binomnn-r)
6. [Master Comparison & AI/Data Science Connections](#6-master-comparison--aidata-science-connections)
7. [How to Pronounce the Math](#7-how-to-pronounce-the-math)
8. [Quick Self-Check](#8-quick-self-check)

---

## 1. L-7: Fundamental Counting Principle (Multiplication Rule)

**Combinatorics** answers: *"In how many ways can we count, arrange, or select objects?"*

Whenever a task consists of sequential choices connected by **`AND`** (Choice 1 has $m$ ways **AND** Choice 2 has $n$ ways), **multiply** the counts:

$$
\text{Total ways} = n_1 \times n_2 \times \dots \times n_k
$$

### Worked Examples (`01:01:06–01:06:27`)
1. **3 True / False Exam Questions:**
   - Q1 has `2` options (`T`/`F`), **AND** Q2 has `2` options, **AND** Q3 has `2` options:
     $$
     2 \times 2 \times 2 = 2^3 = 8 \text{ ways}
     $$
2. **City Routes — Chennai $\to$ Mumbai $\to$ Delhi:**
   - `3` routes from Chennai to Mumbai **AND** `4` routes from Mumbai to Delhi:
     $$
     3 \times 4 = 12 \text{ routes}
     $$

![Fundamental Counting Principle Trees: True-False and Chennai-Mumbai-Delhi](./assets/21_l7_counting_principle_trees.svg)

---

## 2. L-7: Factorials & Permutations ($^nP_r$, Order Matters)

### Permutations = **Arrangements** (Order MATTERS)
For two distinct objects $i$ and $j$, order creates **different** outcomes:

$$
(i, j) \neq (j, i)
$$

*(Student-rank analogy: $S_1$ finishing 1st and $S_2$ finishing 2nd is **not** the same as $S_2$ finishing 1st and $S_1$ finishing 2nd.)*

### Factorial Notation (`01:08:45`)

$$
n! = n \cdot (n - 1) \cdot (n - 2) \cdots 2 \cdot 1
$$

- **Example — Arrange all `3` letters $\{A, B, C\}$:**
  $3$ choices for slot 1, **AND** $2$ left for slot 2, **AND** $1$ left for slot 3:
  $$
  3 \times 2 \times 1 = 3! = 6 \text{ arrangements}
  $$

### General Formula for $r$ Positions out of $n$ Objects (`01:09:12–01:12:48`)
- **Example — Arrange $r = 2$ from $n = 5$ letters $\{A, B, C, D, E\}$:**
  $$
  5 \times 4 = 20 \text{ arrangements}
  $$
- **Why the last factor is $(n - r + 1)$:**
  With $n = 4$ and $r = 2$ slots, you multiply $4 \times 3 = 12$ — notice $n - r + 1 = 4 - 2 + 1 = 3$ (the $+1$ corrects for counting only $r$ slots instead of $r + 1$).
- **Full Derivation (multiply & divide by $(n - r)!$):**
  $$
  {^nP_r} = P(n, r) = n(n - 1)(n - 2) \cdots (n - r + 1) \cdot \frac{(n - r)(n - r - 1) \cdots 1}{(n - r)(n - r - 1) \cdots 1}
  $$
  $$
  \Longrightarrow \quad {^nP_r} = \frac{n!}{(n - r)!}
  $$

*(Quick check with $n = 5, r = 2$: $\dfrac{5!}{(5-2)!} = \dfrac{5!}{3!} = \dfrac{5 \times 4 \times 3!}{3!} = 20$. Matches!)*

---

## 3. L-8: Combinations ($^nC_r$, Order Does Not Matter)

### Combinations = **Selections** (Order does NOT matter)
For two distinct objects $S_1$ and $S_2$, picking $S_1$ then $S_2$ produces the **exact same group** as picking $S_2$ then $S_1$:

$$
\{S_1, S_2\} = \{S_2, S_1\}
$$

### Worked Example — Pick `3` Class Monitors from `{S1, S2, S3, S4}` (`01:14:21–01:19:09`)
- If order mattered, there would be ${^4P_3} = \dfrac{4!}{(4-3)!} = 24$ ordered lists.
- Yet each chosen group of $3$ monitors (e.g., $\{S_1, S_2, S_3\}$) appears in **$3! = 6$ duplicate orderings** (`1-2-3`, `1-3-2`, `2-1-3`, `2-3-1`, `3-1-2`, `3-2-1`).
- Divide out the duplicate arrangements:
  $$
  \text{Unique selections} = \frac{24}{3!} = \frac{24}{6} = 4
  $$

### General Formula (`01:19:09–01:20:38`)
Every combination of size $r$ corresponds to $r!$ permutations, so divide ${^nP_r}$ by $r!$:

$$
\binom{n}{r} = {^nC_r} = C(n, r) = \frac{{^nP_r}}{r!} = \frac{n!}{r!\,(n - r)!}
$$

- **Worked Example — Select $r = 3$ letters from $\{A, B, C, D, E\}$ ($n = 5$):**
  $$
  {^5C_3} = \frac{5!}{3!\,(5 - 3)!} = \frac{5 \times 4 \times 3!}{3! \times 2!} = \frac{20}{2} = 10 \text{ selections}
  $$

![Permutations vs Combinations: 4-Monitor Grouping and n=5 Growth Comparison](./assets/22_l7_l8_perm_vs_comb_growth.svg)

---

## 4. L-8: Identity 1 — Sum of All Combinations Equals $2^n$ (and $0! = 1$)

Find the sum:

$$
{^nC_0} + {^nC_1} + {^nC_2} + \dots + {^nC_n} = \sum_{r=0}^{n} \binom{n}{r} = \; ?
$$

### Why $0! = 1$ (`01:23:02`)
How many ways are there to arrange/select **nothing** ($0$ items)? **Exactly `1` way** — leave the set as-is (the empty set $\emptyset$)! Therefore $0! = 1$ and $\binom{n}{0} = \dfrac{n!}{0!\,n!} = 1$.

### Intuitive Proof via Subsets (No Binomial Theorem Needed!)
Consider $S = \{1, 2, 3\}$ ($n = 3$):
- ${^3C_0} = 1$ subset of size $0$: $\emptyset$
- ${^3C_1} = 3$ subsets of size $1$: $\{1\}, \{2\}, \{3\}$
- ${^3C_2} = 3$ subsets of size $2$: $\{1, 2\}, \{1, 3\}, \{2, 3\}$
- ${^3C_3} = 1$ subset of size $3$: $\{1, 2, 3\}$

Total $= 1 + 3 + 3 + 1 = 8 = 2^3$ — **all subsets of $S$** (the power set $\mathcal{P}(S)$)!

Now generalize to any $n$-element set $\{a_1, a_2, \dots, a_n\}$: each element has **2 choices** (*include* **OR** *exclude*). By the Fundamental Counting Principle:

$$
\underbrace{2 \times 2 \times \dots \times 2}_{n \text{ elements}} = 2^n \qquad \Longrightarrow \qquad \sum_{r=0}^{n} \binom{n}{r} = 2^n
$$

![Total Subsets Identity and Pascal Triangle Row Sums Equal 2 to the n](./assets/23_l8_subsets_pascal_2n.svg)

---

## 5. L-8: Identity 2 — Symmetry Property $\binom{n}{r} = \binom{n}{n-r}$

1. **Algebraic proof (`01:27:54`):** Replace $r$ with $(n - r)$ in the formula:
   $$
   \binom{n}{n - r} = \frac{n!}{(n - r)!\,\bigl(n - (n - r)\bigr)!} = \frac{n!}{(n - r)!\,r!} = \binom{n}{r}
   $$
2. **Intuitive proof (emphasized in the video as *far more important* than algebra!):**
   From `5` objects $\{P_1, P_2, P_3, P_4, P_5\}$, choosing **`2` objects to KEEP** (${^5C_2}$) is **identical** to choosing the remaining **`3` objects to REJECT** (${^5C_3}$)! Every keep-pair uniquely maps 1-to-1 to a reject-triple:
   $$
   {^5C_2} = {^5C_3} = 10 \qquad \Longrightarrow \qquad {^nC_r} = {^nC_{n-r}}
   $$

![Intuitive Symmetry Proof: Keep 2 equals Reject 3 bijection](./assets/24_l8_symmetry_choose_vs_reject.svg)

> **Course Philosophy (`01:31:29`):** Don't just memorize identities for interviews — understand the **intuition** behind them so you can apply them naturally in real-world data science problems.

---

## 6. Master Comparison & AI/Data Science Connections

| Concept | Does Order Matter? | Formula | Video Example |
| :--- | :---: | :--- | :--- |
| **Counting Principle** | Sequential `AND` | $n_1 \times n_2 \times \dots \times n_k$ | 3 T/F $= 8$; Chennai–Mumbai–Delhi $= 12$ |
| **Factorial** | All $n$ arranged | $n! = n(n-1)\cdots 1$ ($0!=1$) | $\{A, B, C\} \implies 3! = 6$ |
| **Permutation** | **Yes** ($(i,j)\neq(j,i)$) | ${^nP_r} = \dfrac{n!}{(n-r)!}$ | $2$ of $5$ letters $= 20$; $3$ of $4$ students $= 24$ |
| **Combination** | **No** ($\{i,j\}=\{j,i\}$) | $\dbinom{n}{r} = \dfrac{n!}{r!(n-r)!}$ | $3$ of $4$ monitors $= 4$; $3$ of $5$ letters $= 10$ |
| **Subset Sum** | All sizes $r = 0\dots n$ | $\sum_{r=0}^{n} \binom{n}{r} = 2^n$ | Subsets of $\{1,2,3\} \implies 8 = 2^3$ |
| **Symmetry** | Keep $r$ $\iff$ reject $n-r$ | $\binom{n}{r} = \binom{n}{n-r}$ | ${^5C_2} = {^5C_3} = 10$ |

### Data Science & ML Relevance
- **Binomial Distribution (next chapters!):** $\binom{n}{k} p^k (1-p)^{n-k}$ uses combinations $\binom{n}{k}$ to count how many ways $k$ successes can appear in $n$ trials!
- **Feature Selection Search Space:** With $d$ features, there are $\sum_{r=0}^{d}\binom{d}{r} = 2^d$ possible feature subsets — showing why exhaustive subset search explodes exponentially ($2^{20} \approx 1\text{ million}$, $2^{30} \approx 1\text{ billion}$!).
- **Hyperparameter Grid Search:** Testing $3$ learning rates **AND** $4$ tree depths **AND** $5$ regularization values runs $3 \times 4 \times 5 = 60$ models (Fundamental Counting Principle).
- **Python Mapping:** `math.factorial(n)`, `math.perm(n, r)`, `math.comb(n, r)`, `itertools.permutations`, and `itertools.combinations`.

---

## 7. How to Pronounce the Math

### A. Symbol-by-Symbol Pronunciation Guide

| Symbol / Term | Name | How to Say It | Example |
| :--- | :--- | :--- | :--- |
| **Combinatorics** | Branch of math | *"KOM-bi-nuh-TOR-iks"* (`/ˌkɒmbɪnəˈtɔːrɪks/`) | Counting & arrangements |
| **Permutation** | Ordered arrangement | *"PER-myoo-TAY-shun"* | Order matters |
| **Combination** | Unordered selection | *"KOM-bi-NAY-shun"* | Order doesn't matter |
| $n!$ | Factorial | *"n factorial"* | $5! = 120$ |
| $0! = 1$ | Zero factorial | *"zero factorial equals one"* | Base case for $\binom{n}{0}$ |
| ${^nP_r}$ or $P(n, r)$ | Permutation formula | *"n P r"* / *"P of n comma r"* / *"n permute r"* | ${^5P_2} = 20$ |
| $\binom{n}{r}$ or ${^nC_r}$ | Binomial coefficient | ***"n choose r"*** or *"n C r"* | $\binom{5}{3} = 10$ |
| $2^n$ | Power of 2 | *"two to the n"* / *"two to the power of n"* | $2^3 = 8$ |
| $\sum_{r=0}^{n}$ | Summation | *"the sum from r equals zero to n"* | $\sum_{r=0}^{n} \binom{n}{r}$ |
| $\mathcal{P}(S)$ | Power set | *"the power set of S"* (set of all subsets) | $\lvert \mathcal{P}(\{1,2,3\}) \rvert = 8$ |
| $\Longleftrightarrow$ | Bijection / equivalence | *"if and only if"* / *"corresponds one-to-one with"* | Keep 2 $\iff$ Reject 3 |
| $\neq$ | Not equal | *"is not equal to"* | $(i, j) \neq (j, i)$ |

### B. Full Equations Read Aloud

| Equation | Spoken English |
| :--- | :--- |
| $n! = n(n - 1)(n - 2)\cdots 1$ | *"n factorial equals n times n minus one times n minus two, all the way down to one."* |
| ${^nP_r} = \dfrac{n!}{(n - r)!}$ | *"n P r equals n factorial divided by the quantity n minus r, factorial."* |
| $\binom{n}{r} = \dfrac{{^nP_r}}{r!} = \dfrac{n!}{r!(n - r)!}$ | *"n choose r equals n P r over r factorial, which is n factorial divided by r factorial times n minus r factorial."* |
| $\sum_{r=0}^{n} \binom{n}{r} = 2^n$ | *"The sum from r equals zero to n of n choose r equals two to the n."* |
| $\binom{n}{r} = \binom{n}{n - r}$ | *"n choose r equals n choose n minus r."* |

### C. Quick Watchlist
- **Read $(n - r)!$ clearly:** Say *"n minus r, quantity factorial"* — **not** *"n minus r factorial"*, which sounds like $n - (r!)$!
- **$\binom{n}{r}$ has NO fraction bar!** Don't read it as *"n over r"* in probability (unless clearly naming the binomial coefficient); ***"n choose r"*** is unambiguous.
- **Note on `n` and `r`:** $0 \le r \le n$ — you cannot choose more items ($r$) than exist ($n$).

---

## 8. Quick Self-Check

1. **A lock has a 4-digit PIN (digits `0–9`, repetition allowed). How many PINs exist?**
   *Answer:* $10 \times 10 \times 10 \times 10 = 10^4 = 10{,}000$ (Counting Principle).
2. **You are assigning Gold, Silver, and Bronze medals among `5` finalists. Is this a permutation or a combination, and how many outcomes exist?**
   *Answer:* **Permutation** (rank order matters!): ${^5P_3} = \dfrac{5!}{2!} = 5 \times 4 \times 3 = 60$.
3. **You are picking a committee of `3` people from `5` candidates. How many committees exist?**
   *Answer:* **Combination** (order doesn't matter!): $\binom{5}{3} = \dfrac{60}{3!} = \dfrac{60}{6} = 10$.
4. **Without using a calculator, compute $\binom{100}{98}$.**
   *Answer:* By symmetry, $\binom{100}{98} = \binom{100}{2} = \dfrac{100 \times 99}{2} = 4{,}950$!
5. **A dataset has `10` candidate features. How many total feature subsets exist (including the empty set)?**
   *Answer:* $\sum_{r=0}^{10} \binom{10}{r} = 2^{10} = 1{,}024$ subsets.
