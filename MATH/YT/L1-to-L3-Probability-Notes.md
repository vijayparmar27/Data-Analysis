# Probability Fundamentals — Video Notes (Data Dissection, L-1 to L-3)

> **Source Channel:** [Data Dissection](https://www.youtube.com/@DataDissection) · Playlist: *Full ML and AI Course in Hindi*
> **Note:** The 4th submitted link (`ObLsC8qf_14?si=755Y1E4U2M-6NToB`) is a duplicate of L-3 (`ObLsC8qf_14?si=R4Po9Hc7FLp8dd5w`) with a different share tracking parameter.
> **Transcript Basis:** Notes combine YouTube's Hindi auto-generated transcripts and on-screen Microsoft Whiteboard text/formulas. Natural gaps appear in the ASR tracks during silent whiteboard writing periods.

## Videos Reviewed

| Lecture | Title | Duration | Published | Link |
| :--- | :--- | :--- | :--- | :--- |
| **L-1** | Math for Machine Learning (Probability intro) in Hindi | `11:06` | 31 May 2023 | [Watch L-1 (`RlJnLwMY8v0`)](https://www.youtube.com/watch?v=RlJnLwMY8v0) |
| **L-2** | Probability (Sets for probability) in Hindi | `08:01` | 31 May 2023 | [Watch L-2 (`yvDIVIpVMns`)](https://www.youtube.com/watch?v=yvDIVIpVMns) |
| **L-3** | Probability (What are fair events) in Hindi | `03:18` | 1 Jun 2023 | [Watch L-3 (`ObLsC8qf_14`)](https://www.youtube.com/watch?v=ObLsC8qf_14) |

---

## Contents

1. [Key Definitions & Core Explanations](#key-definitions--core-explanations)
2. [L-1: Introduction to Probability](#l-1-introduction-to-probability)
3. [L-2: Sets for Probability](#l-2-sets-for-probability)
4. [L-3: Fair vs. Unfair Events](#l-3-fair-vs-unfair-events)
5. [Quick Master Reference & ML Connections](#quick-master-reference--ml-connections)
6. [How to Pronounce the Math](#how-to-pronounce-the-math)
7. [Quick Self-Check](#quick-self-check)

---

## Key Definitions & Core Explanations

- **Random Experiment (Trial)**: A repeatable procedure with a well-defined set of outcomes whose specific result cannot be predicted in advance.
  - *Intuition:* An action with uncertain outcome — e.g., flipping a coin, rolling a die, or showing an ad to a user.
- **Outcome ($\omega$)**: A single indivisible result of one execution of an experiment.
  - *Intuition:* One specific result, like rolling a `4` or getting `Heads`.
- **Sample Space ($S$)**: The set of *all* possible outcomes of an experiment; every run produces exactly one element of $S$.
  - *Intuition:* The complete menu of possibilities — nothing missing, nothing extra.
- **Event ($E \subseteq S$)**: Any subset of the sample space $S$ (including $\emptyset$ and $S$ itself).
  - *Intuition:* A question you care about — e.g., *"rolled an odd number"* $= \{1, 3, 5\}$.
- **Cardinality ($n(E)$ / $\lvert E \rvert$)**: The number of distinct elements contained in a finite set $E$.
  - *Intuition:* Simply counting how many items sit inside the curly braces.
- **Equally Likely Outcomes**: Outcomes that share the exact same chance of occurring (symmetry / no bias).
  - *Intuition:* Required for the ratio $\frac{n(E)}{n(S)}$ — do *not* use it on a weighted die!
- **Classical Probability**: $P(E) = \frac{n(E)}{n(S)}$, derived logically from symmetry before running trials.
  - *Intuition:* Counting favorable outcomes over total equally likely outcomes.
- **Empirical (Experimental) Probability**: $\hat{P}_n(E) = \frac{\text{occurrences of } E}{n}$, measured by actually repeating an experiment $n$ times.
  - *Intuition:* Observed frequency in real data — gets closer to the truth as $n$ grows.
- **Set**: An organized, unordered collection of distinct objects (elements); duplicates are not counted twice.
  - *Intuition:* A labeled bucket of items, like *"students in Class 9."*
- **Universal Set ($U$)**: The overarching set containing every element relevant to the current problem.
  - *Intuition:* The outer rectangle of a Venn diagram — defines the whole world under discussion.
- **Subset ($\subseteq$) vs. Proper Subset ($\subset$)**: $A \subseteq B$ means every element of $A$ is in $B$; $A \subset B$ additionally requires $A \neq B$.
  - *Intuition:* In probability, $E = S$ (certain event) is allowed, so $E \subseteq S$ is the exact rule.
- **Complement ($S \setminus E$ or $E^c$)**: Every outcome in $S$ that is **not** in $E$; $P(E^c) = 1 - P(E)$.
  - *Intuition:* The *"opposite"* event — e.g., complement of odd is even.
- **Intersection ($A \cap B$)**: Elements belonging to **both** $A$ **and** $B$ simultaneously.
  - *Intuition:* The overlapping lens of two Venn circles (`AND`).
- **Union ($A \cup B$)**: Elements belonging to $A$, **or** $B$, **or both** (unique elements only).
  - *Intuition:* Merging two lists while deleting duplicates (`OR`).
- **Inclusion–Exclusion**: $n(A \cup B) = n(A) + n(B) - n(A \cap B)$.
  - *Intuition:* Prevents counting overlapping items twice when merging two groups.
- **Disjoint / Mutually Exclusive**: Two sets with zero overlap: $A \cap B = \emptyset$ and $n(A \cap B) = 0$.
  - *Intuition:* Impossible for both to happen at the same time.
- **Empty (Null) Set ($\emptyset$)**: The unique set containing zero elements; its count is $0$, not $\emptyset$.
  - *Intuition:* An empty folder — the *folder* is $\emptyset$, the *item count* is `0`.
- **Venn Diagram**: Visual diagram using closed curves (circles) inside a rectangle ($U$) to depict set relationships.
  - *Intuition:* A quick picture that immediately reveals overlaps and gaps.
- **Fair vs. Biased (Unfair) Event**: Fair if long-run empirical frequency converges to theoretical probability; biased if it persistently diverges.
  - *Intuition:* A fair coin settles near `50%` Heads; a weighted coin settles elsewhere (say `70%`).
- **Law of Large Numbers (LLN)**: As independent trial count $n \to \infty$, $\hat{P}_n(E)$ converges to the true probability $P(E)$.
  - *Intuition:* Small samples fluctuate wildly; huge samples stabilize on the truth.

> **Three Ways People Think About Probability:**
> 1. **Classical (counting):** Used in L-1 (`3/6 = 0.5` for odd on a fair die).
> 2. **Frequentist (long-run trials):** Used in L-3 (`500,010 / 1,000,000 ≈ 0.5` for a fair coin).
> 3. **Subjective / Bayesian (degree of belief updated by evidence):** Previewed in L-1's *"chances"* intuition and developed formally in L-6 (**Bayes' Theorem**).
>
> **Why Subtract $n(A \cap B)$ Only _Once_ (Not Twice)?** Students in the overlap are counted **twice** in $n(A) + n(B)$ (once in $A$, once in $B$). Subtracting $n(A \cap B)$ **once** leaves them counted **exactly once** ($2 - 1 = 1$). Subtracting it twice would erase them completely!

---

## L-1: Introduction to Probability

### 1. Definition & Intuition

**Whiteboard definition:**

> *"Probability is the measure of the likelihood or chances that an event will occur."*

#### Why Measure Likelihood as a Number? (Income Analogy)
Saying *"something is likely"* is vague — just like saying *"someone is rich"* does not tell you **how rich** they are until you quantify it numerically (e.g., earning more than ₹1 lakh).

Probability maps likelihood onto the closed interval $[0, 1]$, equivalently $0\%$ to $100\%$:

$$
0 \le P(E) \le 1 \qquad \Longleftrightarrow \qquad 0\% \le P(E) \le 100\%
$$

![Probability Scale from 0 to 1](./assets/01_probability_scale.svg)

#### Whiteboard Boundary Examples

$$
P(\text{sun will rise from west}) = 0 \quad (\text{impossible})
$$

$$
P(\text{sun will rise from east}) = 1 \quad (\text{certain})
$$

Every value strictly inside $(0, 1)$ represents a concrete degree of likelihood.

---

### 2. Sample Space ($S$) and Event ($E$)

| Term | Whiteboard Definition | Notation | Die Roll Example |
| :--- | :--- | :--- | :--- |
| **Sample Space** | *"The set of all possible outcomes"* (no more, no less) | $S$, size $n(S)$ | $S = \{1, 2, 3, 4, 5, 6\},\; n(S) = 6$ |
| **Event** | *"Something that happens; always a subset of sample space"* | $E \subseteq S$, size $n(E)$ | $E = \{1, 3, 5\},\; n(E) = 3$ |

> **Notation Note:** The whiteboard writes $E \subset S$ (proper subset). In general probability theory, an event can also equal the full sample space ($E = S$, with $P(S) = 1$) or be empty ($E = \emptyset$, with $P(\emptyset) = 0$), so $E \subseteq S$ is the general form.

---

### 3. Mathematical Formula & Worked Example

When all outcomes in $S$ are **equally likely** (such as a fair 6-sided die):

$$
P(E) = \frac{n(E)}{n(S)}
$$

where $n(E) = \lvert E \rvert$ is the cardinality (element count) of event $E$, and $n(S) = \lvert S \rvert$ is the cardinality of sample space $S$.

#### Example: Rolling an Odd Number on a Fair Die

1. **Sample space and uniform distribution (PMF):**

   $$
   S = \{1, 2, 3, 4, 5, 6\}, \qquad P(X = k) = \frac{1}{6} \approx 0.1667 \quad \forall k \in S
   $$

2. **Event (odd number) and complement:**

   $$
   E = \{1, 3, 5\}, \qquad S \setminus E = \{2, 4, 6\}, \qquad n(E) = 3,\; n(S) = 6
   $$

3. **Probability calculation:**

   $$
   P(E) = \frac{n(E)}{n(S)} = \frac{3}{6} = \frac{1}{2} = 0.5 = 50\% \quad \left(\frac{50}{100}\right)
   $$

   Equivalently, summing the individual probabilities of the odd faces:

   $$
   P(E) = \sum_{k \in \{1, 3, 5\}} P(X = k) = \frac{1}{6} + \frac{1}{6} + \frac{1}{6} = \frac{3}{6} = 0.5
   $$

![Fair Die Sample Space and PMF](./assets/02_die_sample_space.svg)

---

### 4. Interpreting the Number (Frequency Intuition)

For $n$ repeated **fair** trials, the expected number of occurrences is:

$$
\text{Expected count} = n \cdot P(E)
$$

- If $P(E) = 0.5$ ($50\%$) and $n = 100$ fair rolls $\implies$ an odd number occurs **nearly** $100 \times 0.5 = 50$ times (not necessarily *exactly* $50$).
- If $P(E) = 0.6$ ($60\%$) and $n = 100$ fair rolls $\implies$ the event occurs **nearly** $100 \times 0.6 = 60$ times.
- This motivates **L-3**: *how do we define and test whether a coin, die, or process is "fair"?*

### L-1 Key Takeaways

- Probability quantifies uncertainty on $[0, 1]$, with $0$ = impossible and $1$ = certain.
- Always specify $S$ first; every event satisfies $E \subseteq S$.
- For equally likely outcomes, $P(E) = \dfrac{n(E)}{n(S)}$.

---

## L-2: Sets for Probability

### 1. What is a Set?

**Whiteboard definition:**

> *"Sets: An organized collection of objects."*

The video covers only the set-theory primitives required for probability — **universal set** ($U$), **intersection** ($\cap$), **union** ($\cup$), **inclusion–exclusion**, and **disjoint / empty sets** ($\emptyset$) — visualized with **Venn diagrams**.

---

### 2. Universal Set ($U$), Intersection ($A \cap B$), and Union ($A \cup B$)

In a Venn diagram, the outer rectangle is the **universal set** $U$:
- **School analogy:** $U$ = all students present in a school across classes ($\text{IX}, \text{X}, \text{XI}, \text{XII}$).
- Let $A$ = Class 9 ($\text{IX}$) students and $B$ = Computer Science ($\text{CS}$) students.

![Venn Diagrams for Intersection and Union](./assets/03_venn_intersection_union.svg)

#### Intersection ($\cap$) — Common Elements (**AND**)

$$
A \cap B = \{ x \in U : x \in A \text{ and } x \in B \}
$$

- Count notation: $n(A \cap B)$ = number of students who are **in Class 9 AND opted for CS**.

#### Union ($\cup$) — Combined Unique Elements (**OR**) & Inclusion–Exclusion

**Principal's question:** *"Combine the list of all Class 9 students ($A$) and all CS students ($B$). How many unique students are there in total?"*

$$
A \cup B = \{ x \in U : x \in A \text{ or } x \in B \}
$$

If you naively compute $n(A) + n(B)$, every student in the overlap $A \cap B$ is counted **twice** (once inside $A$, once inside $B$). Subtracting $n(A \cap B)$ once corrects the double-count (**Principle of Inclusion–Exclusion**):

$$
n(A \cup B) = n(A) + n(B) - n(A \cap B)
$$

*(The lecture presents this formula symbolically without concrete student counts.)*

#### Direct Bridge to the Probability Addition Rule
For events $A, B \subseteq S$ in a finite equally-likely sample space $S$ (with $n(S) > 0$), dividing both sides by $n(S)$ gives:

$$
\frac{n(A \cup B)}{n(S)} = \frac{n(A)}{n(S)} + \frac{n(B)}{n(S)} - \frac{n(A \cap B)}{n(S)}
$$

$$
\Longrightarrow \quad P(A \cup B) = P(A) + P(B) - P(A \cap B)
$$

---

### 3. Disjoint Sets & the Empty / Null Set ($\emptyset$)

**Whiteboard example:** Let $A$ = Class 11 (Science) and $B$ = Economics, drawn with no overlap.

![Disjoint Sets and Empty Set](./assets/04_venn_disjoint_sets.svg)

When $A$ and $B$ share no elements (**disjoint** / **mutually exclusive**):

$$
A \cap B = \emptyset \qquad \Longrightarrow \qquad n(A \cap B) = 0
$$

Substituting $n(A \cap B) = 0$ simplifies both the counting formula and the probability rule:

$$
n(A \cup B) = n(A) + n(B) \qquad \Longrightarrow \qquad P(A \cup B) = P(A) + P(B)
$$

> **Formal Math Note (`7:47` on whiteboard):** The board writes $n(A \cap B) = \varphi$ (labeled *"null set"*). Strictly speaking, set equality and cardinality are distinct types: the **set** is empty ($A \cap B = \emptyset$), and its **count** is zero ($n(A \cap B) = 0$).

### L-2 Key Takeaways

- $U$ is the universal set containing all elements under consideration.
- **Intersection ($A \cap B$)** = common elements (**AND**); **Union ($A \cup B$)** = combined unique elements (**OR**).
- **Inclusion–Exclusion:** $n(A \cup B) = n(A) + n(B) - n(A \cap B)$ prevents double-counting.
- **Disjoint sets:** $A \cap B = \emptyset$ and $n(A \cap B) = 0$ — directly matching mutually exclusive events in [1. Probability-Addition-Rule.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/Probability/Notes/1.%20Probability-Addition-Rule.md).

---

## L-3: Fair vs. Unfair Events

### 1. Definition & Coin-Toss Experiment

For a **fair coin**, Heads ($H$) and Tails ($T$) have equal theoretical probability:

$$
P_{\text{theory}}(H) = P_{\text{theory}}(T) = \frac{1}{2} = 0.5
$$

To verify fairness empirically over $n$ repeated trials, compute the **experimental (empirical) probability** and its **absolute deviation** from theory:

$$
\hat{P}_n(H) = \frac{\text{Number of } H \text{ in } n \text{ tosses}}{n}, \qquad \varepsilon_n = \lvert \hat{P}_n(H) - 0.5 \rvert
$$

---

### 2. Whiteboard Data Table & Convergence Graph

*(Column header spelled `occerance of H` on the board.)*

| Tosses ($n$) | Occurrences of $H$ | Experimental $\hat{P}_n(H)$ | Error $\lvert \hat{P}_n(H) - 0.5 \rvert$ |
| ---: | ---: | ---: | ---: |
| $10$ | $6$ | $0.60000$ | $0.10000$ |
| $100$ | $52$ | $0.52000$ | $0.02000$ |
| $1{,}000$ | $512$ | $0.51200$ | $0.01200$ |
| $\vdots$ | $\vdots$ | $\vdots$ | $\vdots$ |
| $1{,}000{,}000$ ($10^6$) | $500{,}010$ *(nearly 5 lakh)* | $0.50001$ | $0.00001$ |

![Fair Coin Convergence Plot](./assets/05_fair_coin_convergence.svg)

---

### 3. Limit Relation & General Fairness Criterion

**Boxed relation on the whiteboard (`3:13`, arrow labeled `Theory`):**

$$
n \to \infty \quad \Longrightarrow \quad \hat{P}_n(H) \to 0.5 \qquad \left(\lim_{n \to \infty} \hat{P}_n(H) = P_{\text{theory}}(H)\right)
$$

This captures the intuition behind the **Law of Large Numbers (LLN)**:
- **Small $n$ is noisy:** Observing $6$ Heads in $10$ tosses ($\hat{P}_{10}(H) = 0.60$) does **not** imply the coin is biased.
- **Large $n$ stabilizes:** By $n = 10^6$, the error drops from $0.10000$ to $0.00001$ — a **$10{,}000\times$ reduction**.

#### General Fairness Test (Any Event $E$)

$$
\text{Event } E \text{ is fair} \quad \Longleftrightarrow \quad \lim_{n \to \infty} \hat{P}_n(E) = P_{\text{theory}}(E)
$$

If the observed rate persistently diverges from $P_{\text{theory}}(E)$ even for very large $n$, the process is **unfair / biased**.

### L-3 Key Takeaways

- Never judge fairness from a tiny sample ($n = 10$ produces normal random variation).
- A fair event's empirical frequency $\hat{P}_n(E)$ converges to its theoretical probability $P_{\text{theory}}(E)$ as $n \to \infty$.

---

## Quick Master Reference & ML Connections

### Summary Cheat Sheet (L-1 to L-3)

| Concept | Mathematical Expression | Meaning |
| :--- | :--- | :--- |
| **Probability Range** | $0 \le P(E) \le 1$ | $0$ = impossible, $1$ = certain |
| **Sample Space & Event** | $E \subseteq S$, $n(S) = \lvert S \rvert$ | Event is a subset of all outcomes |
| **Classical Probability** | $P(E) = \frac{n(E)}{n(S)}$ | Ratio for equally likely outcomes |
| **Intersection (`AND`)** | $A \cap B = \{x \in U : x \in A \text{ and } x \in B\}$ | Common elements in both sets |
| **Union (`OR`)** | $n(A \cup B) = n(A) + n(B) - n(A \cap B)$ | Unique elements without double-counting |
| **Disjoint / Empty Set** | $A \cap B = \emptyset \implies n(A \cap B) = 0$ | No overlap (mutually exclusive) |
| **Empirical Convergence** | $\lim_{n \to \infty} \hat{P}_n(E) = P_{\text{theory}}(E)$ | Fairness criterion (LLN intuition) |

### Connection to Existing Repo Notes

- **L-1 + L-2 $\to$ [1. Probability-Addition-Rule.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/Probability/Notes/1.%20Probability-Addition-Rule.md):**
  Dividing $n(A \cup B)$ by $n(S)$ yields $P(A \cup B) = P(A) + P(B) - P(A \cap B)$; disjoint sets ($n(A \cap B) = 0$) reduce to mutually exclusive events.
- **L-2 ($\cap$) $\to$ [2. Probability-Multiplication-Rule.md](file:///Users/svaggy/vijay/code/LEARN/Data-Analysis/MATH/Probability/Notes/2.%20Probability-Multiplication-Rule.md):**
  The intersection $A \cap B$ represents the joint event $P(A \text{ and } B)$, computed via $P(A)P(B)$ (independent) or $P(A)P(B \mid A)$ (dependent).

### Data Analysis & AI/ML Relevance

- **Calibrated model outputs:** Classification models output probabilities constrained to $[0, 1]$ (e.g., sigmoid/softmax), matching L-1's scale.
- **Distinct user / cohort counts:** Computing users in segment $A$ OR segment $B$ requires subtracting the overlap $n(A \cap B)$ (`COUNT(DISTINCT id)` / SQL `UNION`), never blindly summing counts.
- **A/B testing & sample size:** Just as $\hat{P}_{10}(H) = 0.60$ is noisy, small sample sizes in A/B experiments produce high variance — larger $n$ shrinks $\lvert \hat{P}_n - P \rvert$ around the true conversion rate.

---

## How to Pronounce the Math

### A. Symbol-by-Symbol Pronunciation Guide

| Symbol | Name | How to Say It | Example Context |
| :--- | :--- | :--- | :--- |
| $P(E)$ | Probability of event | *"P of E"* or *"the probability of E"* | $P(E) = 0.5$ |
| $\le$ | Less than or equal to | *"is less than or equal to"* | $0 \le P(E) \le 1$ |
| $\Longleftrightarrow$ | Biconditional / Equivalence | *"if and only if"* (or *"is equivalent to"*) | $0 \le P(E) \le 1 \iff 0\% \le P(E) \le 100\%$ |
| $\implies$ | Implication | *"implies"* / *"therefore"* / *"leads to"* | $A \cap B = \emptyset \implies n(A \cap B) = 0$ |
| $\approx$ | Approximate equality | *"is approximately equal to"* | $\frac{1}{6} \approx 0.1667$ |
| $\in$ | Set membership | *"is in"* / *"belongs to"* / *"is an element of"* | $x \in U$ |
| $\forall$ | Universal quantifier | *"for all"* / *"for every"* | $\forall k \in S$ |
| $:$ (in braces) | Set-builder separator | *"such that"* | $\{x \in U : x \in A\}$ |
| $\{1, 3, 5\}$ | Set braces | *"the set containing one, three, and five"* | $E = \{1, 3, 5\}$ |
| $\subset$ | Proper subset | *"is a proper subset of"* | $E \subset S$ |
| $\subseteq$ | Subset | *"is a subset of"* (or *"subset of or equal to"*) | $E \subseteq S$ |
| $\setminus$ | Set difference | *"minus"* / *"without"* / *"excluding"* | $S \setminus E$ (*"S minus E"*) |
| $n(S)$ | Count of set $S$ | *"n of S"* / *"the number of elements in S"* | $n(S) = 6$ |
| $\lvert S \rvert$ | Cardinality | *"the cardinality of S"* / *"the size of S"* | $\lvert S \rvert = 6$ |
| $\cap$ | Intersection | *"intersect"* / *"cap"* (in events: *"and"*) | $A \cap B$ (*"A intersect B"* / *"A and B"*) |
| $\cup$ | Union | *"union"* / *"cup"* (in events: *"or"*) | $A \cup B$ (*"A union B"* / *"A or B"*) |
| $\emptyset$ | Empty / null set | *"the empty set"* or *"the null set"* | $A \cap B = \emptyset$ |
| $\varphi$ | Greek letter phi | *"phi"* (pronounced **"fie"** `/faɪ/`, or **"fee"** `/fiː/`) | Whiteboard writes $n(A \cap B) = \varphi$ |
| $\sum$ | Summation (Sigma) | *"the sum of"* / *"the sum over..."* | $\sum_{k \in \{1,3,5\}} P(X = k)$ |
| $\hat{P}_n(H)$ | P-hat with subscript | *"P-hat sub n of H"* *(hat = estimated/empirical)* | $\hat{P}_{10}(H) = 0.60$ |
| $P_{\text{theory}}(H)$ | Subscripted probability | *"P sub theory of H"* / *"theoretical probability of H"* | $P_{\text{theory}}(H) = 0.5$ |
| $\varepsilon_n$ | Greek letter epsilon | *"epsilon sub n"* (`/ˈɛpsɪlɒn/`, denotes error) | $\varepsilon_n = \lvert \hat{P}_n(H) - 0.5 \rvert$ |
| $\lvert x \rvert$ | Absolute value | *"the absolute value of x"* | $\lvert \hat{P}_n(H) - 0.5 \rvert$ |
| $\to$ | Arrow / convergence | *"goes to"* / *"approaches"* / *"tends to"* | $n \to \infty$ |
| $\infty$ | Infinity | *"infinity"* | $n \to \infty$ |
| $\lim_{n \to \infty}$ | Limit | *"the limit as n approaches infinity"* | $\lim_{n \to \infty} \hat{P}_n(H) = 0.5$ |
| $10^6$ | Exponent | *"ten to the sixth"* / *"ten to the power of six"* | $10^6 = 1{,}000{,}000$ |
| $\mid$ (conditional) | Conditional bar | *"given"* | $P(B \mid A)$ (*"P of B given A"*) |

### B. Full Equations Read Aloud

| Expression | Spoken English |
| :--- | :--- |
| $0 \le P(E) \le 1$ | *"Zero is less than or equal to P of E, which is less than or equal to one."* |
| $P(X = k) = \frac{1}{6} \approx 0.1667,\; \forall k \in S$ | *"The probability that X equals k is one-sixth, approximately zero point one six six seven, for all k in S."* |
| $P(E) = \frac{n(E)}{n(S)} = \frac{3}{6} = \frac{1}{2}$ | *"P of E equals n of E over n of S, which equals three-sixths, or one-half."* |
| $P(E) = \sum_{k \in \{1, 3, 5\}} P(X = k)$ | *"P of E equals the sum over k in the set one, three, five, of the probability that X equals k."* |
| $A \cap B = \{x \in U : x \in A \text{ and } x \in B\}$ | *"A intersect B is the set of all x in U such that x is in A and x is in B."* |
| $n(A \cup B) = n(A) + n(B) - n(A \cap B)$ | *"n of A union B equals n of A plus n of B minus n of A intersect B."* |
| $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ | *"The probability of A or B equals the probability of A plus the probability of B minus the probability of A and B."* |
| $A \cap B = \emptyset \implies n(A \cap B) = 0$ | *"A intersect B equals the empty set, which implies n of A intersect B equals zero."* |
| $\varepsilon_n = \lvert \hat{P}_n(H) - 0.5 \rvert$ | *"Epsilon sub n equals the absolute value of P-hat sub n of H minus zero point five."* |
| $\lim_{n \to \infty} \hat{P}_n(H) = P_{\text{theory}}(H)$ | *"The limit as n approaches infinity of P-hat sub n of H equals the theoretical probability of H."* |

### C. Same-Symbol / Easy-to-Confuse Watchlist

- **Vertical bars:**
  - Around a **set** ($\lvert S \rvert$) $\to$ *"cardinality / size of S"*.
  - Around a **number** ($\lvert -0.1 \rvert$) $\to$ *"absolute value of negative zero point one"*.
  - Between **two events** ($P(B \mid A)$) $\to$ *"given"* (*"probability of B given A"*).
- **Hat vs. no hat:** $P(H)$ is the true/theoretical probability; $\hat{P}_n(H)$ (*"P-hat"*) is the estimate measured from $n$ trials.
- **Empty set vs. zero:** Say *"empty set"* for $\emptyset$ (a set with nothing inside) and *"zero"* for $0$ (the number counting how many elements are inside).
- **Decimals:** Say *"zero point five zero"* (`0.50`), *"zero point zero zero zero zero one"* (`0.00001`), and *"fifty percent"* (`50%`).

---

## Quick Self-Check

1. **For a fair die, compute $P(E)$ where $E = \{1, 3, 5\}$.**
   *Answer:* $E \subseteq S = \{1, 2, 3, 4, 5, 6\}$, so $P(E) = \frac{n(E)}{n(S)} = \frac{3}{6} = 0.5$ ($50\%$).

2. **A school has $n(A) = 40$ students in Class 9, $n(B) = 30$ in CS, and $n(A \cap B) = 10$ in both. Find $n(A \cup B)$.**
   *Answer:* $n(A \cup B) = 40 + 30 - 10 = 60$.

3. **Why is writing $n(A \cap B) = 0$ more precise than $n(A \cap B) = \emptyset$?**
   *Answer:* $A \cap B$ is a *set* ($A \cap B = \emptyset$), whereas $n(A \cap B)$ is a *non-negative integer count* ($n(A \cap B) = 0$).

4. **A coin gives $7$ Heads in $10$ tosses ($\hat{P}_{10}(H) = 0.70$). Does that prove it is unfair?**
   *Answer:* No — $n = 10$ is too small to separate bias from random chance. You need large $n$ to test whether $\lim_{n \to \infty} \hat{P}_n(H) = 0.5$.
