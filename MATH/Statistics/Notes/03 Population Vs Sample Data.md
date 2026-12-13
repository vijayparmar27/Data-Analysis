# Population vs. Sample Data

## 1. Core Definitions

### Population (`N`)
A **population** is the **entire group** of individuals, objects, events, or measurements that you want to study and draw conclusions about.
- **Size symbol:** Uppercase **`N`**
- **Summary metrics:** Called **Parameters** (e.g., population mean `μ`, population standard deviation `σ`)
- **Examples:** All `100,000` residents living on an island; all registered voters in a country; all historical and future credit card transactions of a bank.

### Sample (`n`)
A **sample** is a **subset** selected from the population that is actually observed, measured, and analyzed in order to estimate or infer characteristics of the entire population.
- **Size symbol:** Lowercase **`n`** (where `n < N`)
- **Summary metrics:** Called **Statistics** (e.g., sample mean `x̄`, sample standard deviation `s`)
- **Examples:** `10,000` island residents selected for a health survey; `1,000` voters interviewed in an exit poll; a `20%` test split of a dataset.

### Related Key Terms

| Term | Definition |
| :--- | :--- |
| **Census** | Collecting data from **every single member** of the population (`n = N`). Exact, but usually slow, expensive, or impossible. |
| **Sampling** | The process of selecting a representative subset (`n`) from the population (`N`). |
| **Parameter** | A numerical value describing a **population** (e.g., `μ`, `σ`). Usually *unknown* and fixed. |
| **Statistic** | A numerical value computed from a **sample** (e.g., `x̄`, `s`). *Known*, and varies slightly from sample to sample. |
| **Sampling Error** | The natural difference between a sample statistic and the true population parameter (`x̄ - μ`) because only part of the population was measured. |
| **Sampling Bias** | A systematic error that occurs when a sample does **not** fairly represent the population (e.g., surveying only one neighborhood or age group). |

---

## 2. Visual Relationship & Comparison

```text
┌─────────────────────────────────────────────┐
│             POPULATION  (Size = N)          │
│     e.g., All 100,000 people on an island   │
│     True Mean = μ  (Parameter)              │
│                                             │
│       ┌─────────────────────────────┐       │
│       │       SAMPLE  (Size = n)    │       │
│       │  e.g., 10,000 chosen people │       │
│       │  Sample Mean = x̄ (Statistic)│       │
│       └──────────────┬──────────────┘       │
└──────────────────────┼──────────────────────┘
                       │
                       ▼
        Use x̄ to estimate / infer μ
```

| Feature | Population (`N`) | Sample (`n`) |
| :--- | :--- | :--- |
| **Scope** | Entire group of interest | Subset drawn from the population |
| **Size Notation** | `N` | `n` |
| **Summary Measures** | **Parameters** (`μ`, `σ`, `P`) | **Statistics** (`x̄`, `s`, `p̂`) |
| **Cost & Time** | Very high (often impractical) | Low to moderate (fast & feasible) |
| **Accuracy** | Exact (no sampling error) | Approximate estimate (has sampling error) |

---

## 3. Why Use a Sample Instead of the Full Population?

1. **Time & Cost:** Surveying `100,000` people takes huge budget, staff, and months; surveying `10,000` (or `1,000`) is fast and affordable.
2. **Physical Impossibility / Infinite Populations:** You cannot measure every fish in the ocean or every future user who will visit an app.
3. **Destructive Testing:** If you test how long lightbulbs or batteries last until they fail, testing 100% of them leaves nothing left to sell — you must test a sample.

---

## 4. Worked Example: Island Weight Survey

Suppose an island has a total population of **`N = 100,000` people**, and you want to find the **average weight** of everyone on the island.

### Approach 1: Survey the Entire Population (`N = 100,000`)
- You visit and weigh every single one of the `100,000` residents.
- This gives you the **exact population mean (`μ`)**, but in real life it is extremely difficult, slow, and expensive.

### Approach 2: Survey a Sample (`n = 10,000`)
- Instead of asking all `100,000` people, you select a representative sample of **`n = 10,000` people** (or even `n = 1,000` if well-sampled) across the island and record their weights.
- You compute the average weight of those `10,000` people — this is your **sample mean (`x̄`)**.

### Important Reality Check: `x̄` Is Not the Exact `μ`
- The average weight of the `10,000` sampled people (`x̄`) is **not the exact average weight of all `100,000` people (`μ`)**, because `90,000` residents were not measured.
- That difference (`x̄ - μ`) is **sampling error**.
- However, if your `10,000`-person sample is chosen fairly across the whole island (not just one town, age group, or gender), `x̄` will be a **very close and trustworthy estimate** of the true population average `μ`.

---

## 5. Sampling Bias & Real-World / AI-ML Pitfalls

A large sample (`n`) still gives the wrong answer if it is **biased** (non-representative):

- **Island Example (Biased):** If you measure `10,000` people *only* at gyms or *only* at elementary schools, your average weight will be badly wrong for the `100,000` islanders.
- **Election Exit Polls:** Polling `10,000` voters only outside an urban airport misses rural voters and skews the prediction.
- **AI / Machine Learning:** Every ML dataset is a **sample** of real-world users/events. If you train on a biased sample (or split imbalanced data like `2%` fraud without keeping class ratios), the model learns the wrong reality.

---

## 6. Common Ways to Select a Good Sample

| Sampling Method | How It Works | When to Use |
| :--- | :--- | :--- |
| **Simple Random Sampling** | Every individual in `N` has an equal chance of selection | Baseline unbiased sampling when the population is fairly uniform |
| **Stratified Sampling** | Split `N` into key subgroups (e.g., age groups, regions) and sample proportionally from each | When subgroups must be fairly represented (e.g., imbalanced ML train/test splits) |
| **Systematic Sampling** | Pick every *k*-th person from an ordered list (e.g., every 10th resident) | Quick field surveys when no hidden periodic pattern exists in the list |
| **Cluster Sampling** | Divide the island into areas (clusters), randomly select some areas, and survey everyone inside them | When the population is spread across large geographic areas |

---

## 7. Key Takeaways

- **Population (`N`)** = everyone/everything of interest (**Parameters**: `μ`, `σ`).
- **Sample (`n`)** = subset collected for analysis (**Statistics**: `x̄`, `s`).
- Measuring `N` directly (a census) is often too hard or costly, so we measure a sample `n`.
- A sample average (`x̄`) is an **estimate**, not the exact population average (`μ`) — **how** you sample matters as much as **how many** you sample.
