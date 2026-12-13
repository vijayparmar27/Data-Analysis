# Measures of Central Tendency in Statistics

## 1. What is Central Tendency?

A **measure of central tendency** is a single summary value that describes the **center** or **typical value** of a dataset. Instead of inspecting every individual data point, it answers: *"Around what value do most of the observations cluster?"*

The three primary measures of central tendency are:
1. **Mean** (Arithmetic Average)
2. **Median** (Middle Value)
3. **Mode** (Most Frequent Value)

---

## 2. Mean (Arithmetic Average)

### Definition
The **mean** is the sum of all data values divided by the total number of values.

### Formulas
- **Population Mean (`μ`):** `μ = (x₁ + x₂ + ... + xₙ) / N = (Σ xᵢ) / N`
- **Sample Mean (`x̄`):** `x̄ = (x₁ + x₂ + ... + xₙ) / n = (Σ xᵢ) / n`

Where:
- `xᵢ` = each individual observation
- `N` = population size, `n` = sample size
- `Σ` = sum of all values

### Worked Example
Dataset: `Ages = [1, 3, 4, 5]` (`n = 4`)

```text
Mean = (1 + 3 + 4 + 5) / 4 = 13 / 4 = 3.25
```

### The Outlier Trap (Crucial!)
Because the mean adds **every** value into the total, **one extreme outlier can distort it heavily**.

Add `100` to the dataset above: `Ages = [1, 3, 4, 5, 100]` (`n = 5`)

```text
Mean = (1 + 3 + 4 + 5 + 100) / 5 = 113 / 5 = 22.6
```

Even though 4 out of 5 ages are `<= 5`, the mean jumps from `3.25` to **`22.6`**!

> **Note — Weighted Mean:** When different values carry different importance or frequencies (e.g., course grades with credit weights, or average order value weighted by item count), use the weighted mean: `(Σ wᵢ · xᵢ) / (Σ wᵢ)`.

---

## 3. Median (Middle Value)

### Definition
The **median** is the exact **middle value** of a dataset **after sorting the numbers in order** (ascending or descending). Half (`50%`) of the data lies at or below the median, and half lies at or above it.

### Step-by-Step Rules (Always Sort First!)
1. **Sort** all `n` values from smallest to largest.
2. Check whether `n` is **odd** or **even**:
   - **If `n` is odd:** Median is the single middle element at position `(n + 1) / 2` (1-based index).
   - **If `n` is even:** Median is the average of the two middle elements at positions `n / 2` and `(n / 2) + 1`.

### Worked Examples

1. **Odd count (`n = 5`):** `[1, 3, 4, 5, 100]` (already sorted)
   - Middle position = `(5 + 1) / 2 = 3rd` value → **Median = `4`**

2. **Even count (`n = 4`):** `[1, 3, 4, 5]` (already sorted)
   - Middle positions = `2nd` (`3`) and `3rd` (`4`)
   - **Median = `(3 + 4) / 2 = 3.5`**

3. **Unsorted data reminder:** For `[40, 10, 50, 20, 30]`, you **must** sort first → `[10, 20, 30, 40, 50]` → **Median = `30`** (not `50`!).

### Why Median Matters
The median is **robust (resistant) to outliers**. In `[1, 3, 4, 5, 100]`, the outlier `100` pulled the Mean up to `22.6`, while the Median stayed **`4`**.

---

## 4. Mode (Most Frequent Value)

### Definition
The **mode** is the value (or category) that occurs **most frequently** in a dataset (highest count).

### Possible Outcomes
| Case | Meaning | Example | Mode |
| :--- | :--- | :--- | :--- |
| **No Mode** | All values occur with equal frequency | `[1, 3, 4, 5]` | None |
| **Unimodal** | One value appears most frequently | `[12, 15, 15, 18, 20]` | `15` |
| **Bimodal** | Two values tie for highest frequency | `[10, 10, 20, 30, 30]` | `10` and `30` |
| **Multimodal** | Three or more values tie for highest frequency | `[1, 1, 2, 2, 3, 3, 4]` | `1`, `2`, and `3` |

### Categorical Data Superpower
Mean and Median **only work on numbers**, whereas **Mode works on both categorical and numerical data**:
- Departments: `["Eng", "Eng", "QA", "Data", "Eng"]` → **Mode = `"Eng"`**
- Payment methods: `["UPI", "Card", "UPI", "Cash", "UPI"]` → **Mode = `"UPI"`**

---

## 5. Mean vs. Median vs. Mode Comparison

| Feature | Mean | Median | Mode |
| :--- | :--- | :--- | :--- |
| **Core Idea** | Arithmetic average | Middle position (after sorting) | Most common value |
| **Works on Categorical Data?** | No | No | **Yes** |
| **Uses Every Value?** | Yes | No (only middle rank(s)) | No (only frequency counts) |
| **Affected by Outliers?** | **Yes (very sensitive)** | **No (robust)** | **No (robust)** |
| **Always Exists / Unique?** | Yes (unique for numeric data) | Yes (unique for numeric data) | Not always (can be none or multiple) |

### Real-Life Outlier Example: Startup Salaries
Suppose 9 employees earn `12L–24L` and 1 founder earns `450L` (in Lakhs):

```text
Salaries (L): [12, 14, 15, 15, 16, 18, 20, 22, 24, 450]
```

- **Mean:** `606 / 10 = 60.6L` (misleading — 9 out of 10 people earn `<= 24L`!)
- **Median:** `(16 + 18) / 2 = 17.0L` (accurately reflects the typical employee!)
- **Mode:** `15L` (appears twice — the most common salary)

---

## 6. Relationship with Distribution Shape (Skewness)

How Mean, Median, and Mode line up tells you whether a distribution is symmetric or skewed:

```text
1. Symmetric (Bell / Normal)       2. Right-Skewed (Positive)          3. Left-Skewed (Negative)
       Mode = Median = Mean            Mode < Median < Mean               Mean < Median < Mode
              ▲                              ▲  ▲    ▲                       ▲    ▲  ▲
             / \                            /│  │     \                     /     │  │\
            /   \                          / │  │      \                   /      │  │ \
           /     \                        /  │  │       \___              /___    │  │  \
```

- **Symmetric:** `Mean ≈ Median ≈ Mode` (no directional pull).
- **Right-Skewed (tail on the right, e.g., income, house prices):** High outliers pull the **Mean > Median**.
- **Left-Skewed (tail on the left, e.g., easy exam scores where few students score very low):** Low outliers pull the **Mean < Median**.

---

## 7. Practical Guide: When to Use Which (Data Analysis & AI/ML)

| Scenario | Best Measure | Why |
| :--- | :--- | :--- |
| **Clean, symmetric numerical data** (e.g., student heights, sensor readings) | **Mean** | Uses all information and has the lowest sampling variability |
| **Skewed data or extreme outliers** (e.g., salaries, home prices, API latency `P50`) | **Median** | Not distorted by a handful of extreme values |
| **Categorical / discrete dominant peak** (e.g., city, browser, T-shirt size) | **Mode** | Only measure valid for non-numeric labels |
| **Missing-value imputation in ML** | **Mean** (normal) / **Median** (skewed) / **Mode** (categorical) | Matches the column type without distorting the distribution *(fit on training set only!)* |

---

## 8. Key Takeaways

- **Mean** = sum divided by count; accurate for balanced numeric data, **easily distorted by outliers**.
- **Median** = middle value after sorting; **best choice for skewed data and outliers** (remember odd vs. even rules).
- **Mode** = most frequent value; **only measure usable for categorical data** and can have zero, one, or multiple values.
- Always compare **Mean vs. Median** first during EDA — a big gap immediately alerts you to **skewness or outliers**.
