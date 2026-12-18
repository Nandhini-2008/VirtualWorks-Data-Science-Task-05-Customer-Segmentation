# Customer Segmentation and Data Story — VirtualWorks Data Science Internship (Task 5)

## 1. Project Overview

This repository presents an end-to-end **Customer Segmentation and Data Story** project built on one full year (2025) of synthetic online retail transactions and customer demographic profiles. Combining **RFM (Recency, Frequency, Monetary) Analysis**, **K-Means Clustering**, **PCA 2D visualization**, and **demographic profile integration**, the analysis groups all **2,400 customers** into **four distinct behavioral segments** and translates the findings into a concise one-page data story and three targeted business recommendations.

---

## 2. Business Problem

An online store that treats every shopper identically wastes marketing budget—over-discounting loyal VIP buyers, failing to convert first-time buyers into repeat customers, and missing early warning signs when multi-order customers go silent. Segmenting the customer base by recency, purchase frequency, and monetary spend enables targeted retention, onboarding, and reactivation campaigns grounded in actual purchasing behavior.

---

## 3. Objectives

1. Inspect and clean `online_store_transactions.csv` and `customers_profile.csv`, transparently isolating return invoices.
2. Engineer and validate customer-level **Recency**, **Frequency**, and **Monetary** features using snapshot date `2026-01-01`.
3. Explore RFM distributions, skewness, outliers, and correlations.
4. Transform and scale RFM features appropriately for Euclidean clustering while excluding `customer_id`.
5. Determine the optimal number of clusters (`K`) empirically using both the **Elbow Method** and **Silhouette Score**.
6. Train a reproducible K-Means model, profile every segment using original RFM values, and join demographic attributes (`city`, `age_group`, `channel`, `first_order_date`).
7. Deliver a high-resolution visualization gallery, a one-page data story, and **three** data-backed business recommendations.

---

## 4. Dataset Description

Two supplied CSV files are analyzed (both preserved unmodified):

| File | Dimensions | Description | Key Fields |
| --- | --- | --- | --- |
| `online_store_transactions.csv` | 29,045 rows × 6 columns | Fictional 2025 online-store invoice lines (`2025-01-01` to `2025-12-31`), covering 14,554 unique invoices across 2,400 customers and 7 product categories (`Groceries`, `Home`, `Fashion`, `Beauty`, `Electronics`, `Books`, `Toys`). | `invoice_no`, `invoice_date`, `customer_id`, `category`, `quantity`, `unit_price_inr` |
| `customers_profile.csv` | 2,400 rows × 5 columns | One profile record per customer across 12 Indian cities, 5 age groups (`18-24` to `55+`), and 2 purchase channels (`App`: 1,449; `Website`: 951). | `customer_id`, `first_order_date`, `city`, `age_group`, `channel` |

---

## 5. Tools and Technologies

- **Language:** Python 3.11.9
- **Data Manipulation:** `pandas` (3.1.2), `numpy` (2.4.6)
- **Statistical Testing & Math:** `scipy` (1.17.1)
- **Machine Learning & Clustering:** `scikit-learn` (1.9.1) — `StandardScaler`, `RobustScaler`, `KMeans`, `PCA`, `silhouette_score`, `silhouette_samples`
- **Visualization:** `matplotlib` (3.11.2), `seaborn` (0.13.2)
- **Notebook & Reproducibility:** Jupyter (`notebook` 7.6.6, `nbconvert` 7.17.2, `ipykernel` 7.4.0)

---

## 6. Data Cleaning

Systematic quality checks confirmed high structural integrity across both datasets:

- **Missing Values:** `0` missing values across all columns in both `online_store_transactions.csv` and `customers_profile.csv`.
- **Duplicate Rows:** `0` exact duplicate rows in either file.
- **Date & Price Validity:** `0` invalid dates (`2025-01-01` to `2025-12-31`), `0` zero-quantity lines, and `0` lines with `unit_price_inr <= 0` (range: `₹18.44` to `₹7,707.25`).
- **Invoice Consistency:** Every valid `invoice_no` maps to exactly `1` `customer_id` and `1` `invoice_date`.
- **Profile Alignment:** 100% overlap between transaction customers and profile customers (`2,400` matched, `0` unmatched).

| Subset | Lines | Share of Raw Lines | Unique Invoices | Unique Customers | Total Value (INR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw Transaction Lines | 29,045 | 100.00% | 14,554 | 2,400 | ₹37,822,522.69 |
| Valid Purchase Lines (Retained for RFM) | 28,985 | 99.79% | 14,494 | 2,400 | ₹37,922,630.47 |
| Return Lines (Separated) | 60 | 0.21% | 60 | 60 | -₹100,107.78 |

---

## 7. Return Handling

Per the task specification, return invoices begin with `R` (e.g., `RINV510941`) and carry negative quantities (`-1` to `-3`). Cross-tabulation confirmed an exact 1-to-1 match: all **60** lines starting with `R` are the exact **60** lines with `quantity < 0`, and all 60 correspond to valid original `INV...` invoices.

**Chosen Policy:**
- Returns are **separated from normal purchases** rather than silently dropped or treated as purchases.
- **Recency** and **Frequency** use only the `28,985` valid purchase lines (`14,494` unique valid invoices) so returns never inflate order counts or reset recency.
- **Monetary** in the primary RFM model reflects valid purchase spend (`quantity * unit_price_inr`), keeping all RFM inputs strictly positive and consistent.
- **Eligibility & Impact:** All `60` customers who made returns also placed valid purchases (`0` customers had returns only), so all `2,400` customers remain eligible. Total return value (`₹100,107.78`) represents **`0.264%`** of gross valid revenue (`₹37,922,630.47`). `return_invoices` and `return_amount_inr` are retained in `rfm_customer_segments.csv` for auditability.
- **Policy Limitation:** Excluding returns from primary Monetary slightly overstates retained net spend for the 60 returning customers (by `₹100,107.78` in aggregate).

---

## 8. RFM Methodology

Using the starter notebook's snapshot date **`2026-01-01`** (the day after `2025-12-31`), customer-level metrics are computed from valid purchases:

- **Recency (days):** `(2026-01-01 - max(invoice_date)).days` — Mean `128.66`, Median `101.0`, Range `1–355`.
- **Frequency (orders):** `nunique(invoice_no)` (unique valid invoices, not line items) — Mean `6.04`, Median `5.0`, Range `1–25`.
- **Monetary (INR):** `sum(quantity * unit_price_inr)` — Mean `₹15,801.10`, Median `₹7,560.04`, Range `₹183.94–₹146,532.08`.

Validation confirmed unique `customer_id`s (`2,400`), zero missing/infinite values, exact revenue and invoice totals, and exclusion of `customer_id` from model features.

---

## 9. Scaling and Transformation

- **Skewness & Outliers:** Raw `Monetary` is strongly right-skewed (`skew = 2.67`, `12.38%` IQR outliers) and `Frequency` is moderately right-skewed (`skew = 1.06`, `2.12%` IQR outliers), whereas `Recency` has mild skewness (`0.65`) and `0` IQR outliers.
- **Transformation:** Applying `np.log1p()` to `Frequency` and `Monetary` reduces skewness to **`-0.09`** and **`+0.11`**, respectively, while keeping `Recency` in natural days (log-transforming Recency introduces `-0.45` negative skew and lowers cluster separation). All values are strictly positive, ensuring finite `log1p` outputs.
- **Scaling:** `StandardScaler` standardizes `[Recency, log1p(Frequency), log1p(Monetary)]` to zero mean and unit variance. Compared against `RobustScaler` at `K = 4`, `StandardScaler` achieved slightly higher Silhouette separation (`0.4514` vs `0.4463`).

---

## 10. Elbow Method Results

Running K-Means (`random_state=42`, `n_init=20`) across `K = 2..9`:

| K | Inertia (WCSS) | Marginal Inertia Reduction | Silhouette Score |
| :---: | ---: | ---: | ---: |
| 2 | 4,065.23 | — | 0.3840 |
| 3 | 2,489.76 | -38.75% | **0.4596** |
| **4** | **1,676.71** | **-32.66%** | **0.4514** |
| 5 | 1,362.92 | -18.71% | 0.4193 |
| 6 | 1,171.94 | -14.01% | 0.3614 |
| 7 | 1,042.68 | -11.03% | 0.3551 |
| 8 | 930.92 | -10.72% | 0.3591 |
| 9 | 842.72 | -9.47% | 0.3501 |

Inertia drops sharply through `K = 3` (`-38.75%`) and `K = 4` (`-32.66%`), then slows substantially at `K = 5` (`-18.71%`) and beyond—indicating a clear geometric elbow at **`K = 4`**.

---

## 11. Silhouette Score Results

- `K = 1` is invalid for Silhouette (requires `2 <= K <= N - 1`).
- Across `K = 2..9`, Silhouette peaks at `K = 3` (`0.4596`) and **`K = 4` (`0.4514`)**, before dropping at `K = 5` (`0.4193`) and `K = 6` (`0.3614`).
- At `K = 4`, every individual cluster shows positive mean cohesion: Cluster 0 (`0.5785`), Cluster 3 (`0.5199`), Cluster 2 (`0.4396`), and Cluster 1 (`0.3935`).

---

## 12. Final K Selection and Justification

**Selected `K = 4`.** Although `K = 3` has a negligibly higher Silhouette Score (`0.4596` vs `0.4514`, a `0.0082` difference), `K = 3` merges the store's **314 VIP Loyal High Spenders** (mean spend `₹69,388`) with everyday repeat shoppers into a heterogeneous `1,175`-customer cluster (mean `₹27,029` vs median `₹13,267`). Selecting **`K = 4`** aligns directly with the Elbow bend (`-32.66%` drop to `K=4` vs `-18.71%` after), preserves strong cluster separation (`0.4514`), and isolates the distinct high-value VIP tier essential for business action.

---

## 13. Segment Profile Table

Clusters are numbered deterministically (`0–3`) in descending order of average original `Monetary` spend:

| Cluster | Segment Name | Customers | Share (%) | Avg Recency (d) | Median Recency (d) | Avg Frequency | Median Frequency | Avg Monetary (₹) | Median Monetary (₹) | Revenue Share (%) | Avg Order Value (₹) |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** | **Loyal High Spenders** | 314 | 13.08% | 50.28 | 42.5 | 13.87 | 14.0 | ₹69,387.58 | ₹70,273.11 | 57.45% | ₹5,001.77 |
| **1** | **Frequent Low-Value Customers** | 1,019 | 42.46% | 96.96 | 94.0 | 7.32 | 7.0 | ₹10,995.88 | ₹9,628.80 | 29.55% | ₹1,502.79 |
| **2** | **Hibernating Customers** | 673 | 28.04% | 262.78 | 265.0 | 3.16 | 3.0 | ₹5,965.08 | ₹5,379.19 | 10.59% | ₹1,884.74 |
| **3** | **New or Promising Customers** | 394 | 16.42% | 44.00 | 26.0 | 1.40 | 1.0 | ₹2,323.93 | ₹2,061.67 | 2.41% | ₹1,658.74 |

**Demographic & Profile Integration (`customers_profile.csv`):**
- **Channel:** App accounts for `60.38%` (`1,449`) vs Website `39.62%` (`951`) overall; `Cluster 0 (Loyal High Spenders)` shows the highest App share at `62.74%` (`197` App vs `117` Website), though channel differences across segments are modest ($\chi^2 = 1.19, p = 0.756$).
- **Age Group:** `25-34` is the largest cohort across all segments (`36.41%–40.61%`). `Cluster 3 (New or Promising Customers)` skews younger (`58.63%` aged `18–34` vs `52.55%` in Cluster 0; $\chi^2 = 19.31, p = 0.081$).
- **City:** All 12 cities appear in every segment without strong geographic skew ($\chi^2 = 35.98, p = 0.331$). `Cluster 0` has highest representation in Ahmedabad (`37`, `11.78%`) and Jaipur (`32`, `10.19%`), while `Cluster 2` has highest customer counts in Chennai (`65`), Jaipur (`65`), and Ahmedabad (`64`).
- **Tenure (`first_order_date`):** `Cluster 3` has a median tenure of **`47.0` days** (mean `97.5`), confirming recent late-2025 acquisition, whereas Clusters 0–2 have median tenures of **`334–337` days**.

---

## 14. Visualization Gallery

| # | Visualization | Chart |
| :-: | --- | --- |
| 1 | Customer & Transaction Overview | ![Customer and Transaction Overview](charts/01_customer_transaction_overview.png) |
| 2 | Recency Distribution | ![Recency Distribution](charts/02_recency_distribution.png) |
| 3 | Frequency Distribution (Raw vs `log1p`) | ![Frequency Distribution](charts/03_frequency_distribution.png) |
| 4 | Monetary Distribution (Raw vs `log1p`) | ![Monetary Distribution](charts/04_monetary_distribution.png) |
| 5 | RFM Correlation Heatmap | ![RFM Correlation Heatmap](charts/05_rfm_correlation_heatmap.png) |
| 6 | Elbow Method Curve | ![Elbow Method Curve](charts/06_elbow_method_curve.png) |
| 7 | Silhouette Score Comparison | ![Silhouette Score Comparison](charts/07_silhouette_score_comparison.png) |
| 8 | Customer Count by Segment | ![Customer Count by Segment](charts/08_customer_count_by_segment.png) |
| 9 | Segment-Wise RFM Comparison | ![Segment RFM Comparison](charts/09_segment_rfm_comparison.png) |
| 10 | Customer Segmentation Scatter Plots | ![Customer Segmentation Scatter](charts/10_customer_segmentation_scatter.png) |
| 11 | PCA 2D Cluster Visualization *(Visualization Only)* | ![PCA 2D Clusters](charts/11_pca_2d_clusters.png) |
| 12 | City-Wise Segment Distribution | ![City Segment Distribution](charts/12_city_segment_distribution.png) |
| 13 | Age-Group Segment Distribution | ![Age Group Segment Distribution](charts/13_age_group_segment_distribution.png) |
| 14 | Channel-Wise Segment Distribution | ![Channel Segment Distribution](charts/14_channel_segment_distribution.png) |
| 15 | Revenue Share vs Customer Share & AOV Drivers | ![Revenue Share vs Customer Share](charts/15_revenue_vs_customer_share.png) |

---

## 15. One-Page Data Story

> Structured per `data_story_template.docx`.

### A. Headline
**Just 13.1% of customers (314 Loyal High Spenders) generate 57.5% of total store revenue by ordering twice as often and choosing 3.3x higher-priced items across the same product categories—while 28.0% of customers have gone dormant for over eight months.**

### B. Business Context
Understanding which customers drive revenue, which buy frequently at low basket sizes, which have recently joined, and which are slipping away allows an online retailer to move away from blanket promotions and allocate retention, upsell, and reactivation budgets where they matter most.

### C. Main Findings
1. **Extreme Revenue Concentration:** Across `2,400` customers and `14,494` valid orders (`₹37.92M` gross revenue in 2025), **Cluster 0 (`Loyal High Spenders`, `13.08%`)** generates **`57.45%` (`₹21.79M`)** of revenue, averaging `13.87` orders and `₹69,388` annual spend.
2. **Unit-Price Tier, Not Category, Separates VIPs:** All segments buy ~`2.0` lines (~`4.0` units) per order with similar category mixes (Groceries ~29%, Home ~17%, Fashion ~17%). VIPs reach a `₹5,002` average order value (vs `₹1,503` for **Cluster 1: `Frequent Low-Value Customers`**) by purchasing higher-priced SKUs (`₹1,245` vs `₹376` average unit price).
3. **Large Dormant Cohort:** **Cluster 2 (`Hibernating Customers`, `28.04%`, `673` customers)** joined early in 2025 (median tenure `337` days), averaged `3.16` orders (`₹1,885` AOV), and have not purchased in **`262.8` days** on average (`265.0` median).
4. **Fresh Onboarding Window:** **Cluster 3 (`New or Promising Customers`, `16.42%`, `394` customers)** joined recently (median tenure `47` days, median recency `26` days) with a median of **`1.0` order** (`1.40` mean).

### D. Segment Summary Table

| Cluster | Segment Name | Customers | Share (%) | Avg Recency (days) | Avg Frequency (orders) | Avg Monetary (₹) | One-Line Summary |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **0** | **Loyal High Spenders** | 314 | 13.08% | 50.28 | 13.87 | ₹69,387.58 | Core VIP tier buying high-ticket SKUs every ~26 days (`57.45%` of revenue). |
| **1** | **Frequent Low-Value Customers** | 1,019 | 42.46% | 96.96 | 7.32 | ₹10,995.88 | Largest segment; steady repeat shoppers with low average order value (`₹1,503`). |
| **2** | **Hibernating Customers** | 673 | 28.04% | 262.78 | 3.16 | ₹5,965.08 | Early-2025 multi-order buyers now inactive for ~8.5+ months. |
| **3** | **New or Promising Customers** | 394 | 16.42% | 44.00 | 1.40 | ₹2,323.93 | Newly acquired late-2025 shoppers (median `1` order) ready for 2nd-order conversion. |

---

## 16. Three Business Recommendations

| # | Target Cluster & Segment | Identified Opportunity / Problem | Specific Action | Expected Benefit & How to Measure |
| :-: | --- | --- | --- | --- |
| **1** | **Cluster 0 — Loyal High Spenders** | `314` customers (`13.08%`) drive **`57.45%` (`₹21.79M`)** of revenue (`13.87` orders, `₹5,002` AOV, `62.74%` App); losing even a small share causes outsized revenue loss. | Launch an **App-first VIP Loyalty Tier** with free express delivery, early access to premium Groceries/Home/Fashion arrivals, and 12-order milestone perks. | Protects high-value retention and reinforces App habit; measure via 90-day repeat rate, annual retention rate, and App reorder frequency vs. a holdout control group. |
| **2** | **Cluster 2 — Hibernating Customers** | `673` early-2025 buyers (`28.04%`) previously placed `3.16` orders at `₹1,885` AOV (`₹5,965` spend) before going silent for **`262.8` days** on average (top counts: Chennai `65`, Jaipur `65`, Ahmedabad `64`). | Run a **2-step Win-Back Campaign**: personalized replenishment reminders across top categories plus a time-limited INR voucher on baskets `>= ₹1,500`. | Re-engages proven multi-order buyers at lower cost than new acquisition; measure via 30-day reactivation rate, post-campaign orders, and net voucher ROI. |
| **3** | **Cluster 3 — New or Promising Customers** | `394` new shoppers (`16.42%`, median tenure `47` days, median recency `26` days, `58.63%` aged `18–34`) sit at a median of **`1.0` order** (`1.40` mean) and risk drifting into dormancy. | Trigger an **automated 14–45 day post-first-order onboarding journey** (App push + Email/Web) pairing cross-category recommendations with a 2nd-order incentive. | Converts one-time buyers into multi-order customers before Recency exceeds 60–90 days; measure via 60-day second-order conversion rate and 90-day retention vs. control. |

*(None of the three recommendations have been tested in live campaigns yet; all require controlled A/B testing before store-wide rollout.)*

---

## 17. Limitations

1. **Synthetic Practice Dataset:** Both CSVs are synthetic VirtualWorks training data and do not describe real individuals or commercial operations.
2. **Single-Year Window (`2025-01-01` to `2025-12-31`):** Multi-year seasonality, holiday persistence, and long-term lifetime value cannot be observed.
3. **No Margin or Cost Data:** Analysis uses gross purchase revenue (`quantity * unit_price_inr`) without product margins, shipping costs, or promotional costs.
4. **Return Exclusion Trade-off:** Separating the `60` return invoices (`₹100,107.78`, `0.264%` of gross revenue) keeps primary RFM metrics strictly positive, but slightly overstates retained net spend for those `60` returning customers.
5. **K-Means & Scaling Assumptions:** Results depend on `log1p` transformation of Frequency and Monetary, `StandardScaler`, Euclidean distance geometry, and selecting `K = 4`.
6. **Behavioral Snapshot Only:** RFM explains *what* customers bought, not *why* they purchased or churned, and customer behavior shifts over time. Recommendations remain untested hypotheses until A/B tested.

---

## 18. Conclusion

Applying RFM feature engineering (`snapshot = 2026-01-01`), `log1p` skewness correction, `StandardScaler`, and K-Means clustering (`K = 4`, Silhouette = `0.4514`) cleanly segmented all `2,400` online store customers into four actionable groups—**Loyal High Spenders (`C0`)**, **Frequent Low-Value Customers (`C1`)**, **Hibernating Customers (`C2`)**, and **New or Promising Customers (`C3`)**. Combining behavioral RFM metrics with basket unit-price analysis and demographic profiles uncovered both the store's core revenue engine (`57.45%` from `13.08%` of customers) and its primary retention and onboarding levers.

---

## 19. Installation Instructions

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt
```

---

## 20. Notebook Execution Instructions

Execute the completed notebook from a clean kernel to reproduce all statistics, `rfm_customer_segments.csv`, and all 15 PNG charts inside `charts/`:

```bash
jupyter nbconvert --to notebook --execute --inplace customer_segmentation.ipynb
```

Or launch Jupyter interactively:

```bash
jupyter notebook customer_segmentation.ipynb
```

---

## 21. Dataset Attribution

VirtualWorks practice dataset (synthetic), online_store_transactions.csv and customers_profile.csv. Licence: free to use for this internship. The data describes no real person or listing.
