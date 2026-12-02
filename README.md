# apachejit-defect-prediction

Just-in-time (JIT) defect prediction on the ApacheJIT dataset: predicting whether a commit will introduce a bug, using CatBoost, with SHAP explanations.

---

## 1. Goal

This project predicts which code changes (commits) are likely to introduce bugs, using the public ApacheJIT dataset, CatBoost and SHAP. A risky commit gets flagged right when it's made, making it cheaper to fix the bug than after release. SHAP shows why a commit was flagged, for example "many lines added" or "inexperienced author", which makes a prediction more trustworthy for a developer.

---

## 2. Dataset

- **Name:** ApacheJIT
- **Source:** https://github.com/hosseinkshvrz/apachejit (`dataset/apachejit_total.csv`)
- **Paper:** H. Keshavarz and M. Nagappan, "ApacheJIT: A Large Dataset for Just-In-Time Defect Prediction," *MSR 2022*.

### 2.1 Quick facts

| Fact | Value |
|---|---|
| Number of commits (rows) | 106,674 |
| Number of columns | 18 |
| Number of project values | 15 |
| Date range | 2003-09-11 to 2019-12-26 |
| Buggy commits | 26.47 % |
| Clean commits | 73.53 % |
| Missing values | 0 |
| Duplicate `commit_id`s | 0 |
| Sorted by date? | No |

**Notes:**
- Hadoop is split into 3 values: `hadoop` (11,964), `hadoop-hdfs` (2,907) and `hadoop-mapreduce` (1,321), total: 16,192 commits, making it the second-largest project after Camel (22,700). 
- Only about 26% of commits are buggy, so accuracy is misleading: predicting 'clean' for everything already gives about 74%. Therefore, I'll use precision, recall, F1 and PR-AUC instead, which measure how well the model finds buggy commits.

### 2.2 Column Details

Role: **Label** = what we predict · **Feature** = model input · **Not used** = ID, grouping or time info only

| Column | Meaning (in my own words) | Type | Role |
|---|---|---|---|
| `commit_id` | Unique ID (hash) of the commit | text | Not used (ID) |
| `project` | Apache project the commit belongs to | text | Not used (grouping) |
| `buggy` | Whether this commit introduced a bug | bool | **Label** |
| `fix` | Whether this commit fixes a bug | bool | Feature |
| `year` | Year the commit was made | int | Not used (time) |
| `author_date` | Date and time the author made the commit (stored as a Unix timestamp; the notebook converts it to a date) | datetime | Not used (used for split) |
| `la` | Lines of code added | int | Feature |
| `ld` | Lines of code deleted | int | Feature |
| `nf` | Number of modified files | int | Feature |
| `nd` | Number of modified directories | int | Feature |
| `ns` | Number of modified subsystems | int | Feature |
| `ent` | Distribution of modified code across each file | float | Feature |
| `ndev` | Average of number of people worked in each of modified files | float | Feature |
| `age` | Average time interval between the last and the current change | float | Feature |
| `nuc` | Number of unique changes to the modified files | float | Feature |
| `aexp` | Author experience - Number of changes author made before this one | int | Feature |
| `arexp` | Author recent experience - author's experience weighted by recency | float | Feature |
| `asexp` | Author experience with a subsystem - Author's earlier changes to the same subsystems | float | Feature |

---

## 3. Exploratory Data Analysis

### 3.1 Buggy vs clean: medians

| Feature | Median (buggy) | Median (clean) | Buggy higher? |
|---|---|---|---|
| `la` | 138.0 | 22.0 | Yes |
| `ld` | 27.0 | 6.0 | Yes |
| `nf` | 6.0 | 2.0 | Yes |
| `nd` | 3.0 | 2.0 | Yes |
| `ns` | 1.0 | 1.0 | Same |
| `ent` | 1.8 | 0.9 | Yes |
| `ndev` | 2.0 | 2.5 | No |
| `age` | 19.5 | 11.2 | Yes |
| `nuc` | 22.6 | 13.0 | Yes |
| `aexp` | 180.0 | 241.0 | No |
| `arexp` | 150.0 | 191.0 | No |
| `asexp` | 5.0 | 52.0 | No |

**Notes:**
- Author-experience features (aexp, arexp, asexp) are lower for buggy commits, showing that buggy commits tend to come more from less experienced authors.

### 3.2 Plots

**Lines added (`la`), log scale**

![Lines added histogram](figures/la_histogram.png)

- Buggy commits are shifted right, which means commits that add more lines are often more buggy.

**Buggy rate per project**

![Buggy rate per project](figures/buggy_rate_per_project.png)

- `apache/hadoop` has a buggy rate of exactly 0. Not one of its 11,964 commits is labelled buggy, while its sibling values `hadoop-hdfs` (76 %) and `hadoop-mapreduce` (63 %) are among the highest, so this is almost certainly a labelling gap in the dataset, not a sign of perfect code.

**Buggy rate per year**

![Buggy rate per year](figures/buggy_rate_per_year.png)

- The buggy rate rises until about 2010–2013 and then drops sharply in 2018–2019 to about 10 %, which may mean that the bugs in recent commits hadn't been found yet when the dataset was made.


---

## 4. Method

### 4.1 Train / validation / test split

- **Type:** time-based (sorted by `author_date`, no shuffling)
- **Ratio:** 70 / 15 / 15

| Set | Rows | Date range | Buggy % |
|---|---|---|---|
| Train | 66,297 | 2003-09-11 to 2016-07-26 | 32.04 |
| Validation | 14,206 | 2016-07-26 to 2018-03-05 | 31.51 |
| Test | 14,207 | 2018-03-05 to 2019-12-26 | 17.75 |

- **Why time-based and not random:** A random split would let the model train on future commits and be tested on past ones. That leaks information and makes the scores look better than they would be in real use.

- The test buggy rate is 17.75 %, against about 32 % for train and validation. Bugs in the newest commits likely hadn't been found yet, so some test commits marked "clean" are really buggy.

- `apache/hadoop` excluded (0 buggy labels) → total 94,710 commits considered.


### 4.2 Preprocessing

- **Log transform:** log1p on the 11 count-like features (la, ld, nf, nd, ns, ndev, age, nuc, aexp, arexp, asexp). They were heavily right-skewed (e.g. ld 13.7, la 8.5); after the transform all are between −0.7 and 2.1.
- **Scaling:** StandardScaler, fit on the training set only, then applied to validation and test with the training mean and std. All 13 features are scaled, including fix.
- **`fix` column:** converted from bool to 0/1. Not log-transformed, since it is already binary.
- **Class imbalance handling:** class_weight="balanced" (training set is 32 % buggy), so buggy commits get more weight in training. The same approach is used for CatBoost.

### 4.3 Models

| Model | Key settings |
|---|---|
| Baseline: Logistic regression | class_weight="balanced", max_iter=1000, random_state=42, on log1p + StandardScaler features |
| CatBoost | auto_class_weights="Balanced", iterations=1000 (stopped at 318 via early_stopping_rounds=50 on val AUC), learning_rate=0.05, depth=6, random_seed=42, on raw features |

### 4.4 Evaluation metrics

- Precision, Recall, F1, ROC-AUC, PR-AUC
- **PR-AUC of a random model** (= test-set buggy share): 0.178

---

## 5. Results

### 5.1 Test set

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Random (reference) | — | — | — | 0.50 | 0.178 |
| Baseline: Logistic regression | 0.361 | 0.852 | 0.507 | 0.859 | 0.635 |
| CatBoost | 0.406 | 0.843 | 0.548 | 0.880 | 0.698 |

---

## 6. Explainability (SHAP)

### 6.1 Global importance

![SHAP summary plot](figures/shap_summary.png)

_Top features and what they mean:_
1. **la (lines added, 1.024):** The strongest signal overall. Commits adding many lines (red) push predictions strongly toward buggy, while tiny additions (blue) push far toward clean.
2. **fix (bug-fix commit, 0.760):** A sharp split — commits marked as fixing an existing bug (fix = 1, red) push heavily toward buggy (+1.5 to +4.0 log-odds), reflecting that bug fixes often touch complex code and introduce new regressions.
3. **ld (lines deleted, 0.284):** Very small deletions (blue) push toward clean, while larger deletions tend to push toward buggy.

### 6.2 One example commit

![SHAP waterfall plot](figures/shap_waterfall_fp.png)

False Positive (`apache/cassandra`, commit ff73c33, 2019-01-22)
*Actual: clean · Predicted probability: 0.998*

_Why the model flagged this commit:_ CatBoost flagged it because of several high-risk signals (fix = 1 +3.53, ld = 95 +0.71, nf = 48 files +0.52, la = 117 +0.43, nuc = 50.33 +0.35), pushing the log-odds to 6.231. Only a long time since the files were last changed (age = 265.96, -0.20) nudged it slightly toward clean. Either this large fix was genuinely clean, or — because it was made in 2019 near the end of the dataset — a bug introduced by it had not been discovered yet.

---

## 7. Limitations

- **Label latency:** The test set covers 2018–2019, where the buggy rate drops to 17.75% (versus ~32% in train and validation). Recent commits had less time for bugs to be reported and linked, so some commits labelled "clean" may actually contain undiscovered bugs — lowering measured precision and inflating false positives.
- **Dataset labelling gap (apache/hadoop):** None of the 11,964 apache/hadoop commits were labelled buggy, while hadoop-hdfs (76%) and hadoop-mapreduce (63%) had the highest buggy rates. Excluding apache/hadoop removed 11% of the dataset (106,674 → 94,710 commits).

---

## 8. How to run

1. Open the notebook in Google Colab: [apachejit_defect_prediction.ipynb](apachejit_defect_prediction.ipynb)
2. Run all cells (Runtime → Run all). The dataset is downloaded automatically from GitHub.

**Main libraries:** pandas, scikit-learn, catboost, shap, matplotlib

---

## 9. References

1. H. Keshavarz and M. Nagappan, "ApacheJIT: A Large Dataset for Just-In-Time Defect Prediction," *Proc. MSR*, 2022.
2. Y. Kamei et al., "A Large-Scale Empirical Study of Just-in-Time Quality Assurance," *IEEE TSE*, 2013.
3. S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," *Proc. NeurIPS*, 2017.
