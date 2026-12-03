# apachejit-defect-prediction

Just-in-time (JIT) defect prediction on the ApacheJIT dataset: predicting whether a commit will introduce a bug, using CatBoost, with SHAP explanations.

---

## 1. Goal

This project predicts which code changes (commits) are likely to introduce bugs, using the public ApacheJIT dataset, CatBoost and SHAP. A risky commit gets flagged right when it's made, making it cheaper to fix the bug than after release. SHAP shows why a commit was flagged, for example "many lines added" or "inexperienced author", which makes a prediction more trustworthy for a developer.

---

## 2. Dataset

- **Name:** ApacheJIT
- **Source:** https://github.com/hosseinkshvrz/apachejit (`dataset/apachejit_total.csv`, pinned to commit `ddfd547`)
- **Paper:** H. Keshavarz and M. Nagappan, "ApacheJIT: A Large Dataset for Just-In-Time Defect Prediction," *MSR 2022*.

### 2.1 Quick facts

| Fact | Value |
|---|---|
| Number of commits (rows) | 106,674 |
| Number of columns | 18 |
| Number of project values | 15 in the file, 13 after merging the three Hadoop names (see 4) |
| Date range | 2003-09-11 to 2019-12-26 |
| Buggy commits | 26.47 % |
| Clean commits | 73.53 % |
| Missing values | 0 |
| Duplicate `commit_id`s | 0 |
| Sorted by date? | No |

**Notes:**
- Hadoop appears under 3 names: `apache/hadoop` (11,964), `apache/hadoop-hdfs` (2,907) and `apache/hadoop-mapreduce` (1,321). They are one project (see 4), with 16,192 commits in total, the second largest after Camel (22,700). The ApacheJIT paper counts 14 projects because it lists HDFS and MapReduce separately.
- Only about 26% of commits are buggy, so accuracy is misleading: predicting 'clean' for everything already gives about 74%. Therefore, I'll use precision, recall, F1 and PR-AUC instead, which measure how well the model finds buggy commits.

### 2.2 Column Details

Role: **Label** = what we predict · **Feature** = model input · **Not used** = ID, grouping or time info only

| Column | Meaning (in my own words) | Type | Role |
|---|---|---|---|
| `commit_id` | Unique ID (hash) of the commit | text | Not used (ID) |
| `project` | Apache project the commit belongs to | text | Not used (grouping) |
| `buggy` | Whether this commit introduced a bug | bool | **Label** |
| `fix` | Whether this commit fixes a bug | bool | Not used (dataset shortcut, see 4.1) |
| `year` | Year the commit was made | int | Not used (time) |
| `author_date` | Date and time the author made the commit (stored as a Unix timestamp; the notebook converts it to a date) | datetime | Not used (used for split) |
| `la` | Lines of code added | int | Feature |
| `ld` | Lines of code deleted | int | Feature |
| `nf` | Number of modified files | int | Feature |
| `nd` | Number of modified directories | int | Feature |
| `ns` | Number of modified subsystems | int | Feature |
| `ent` | Distribution of modified code across each file | float | Feature |
| `ndev` | Number of developers who changed each modified file before, averaged over the modified files | float | Feature |
| `age` | Time in days since each modified file was last changed, averaged over the modified files | float | Feature |
| `nuc` | Number of unique earlier changes to each modified file, averaged over the modified files | float | Feature |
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

**Buggy rate per project** (after merging the three Hadoop names)

![Buggy rate per project](figures/buggy_rate_per_project.png)

- Buggy rates range from about 14 % (Camel) to 62 % (Hive). Hadoop is at 18.9 %, a normal rate, once its three names are merged (before the merge, `apache/hadoop` showed 0 %; see 4.2).

**Buggy rate per year**

![Buggy rate per year](figures/buggy_rate_per_year.png)

- The buggy rate rises until about 2010–2013 and then drops sharply in 2018–2019 to about 10 %, which may mean that the bugs in recent commits hadn't been found yet when the dataset was made.

---

## 4. Dataset audit

Two things in the first version of this project looked strange. I checked both against the dataset's own construction code ([`src/gitminer.py`](https://github.com/hosseinkshvrz/apachejit/blob/master/src/gitminer.py)), and both turned out to come from how the dataset was built, not from real behaviour of the code.

### 4.1 The `fix` feature is a shortcut

- **What looked strange:** in the first model, `fix` (is this a bug-fix commit?) was the second most important SHAP feature, and `fix = 1` alone pushed predictions strongly toward buggy.
- **What I checked:** the buggy share for fix vs non-fix commits:

  | | clean | buggy | buggy share |
  |---|---|---|---|
  | `fix = 0` | 75,508 | 20,476 | 21.3 % |
  | `fix = 1` | 2,927 | 7,763 | **72.6 %** |

- **The real cause:** in `collect_clean`, a commit only goes into the clean set if it is **not** in the list of bug-fixing commits (`bug_fix_all.csv`). So bug-fix commits were mostly kept out of the clean group by construction, while nothing kept them out of the buggy group. Bug fixes may be somewhat riskier than other changes in real projects (Kamei et al. 2013), but a 72.6 % vs 21.3 % gap here is mostly made by the dataset, and it can't be measured fairly in ApacheJIT.
- **What I changed:** `fix` is removed from the features. Both models use the other 12.

### 4.2 `apache/hadoop` is not a labelling gap

- **What looked strange:** `apache/hadoop` had 11,964 commits and 0 buggy ones, while `apache/hadoop-hdfs` (76 %) and `apache/hadoop-mapreduce` (63 %) were the most buggy values. I first dropped `apache/hadoop` as a labelling gap.
- **The real cause:** HDFS and MapReduce live inside the main Hadoop git repo (the project map in `gitminer.py` is `'HDFS': ['apache/hadoop-hdfs', 'apache/hadoop']`, and the same for MapReduce). Buggy commits were named after their Jira project (HDFS, MAPREDUCE), while clean commits were named after the git repo they were found in, mostly `apache/hadoop`. So it is one project under three names:

  | | commits | buggy |
  |---|---|---|
  | `apache/hadoop` | 11,964 | 0 |
  | `apache/hadoop-hdfs` | 2,907 | 2,222 |
  | `apache/hadoop-mapreduce` | 1,321 | 838 |
  | **all three together** | **16,192** | **3,060 (18.9 %)** |

  Dropping only `apache/hadoop` threw away 91 % of Hadoop's clean commits and kept all its buggy ones, leaving 4,228 Hadoop commits that were 72 % buggy.
- **What I changed:** the three names are merged into `apache/hadoop` before the EDA, and all 106,674 commits are used.

### 4.3 How much the two problems inflated the scores

Same models and settings, rerun on four versions of the data (test set, notebook section 4.4.2):

| Version | LR ROC-AUC | LR PR-AUC | CatBoost ROC-AUC | CatBoost PR-AUC | Random PR-AUC |
|---|---|---|---|---|---|
| First version: drop `apache/hadoop`, with `fix` | 0.859 | 0.635 | 0.880 | 0.700 | 0.178 |
| Drop `apache/hadoop`, no `fix` | 0.819 | 0.487 | 0.836 | 0.535 | 0.178 |
| All Hadoop kept, with `fix` | 0.849 | 0.570 | 0.865 | 0.619 | 0.137 |
| **Final: all Hadoop kept, no `fix`** | **0.798** | **0.381** | **0.811** | **0.393** | **0.137** |

- Removing `fix` alone costs CatBoost about 0.05 ROC-AUC and 0.17–0.23 PR-AUC, so a large part of the first result was the shortcut.
- Keeping all of Hadoop lowers ROC-AUC by about 0.01–0.025. PR-AUC can't be compared directly across the two data versions, because the random baseline changes too (0.178 vs 0.137).
- Explanations are only useful if they point at real causes. Here SHAP pointed at a shortcut in the data, and that is how I found it.

---

## 5. Method

### 5.1 Train / validation / test split

- **Type:** time-based (sorted by `author_date` with a stable sort, no shuffling)
- **Ratio:** 70 / 15 / 15
- **Data:** all 106,674 commits (the three Hadoop names merged, see 4.2)

| Set | Rows | Date range | Buggy % |
|---|---|---|---|
| Train | 74,671 | 2003-09-11 to 2016-10-17 | 29.31 |
| Validation | 16,001 | 2016-10-17 to 2018-04-27 | 26.02 |
| Test | 16,002 | 2018-04-27 to 2019-12-26 | 13.66 |

- **Why time-based and not random:** A random split would let the model train on future commits and be tested on past ones. That leaks information and makes the scores look better than they would be in real use.

- The test buggy rate is 13.66 %, against 29 % for train and 26 % for validation. Bugs in the newest commits likely hadn't been found yet, so some test commits marked "clean" are really buggy.

### 5.2 Preprocessing

- **Features:** 12 (all of the change and author metrics; `fix` is excluded, see 4.1).
- **Log transform:** log1p on the 11 count-like features (la, ld, nf, nd, ns, ndev, age, nuc, aexp, arexp, asexp). They were heavily right-skewed (e.g. ld 13.9, la 8.4); after the transform all are between −0.6 and 2.2.
- **Scaling:** StandardScaler, fit on the training set only, then applied to validation and test with the training mean and std. All 12 features are scaled.
- **Class imbalance handling:** class_weight="balanced" (training set is 29 % buggy), so buggy commits get more weight in training. The same approach is used for CatBoost.

### 5.3 Models

| Model | Key settings |
|---|---|
| Baseline: Logistic regression | class_weight="balanced", max_iter=1000, random_state=42, on log1p + StandardScaler features |
| CatBoost | auto_class_weights="Balanced", iterations=1000 (stopped at 211 via early_stopping_rounds=50 on val AUC), learning_rate=0.05, depth=6, random_seed=42, on raw features |

### 5.4 Evaluation metrics

- Precision, Recall, F1, ROC-AUC, PR-AUC
- **PR-AUC of a random model** (= test-set buggy share): 0.137

---

## 6. Results

### 6.1 Test set

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Random (reference) | — | — | — | 0.50 | 0.137 |
| Baseline: Logistic regression | 0.251 | 0.819 | 0.384 | 0.798 | 0.381 |
| CatBoost | 0.262 | 0.840 | 0.399 | 0.811 | 0.393 |

- CatBoost is slightly better than logistic regression on every metric.
- PR-AUC 0.393 is almost 3 times the random baseline (0.137).
- Precision is low and recall is high because both models use the default 0.5 cutoff with balanced class weights, which flags many commits.
- **Compared with published work:** results on ApacheJIT in Keshavarz's MSc thesis (JITGNN, University of Waterloo, 2022) are about 0.78 ROC-AUC for a baseline and 0.81 for JITLine and JITGNN. They use the official ApacheJIT split (train 2003–2016, test 2017–2019), which is different from mine, so my results are in the same range but not directly comparable.

---

## 7. Explainability (SHAP)

### 7.1 Global importance

![SHAP summary plot](figures/shap_summary.png)

_Top features and what they mean:_
1. **la (lines added, 0.882):** By far the strongest signal. Commits adding many lines (red) push predictions toward buggy, while small additions (blue) push strongly toward clean, down to about −4 log-odds.
2. **age (days since the files were last changed, 0.208):** High values (red) push toward clean, and low values push slightly toward buggy. This is the opposite of the EDA, where buggy commits have a higher median age, so it needs a closer look (correlation with other features is a likely reason).
3. **nuc (unique earlier changes to the files, 0.186):** Files with a long change history (red) push toward buggy.

- More author experience (`aexp`, `arexp`, red) pushes toward clean, which matches the EDA in 3.1.
- No single feature now dominates the way `fix` did in the first version (see 4.1).

### 7.2 Two example commits

**True positive** (`apache/hive`, commit 83afdb4, 2018-05-29)
*Actual: buggy · Predicted score: 0.959*

![SHAP waterfall plot, true positive](figures/shap_waterfall_tp.png)

_Why the model flagged this commit:_ a very large change: la = 7,791 (+1.40), 9 subsystems (ns, +0.48), 78 files (nf, +0.26) and 335 lines deleted (ld, +0.19), made by an author with almost no experience in those subsystems (asexp = 0.125, +0.28). Every feature pushes toward buggy, and the log-odds reach 3.14.

**False positive** (`apache/camel`, commit a9b52e9, 2019-12-18)
*Actual: clean · Predicted score: 0.954*

![SHAP waterfall plot, false positive](figures/shap_waterfall_fp.png)

_Why the model flagged this commit:_ almost the same pattern: la = 2,083 (+1.35), 6 subsystems (ns, +0.49), low subsystem experience (asexp = 0.201, +0.26), 59 files (nf, +0.20) and 1,101 lines deleted (ld, +0.15), giving log-odds of 3.03. Nothing pushes toward clean. Either this large change was really clean, or, since it was made eight days before the end of the dataset, a bug it introduced had not been found yet (see label latency in 8).

The two examples look almost the same to the model: large, spread-out changes by authors new to the subsystem. The model can't tell them apart with these features alone.

_Note:_ with balanced class weights, the predicted score ranks commits by risk but is not a calibrated probability.

---

## 8. Limitations

- **Label latency:** The test set covers 2018–2019, where the buggy rate drops to 13.66 % (versus 29 % in train and 26 % in validation). Recent commits had less time for bugs to be reported and linked, so some commits labelled "clean" may actually contain undiscovered bugs, lowering measured precision and inflating false positives.
- **Noisy labels:** the buggy labels come from SZZ, which traces bug fixes back to the commits that last changed the fixed lines. SZZ makes mistakes, so some "buggy" and "clean" labels are wrong.
- **Default cutoff:** results use the default 0.5 cutoff, which is why recall is high and precision is low. Choosing the cutoff on the validation set is future work.
- **Dataset construction:** see the dataset audit in 4. `fix` can't be used as a feature, and the three Hadoop names must be merged.

---

## 9. How to run

1. Open the notebook in Google Colab: [apachejit_defect_prediction.ipynb](apachejit_defect_prediction.ipynb)
2. Run all cells (Runtime → Run all). The dataset is downloaded automatically from GitHub, from a fixed commit of the ApacheJIT repo.

**Main libraries:** pandas, scikit-learn, catboost 1.2.10, shap 0.54.1, matplotlib

---

## 10. References

1. H. Keshavarz and M. Nagappan, "ApacheJIT: A Large Dataset for Just-In-Time Defect Prediction," *Proc. MSR*, 2022.
2. Y. Kamei et al., "A Large-Scale Empirical Study of Just-in-Time Quality Assurance," *IEEE TSE*, 2013.
3. S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," *Proc. NeurIPS*, 2017.
4. H. Keshavarz, "JITGNN: A Deep Graph Neural Network for Just-In-Time Bug Prediction," MSc thesis, University of Waterloo, 2022.
