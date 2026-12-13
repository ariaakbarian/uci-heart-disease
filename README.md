# UCI Heart Disease

Angiography records from four hospitals, 920 patients, as released by the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease). The original files are in `data/uci/` and were not edited. `analysis/eda.py` builds one table from the four processed files and writes the plots. `analysis/models.py` compares several classifiers, and a soft vote of three of them, without treating the four hospitals as one sample. `notebooks/cleveland.ipynb` is a closer look at the Cleveland file with Pandas.

## Layout

```
data/uci/                  original archive (raw files, processed files, costs/)
data/combined.csv          920 rows, produced by analysis/eda.py
analysis/eda.py
analysis/models.py
analysis/figures/          plots from the last run
analysis/results/eda_summary.txt
analysis/results/model_summary.txt
notebooks/cleveland.ipynb
```

## Fields

The processed files have the 14 attributes listed in `data/uci/heart-disease.names`. There is no header row.

| Column | Meaning |
|---|---|
| age | Age in years |
| sex | 0 female, 1 male |
| cp | Chest pain: 1 typical angina, 2 atypical angina, 3 non-anginal, 4 asymptomatic |
| trestbps | Resting blood pressure, mm Hg, on admission |
| chol | Serum cholesterol, mg/dl |
| fbs | Fasting blood sugar > 120 mg/dl (1 true, 0 false) |
| restecg | Resting ECG: 0 normal, 1 ST-T abnormality, 2 probable or definite left ventricular hypertrophy |
| thalach | Maximum heart rate during the exercise test |
| exang | Exercise-induced angina (1 yes, 0 no) |
| oldpeak | ST depression induced by exercise relative to rest |
| slope | Slope of the peak exercise ST segment: 1 upsloping, 2 flat, 3 downsloping |
| ca | Number of major vessels (0–3) colored by fluoroscopy |
| thal | Thallium stress test: 3 normal, 6 fixed defect, 7 reversible defect |
| num | Angiographic disease status, 0 through 4. 0 means no major vessel narrowed by more than 50% |

`num` is the diagnosis code (0 = no disease present, 1–4 = disease present, in the coding used by the source file). It is not the same field as `ca`. The notebook and the script both define `target = (num > 0)`.

## Where the rows come from

| Site | Processed file | Patients | num = 0 | num > 0 |
|---|---|---:|---:|---:|
| Cleveland Clinic Foundation | processed.cleveland.data | 303 | 164 | 139 (45.9%) |
| Hungarian Institute of Cardiology, Budapest | processed.hungarian.data | 294 | 188 | 106 (36.1%) |
| V.A. Medical Center, Long Beach | processed.va.data | 200 | 51 | 149 (74.5%) |
| University Hospital, Zurich | processed.switzerland.data | 123 | 8 | 115 (93.5%) |

`processed.hungarian.data` only contains `num` values 0 and 1. The 0–4 counts printed in `heart-disease.names` for Hungary (188, 37, 26, 28, 15) describe the original Hungarian database, not that processed file. Cleveland, Long Beach, and Switzerland match the counts in `heart-disease.names`.

`data/uci/WARNING` says `cleveland.data` was corrupted when the archive was moved between machines. The analysis uses `processed.cleveland.data`, which that note describes as usable.

`data/uci/costs/` is Peter Turney's 1995 test-cost files (Canadian dollar costs for the Ontario fee schedule). The script does not read them. The other loose files in `data/uci/` (`hungarian.data`, `new.data`, `reprocessed.hungarian.data`, `cleve.mod`, `bak`, and so on) are part of the original archive and are not inputs to the script.

## Cleaning in `analysis/eda.py`

- `?`, `-9`, and `-9.0` are read as missing. The processed files use `?`.
- Cholesterol equal to 0, and resting blood pressure equal to 0, are set to missing. Switzerland has cholesterol 0 on all 123 rows. Long Beach has cholesterol 0 on 49 rows and resting blood pressure 0 on 1 row. Cleveland and the processed Hungarian file have neither.
- After that, cholesterol is missing for 100% of Switzerland, 28.0% of Long Beach, and 7.8% of Hungary. `ca` is missing for 1.3% of Cleveland (4 values) and for 95.9–99.0% of the other three sites. `thal` is missing for 0.7% of Cleveland (2 values) and for 42.3–90.5% elsewhere. `slope` is missing for 64.6% of Hungary and 51.0% of Long Beach.

![Missing values per source](analysis/figures/missing_by_source.png)

The four sites are not samples from the same population. Disease is present in 36.1% of the Hungarian rows and 93.5% of the Swiss rows. A rate computed on all 920 rows mixes those referral patterns.

## Inside each hospital

Means below use the non-missing values at that site. Switzerland has no cholesterol values after zeros are removed, and only 8 rows with `num = 0`. Long Beach is missing peak heart rate and exercise angina on 26.5% of rows.

| Site | Mean age | Mean thalach | Mean oldpeak |
|---|---:|---:|---:|
| Cleveland | 54.4 | 149.6 | 1.04 |
| Hungarian | 47.8 | 139.1 | 0.59 |
| Long Beach | 59.4 | 122.8 | 1.32 |
| Switzerland | 55.3 | 121.6 | 0.65 |

Age, peak heart rate, and ST depression still separate `num = 0` from `num > 0` at Cleveland and in the processed Hungarian file. Long Beach is older in both groups, and peak heart rate barely moves (124.9 vs 122.2). Switzerland's age gap is 54.6 vs 55.4.

| Site | Mean age, num = 0 | Mean age, num > 0 | Mean thalach, num = 0 | Mean thalach, num > 0 | Mean oldpeak, num = 0 | Mean oldpeak, num > 0 |
|---|---:|---:|---:|---:|---:|---:|
| Cleveland | 52.6 | 56.6 | 158.4 | 139.3 | 0.59 | 1.57 |
| Hungarian | 46.9 | 49.5 | 145.0 | 128.8 | 0.21 | 1.25 |
| Long Beach | 56.8 | 60.2 | 124.9 | 122.2 | 0.74 | 1.47 |
| Switzerland | 54.6 | 55.4 | 136.6 | 120.5 | 0.54 | 0.66 |

![Age, peak heart rate, and ST depression by hospital](analysis/figures/numeric_by_source.png)

Exercise-induced angina keeps a higher disease rate at Cleveland (63/204 without it, 76/99 with it) and in Hungary (36/204 without it, 70/89 with it). At Long Beach the observed rates are 32/52 and 83/95. In Switzerland both sides are already high: 61/68 without angina and 53/54 with it.

Asymptomatic chest pain (type 4) is the high-rate group where the cell is large: Cleveland 105/144 (72.9%), Hungary 83/123 (67.5%), Long Beach 108/131 (82.4%), Switzerland 96/98 (98.0%). Atypical angina (type 2) stays low at Cleveland (9/50) and in Hungary (8/106). Long Beach has 14 of those rows, Switzerland 4.

The sex gap is readable at Cleveland (25/97 women, 114/206 men) and in Hungary (12/81 women, 94/213 men). Long Beach has 6 women in this file, and Switzerland has 10, all 10 with `num > 0`.

## Pooled comparisons

Numbers below are from `analysis/results/eda_summary.txt` (920 rows, zeros already removed). Means use whatever non-missing values each column has. Each Mann–Whitney test of healthy vs disease has p < 0.01. The largest of those five p-values is resting blood pressure, 0.0013.

| Feature | Mean, num = 0 | Mean, num > 0 |
|---|---:|---:|
| age | 50.5 | 55.9 |
| thalach | 148.8 | 128.3 |
| oldpeak | 0.42 | 1.26 |
| trestbps | 129.9 | 134.3 |
| chol | 240.2 | 254.0 |

Disease rate by category, same pooled table:

- Exercise-induced angina: 192/528 (36.4%) without it, 282/337 (83.7%) with it
- Sex: 50/194 (25.8%) of women, 459/726 (63.2%) of men
- Chest pain type 4 (asymptomatic): 392/496 (79.0%). Type 2 (atypical angina): 24/174 (13.8%)

The high rate among asymptomatic patients fits this cohort: the rows are people who underwent angiography, not a screening sample of people without symptoms. On the Cleveland file alone the same pattern shows up, at different rates: asymptomatic 105/144 (72.9%), atypical angina 9/50 (18.0%). See the notebook.

![Numeric features by disease status](analysis/figures/numeric_by_target.png)

Other plots: `analysis/figures/categorical_disease_rate.png`, `analysis/figures/corr_cleveland.png` (Spearman, Cleveland only, including `target`).

## Models

`analysis/models.py` predicts `target = (num > 0)`. Every score below is from `analysis/results/model_summary.txt`. The settings are fixed, so the table is a comparison of model families, not a tuned leaderboard. These scores are not a diagnosis.

On Cleveland every model sees all 13 processed attributes and the same stratified 5-fold split. Median and mode imputation are fit on the training fold only. `soft_vote` is the mean of the logistic, random-forest, and histogram-boosting probabilities from those folds. The neural net is a feedforward network with ReLU layers of 32 and 16 units, trained with Adam. Early stopping holds out 15% of each training split and does not see the rows being scored. Always predicting the larger Cleveland class (no disease, 164/303) is right 54.1% of the time. Sensitivity and specificity use a probability cutoff of 0.5.

| Model | AUC | Accuracy | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| Random forest | 0.914 | 0.822 | 0.791 | 0.848 |
| Soft vote | 0.910 | 0.822 | 0.755 | 0.878 |
| Logistic regression | 0.909 | 0.851 | 0.813 | 0.884 |
| Linear discriminant analysis | 0.905 | 0.848 | 0.799 | 0.890 |
| RBF support vector machine | 0.898 | 0.828 | 0.813 | 0.841 |
| k-nearest neighbors (k=15) | 0.896 | 0.815 | 0.741 | 0.878 |
| Histogram gradient boosting | 0.875 | 0.809 | 0.770 | 0.841 |
| Gaussian naive Bayes | 0.871 | 0.809 | 0.763 | 0.848 |
| Decision tree, depth 3 | 0.851 | 0.802 | 0.748 | 0.848 |
| Neural net, layers 32 and 16 | 0.841 | 0.779 | 0.705 | 0.841 |

The forest has the highest AUC. The logistic regression has the highest accuracy. Averaging the three members of the vote does not beat the forest on AUC. It sits between the forest and the logistic regression, with higher specificity than the forest and lower sensitivity. The neural net is last on this split, at an AUC of 0.841.

![Cleveland out-of-fold ROC](analysis/figures/roc_cleveland.png)

![Cleveland out-of-fold AUC by model](analysis/figures/model_auc_cleveland.png)

A separate logistic regression fit on all 303 Cleveland rows, not the model that produced the AUC, puts the largest positive weights on asymptomatic chest pain (`cp` 4), fluoroscopy vessel count (`ca`), and a reversible thallium defect (`thal` 7).

The second check holds out one hospital at a time and trains on the other three. `chol`, `slope`, `fbs`, `ca`, and `thal` are omitted, because a missing value there mostly means "this hospital did not record it." The fields that remain are age, resting blood pressure, peak heart rate, ST depression, sex, chest pain, exercise angina, and resting ECG. `mean AUC` is the unweighted mean of the four held-out AUCs.

| Model | Cleveland | Hungarian | Long Beach | Switzerland | Mean AUC |
|---|---:|---:|---:|---:|---:|
| k-nearest neighbors | 0.853 | 0.873 | 0.725 | 0.813 | 0.816 |
| Gaussian naive Bayes | 0.863 | 0.885 | 0.738 | 0.777 | 0.816 |
| Soft vote | 0.863 | 0.885 | 0.726 | 0.771 | 0.811 |
| Linear discriminant analysis | 0.865 | 0.885 | 0.740 | 0.754 | 0.811 |
| Random forest | 0.866 | 0.883 | 0.715 | 0.771 | 0.809 |
| Logistic regression | 0.867 | 0.884 | 0.746 | 0.725 | 0.805 |
| RBF support vector machine | 0.841 | 0.872 | 0.717 | 0.788 | 0.805 |
| Histogram gradient boosting | 0.834 | 0.859 | 0.691 | 0.791 | 0.794 |
| Neural net, layers 32 and 16 | 0.763 | 0.837 | 0.723 | 0.687 | 0.753 |
| Decision tree, depth 3 | 0.800 | 0.838 | 0.686 | 0.655 | 0.744 |

![Held-out hospital AUC](analysis/figures/model_auc_by_site.png)

For the linear models, the forest, and the vote, held-out AUC stays in a band around 0.83–0.89 for Cleveland and Hungary. The neural net falls to 0.763 when Cleveland is held out. Every model falls further on Long Beach and Switzerland. The majority-class rule on those two sites is already strong: 74.5% at Long Beach and 93.5% in Switzerland (115/123). No model in this list beats 93.5% accuracy on Switzerland. The highest Swiss accuracy is Gaussian naive Bayes at 0.821. AUC there is still above 0.5, and the largest of those AUCs is k-nearest neighbors at 0.813. Combining models does not remove the hospital difference.

## Running

Checked with Python 3.14.5 and pandas 3.0.3.

```bash
pip install -r requirements.txt
python analysis/eda.py
python analysis/models.py
```

`analysis/eda.py` rewrites `data/combined.csv`, its four figures, and `analysis/results/eda_summary.txt`. `analysis/models.py` rewrites `analysis/results/model_summary.txt`, `analysis/figures/roc_cleveland.png`, `analysis/figures/model_auc_cleveland.png`, and `analysis/figures/model_auc_by_site.png`.

The notebook resolves `processed.cleveland.data` from either the repository root or `notebooks/` as the working directory. The last cell writes `cleveland_clean.csv` into the working directory. That file is gitignored.

## Citation

Janosi, A., Steinbrunn, W., Pfisterer, M., and Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. Licensed CC BY 4.0.

The donors asked that publications name the principal investigator at each institution:

- Hungarian Institute of Cardiology, Budapest: Andras Janosi, M.D.
- University Hospital, Zurich, Switzerland: William Steinbrunn, M.D.
- University Hospital, Basel, Switzerland: Matthias Pfisterer, M.D.
- V.A. Medical Center, Long Beach and Cleveland Clinic Foundation: Robert Detrano, M.D., Ph.D.

Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., Schmid, J., Sandhu, S., Guppy, K., Lee, S., and Froelicher, V. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64, 304–310.

These files are a research dataset. They are not a tool for diagnosing a patient.
