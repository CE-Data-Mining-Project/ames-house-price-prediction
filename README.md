# House Price Prediction — Ames, Iowa (Topic 4)

**Course:** Data Mining – Term Project  
**Group:** **3** | **SEED = `5016`**  
**Members:**
- Zeynep Sağlam – `221015016` *(smallest ID → `SEED = 5016`)*
- Büşra Oykut – `221015043`
- Melike Külahcı – `221015057`
- Yiğit Efe Erayhan – `221015058`
- Abdülkadir Kasım Teke – `221015061`

---

## Research Questions

1. **RQ1 (Feature Engineering & Log Transformations):** To what extent do domain-specific feature engineering (total living area, house/remodel/garage age, total bathrooms, quality interactions, binary flags) and log transformations of skewed variables reduce RMSE of linear (`Ridge`, `Lasso`) and ensemble tree (`Random Forest`, `Gradient Boosting`) models compared to raw base data?
2. **RQ2 (Scaling, Distance Metrics & Dimensionality Reduction):** How do `Min-Max` vs. `Z-Score` normalization, distance metrics (`Euclidean`, `Manhattan`, `Cosine`), and `PCA (95% variance)` affect generalization performance and runtime of `k-NN` and tree-based algorithms?
3. **RQ3 (Hyperparameter Tuning & Overfitting):** How does hyperparameter optimization (`GridSearchCV` vs. `RandomizedSearchCV`) affect prediction performance and overfitting (`Val RMSE - Train RMSE`) compared to default parameters?

---

## How to Run

### Google Colab & Shared Google Drive (No Local Setup Needed)
All notebooks, datasets, and exported outputs are available in our shared Google Drive folder:  
🔗 **Google Drive:** https://drive.google.com/drive/folders/1sfoiVOzw1i81ssxjeRSJ2rKyIK4ojoX5?usp=sharing

To re-run the entire project end-to-end in Google Colab without editing any code:
1. Open the shared Google Drive link above and click **Add shortcut to Drive** (into `MyDrive`, keeping the folder name `Ames House Price Project`).
2. *(Optional — raw data source)* Raw dataset (`train.csv`) is not committed to GitHub. It is already placed in the shared Drive folder above, or can be downloaded from Kaggle:  
   https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
3. Open the notebooks in order in Google Colab (`Python 3.10+`, fixed library versions listed in `requirements.txt`, CPU only, total runtime < 5 minutes) and click **Runtime → Run all**:
   1. `notebooks/00_Preparing_Data.ipynb` — 80% sampling (`SEED = 5016`) and 70/15/15 Train/Val/Test split.
   2. `notebooks/01_Eda.ipynb` — 10 EDA figures and interpretations strictly on `ames_train.csv`.
   3. `notebooks/02.1_Preprocessing.ipynb` — Leak-free outlier handling, imputation, feature engineering, encoding, and export of 3 clean CSV files.
   4. `notebooks/03_Modelling.ipynb` — Baseline, Ridge, Lasso, CART, k-NN, Random Forest, Gradient Boosting, XGBoost, Voting Ensemble, 5-Fold CV, Ablation Study, Test Evaluation, and results export (`results/tables/` & `results/figures/`).

---

## Folder Structure

```text
ames-house-price-prediction/
├── README.md                     # Project overview, Colab instructions, and final results
├── JOURNAL.md                    # Weekly team work log
├── requirements.txt              # Pinned Python 3.10+ library versions
├── notebooks/
│   ├── 00_Preparing_Data.ipynb   # 80% sampling (SEED=5016) & Train/Val/Test split
│   ├── 01_Eda.ipynb              # Exploratory Data Analysis (10 figures on Train only)
│   ├── 02.1_Preprocessing.ipynb  # Final leak-free preprocessing & feature engineering
│   └── 03_Modelling.ipynb        # Modelling, tuning, CV, ablation, test & export
├── src/
│   └── README.md                 # Kaggle & Google Drive dataset download links
├── results/
│   ├── tables/                   # Exported CSV comparison, ablation & error tables
│   └── figures/                  # Exported 300 DPI EDA and modelling PNG figures
└── report/                       # Final report PDF and presentation slides PDF
```

*(Note: Raw/split data files are excluded via `.gitignore` and hosted in the shared Google Drive folder. `notebooks/02_Preprocessing.ipynb` was our initial preprocessing draft preserved in history; `notebooks/02.1_Preprocessing.ipynb` is the final refactored leak-free pipeline used by `03_Modelling.ipynb`.)*

---

## Main Results (`SEED = 5016`)

### 5-Fold Cross-Validation (`Mean ± Std`), Validation & Hold-Out Test Comparison

| Model | 5-Fold CV RMSE ($ Mean ± Std) | 5-Fold CV MAE ($ Mean ± Std) | 5-Fold CV R² (Mean ± Std) | Val RMSE ($) | Val R² | Test Log-RMSE (All 176) | Test R² (All 176) | Test R² (175 Normal, Excl. `Id=1299`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Baseline (Dummy Mean)** | 78,237 ± 8,634 | 54,292 ± 3,543 | -0.0357 ± 0.0285 | 66,267 | -0.0226 | 0.4214 | -0.0111 | -0.0113 |
| **1. Ridge (Tuned)** | 23,918 ± 5,106 | 14,868 ± 1,558 | 0.9026 ± 0.0254 | 20,523 | 0.9019 | 0.1694 | 0.5248 | 0.9365 |
| **2. Lasso (Tuned)** | **23,540 ± 5,244** | 14,769 ± 1,649 | **0.9055 ± 0.0261** | **20,293** | **0.9041** | 0.1631 | 0.5776 | 0.9377 |
| **3. Decision Tree (Tuned)** | 34,922 ± 5,048 | 23,901 ± 2,010 | 0.7924 ± 0.0328 | 29,838 | 0.7927 | 0.2003 | 0.7459 | 0.8419 |
| **4. k-NN (Tuned)** | 34,496 ± 7,188 | 20,744 ± 2,219 | 0.7994 ± 0.0460 | 28,655 | 0.8088 | 0.1738 | 0.7266 | 0.8196 |
| **5. Random Forest (Tuned)** | 27,424 ± 5,665 | 16,935 ± 1,624 | 0.8733 ± 0.0280 | 25,431 | 0.8494 | 0.1616 | 0.7888 | 0.8986 |
| **6. Gradient Boosting (Tuned)** | 25,776 ± 5,972 | 15,469 ± 1,884 | 0.8878 ± 0.0307 | 22,174 | 0.8855 | **0.1510** | **0.7891** | 0.9342 |
| **7. XGBoost (Tuned)** | 26,038 ± 6,299 | 15,962 ± 1,805 | 0.8852 ± 0.0346 | 21,390 | 0.8935 | 0.1517 | 0.7714 | 0.9312 |
| **8. Voting Ensemble (Top 4 Avg)** | 23,721 ± 5,765 | **14,275 ± 1,697** | 0.9046 ± 0.0286 | 20,427 | 0.9028 | 0.1556 | 0.6942 | **0.9394** |

- **Key Finding on Test Set Error Analysis:** All 176 test houses were preserved without target-based deletion. One known De Cock (2011) partial-sale anomaly (`Id = 1299`: `GrLivArea = 5,642` sq ft, `OverallQual = 10`, sold for `$160,000`) accounts for a single `$399,261` error. Tree-boosting models (`Gradient Boosting`, `XGBoost`) stay bounded on this anomaly, while on the 175 normal test houses the **Voting Ensemble** achieves **`Test R² = 0.9394`**.

---

## Who Did What

*(Short summary; the full signed contribution table is in Report Appendix A.)*

| Member | Main Technical Contributions |
| :--- | :--- |
| **Melike Külahcı (221015057)** | EDA Section 1 (Target & Log Transform), Preprocessing Section 3 (Feature Engineering & Skewness Log), Modelling Setup + Section 1 (Ridge & Lasso, RQ1 & RQ3) |
| **Abdülkadir Kasım Teke (221015061)** | EDA Section 2 (Areas & Outliers), Preprocessing Section 1 (Outlier Removal & Target Log), Modelling Section 5 (Gradient Boosting, XGBoost & Voting Ensemble) + Section 8 (Results Export) |
| **Büşra Oykut (221015043)** | EDA Section 3 (Quality & Year Trends), Preprocessing Section 5 (Clean Dataset Export), Modelling Section 2 (Decision Tree / CART) + Section 6 (5-Fold CV & Ablation Study) |
| **Zeynep Sağlam (221015016)** | EDA Section 4 (Missing Values & Neighborhoods), Preprocessing Section 4 (Ordinal & One-Hot Encoding), Modelling Section 3 (k-NN, Scaling, Distance Metrics & PCA — RQ2) + Section 7 (Final Test Set & Error Analysis) |
| **Yiğit Efe Erayhan (221015058)** | Data Sampling & Split (`00_Preparing_Data.ipynb`), EDA Section 5 (Correlation & Garage Capacity), Preprocessing Section 2 (Missing Imputation & Clipping), Modelling Section 4 (Random Forest), Reproducibility (`requirements.txt`, `README.md`, `JOURNAL.md`) |

---

## References and Data License

- **Dataset Source:** Kaggle — *House Prices: Advanced Regression Techniques* (`train.csv`, downloaded October 26, 2026): https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
- **Original Dataset Paper:** De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*. Journal of Statistics Education, 19(3). https://doi.org/10.1080/10691898.2011.11889627
- **Data License:** Publicly available educational dataset released for academic and competition use via the Journal of Statistics Education / Kaggle competition terms; contains anonymized municipal property sales records with no personal identifiers (KVKK/GDPR compliant).
