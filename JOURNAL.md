# Project Journal — Ames House Price Prediction (Topic 4)

**Group Members:** Melike Külahcı (221015057), Abdülkadir Kasım Teke ("Kasım", 221015061), Büşra Oykut (221015043), Zeynep Sağlam (221015016), Yiğit Efe Erayhan (221015058)  
**Mandatory Group SEED:** `5016`

---

### Phase 1 (Oct 19 – Oct 25, 2026) — Setup & Reproducible Data Split
- Selected Topic 4 (House Price Prediction — Ames, Iowa) and set our group parameter `SEED = 5016` from the smallest student ID (`221015016`).
- Yiğit initialized the GitHub repository, downloaded `train.csv` (1,460 rows, 81 columns) from Kaggle, and created `notebooks/00_Preparing_Data.ipynb`.
- Applied the mandatory 80% sampling (`df.sample(frac=0.80, random_state=5016)` -> 1,168 houses) and split the data into Train (816), Validation (176), and Test (176) sets with matching target distributions.
- Next: finalize our research questions and plan exploratory data analysis across all five members.

### Phase 2 (Oct 26 – Nov 1, 2026) — Research Questions & Literature Review
- Formulated our three official research questions covering feature engineering & log transforms (RQ1), scaling, distance metrics & PCA (RQ2), and hyperparameter tuning vs. overfitting (RQ3).
- Shared our private repository link and research questions with the instructor before the November 2 checkpoint.
- Reviewed De Cock (2011) and `data_description.txt` to understand structural `NaN` values, ordinal quality scales, and known extreme partial-sale houses.
- Next: divide EDA figures evenly across all members using only `ames_train.csv`.

### Phase 3 (Nov 2 – Nov 8, 2026) — EDA Planning & Feature Exploration
- Assigned two visualization tasks to each member so every section of `01_Eda.ipynb` has independent analysis and clear interpretations.
- Verified that all exploratory analysis stays strictly on `ames_train.csv` (816 rows) without touching Validation or Test sets.
- Started testing distribution plots, skewness values, and missing-value ratios in Google Colab.
- Next: complete and merge all 10 EDA figures into `notebooks/01_Eda.ipynb`.

### Phase 4 (Nov 9 – Nov 16, 2026) — Exploratory Data Analysis (`01_Eda.ipynb`)
- Completed all 10 EDA figures across the team: Melike analyzed `SalePrice` skewness (`1.86 -> 0.12` after `log1p`), Kasım analyzed `GrLivArea`/`TotalBsmtSF` and detected the extreme outlier (`Id = 524`), Büşra analyzed `OverallQual` (`r = 0.80`) and `YearBuilt`/`YearRemodAdd` (including the 1950 remodel record floor), Zeynep analyzed the 18 missing-value columns and 25 neighborhoods, and Yiğit analyzed the correlation heatmap and garage capacity.
- Added `.gitignore` to prevent committing raw CSV files and course guideline PDFs, and fixed a Seaborn warning in Figure 10.
- Next: build the data preprocessing and feature engineering pipeline based on our EDA findings.

### Phase 5 (Nov 17 – Nov 23, 2026) — Initial Preprocessing Draft & Error Discovery
- Built the first version of `02_Preprocessing.ipynb` across all five members (Melike, Büşra, Kasım, Zeynep, Yiğit) and ran early baseline checks.
- Found several problems in our first draft: filling `GarageYrBlt` with `0` created an artificial outlier next to `1900–2010` years, `IsRemodeled` misclassified pre-1950 houses due to the 1950 record floor, saving 15 separate CSV files was overly complex, and standardizing rare `0/1` dummy columns distorted linear and distance models.
- Next: refactor preprocessing into a cleaner, strictly leak-free pipeline outputting only 3 clean datasets.

### Phase 6 (Nov 24 – Nov 29, 2026) — Clean Leak-Free Preprocessing (`02.1_Preprocessing.ipynb`)
- Rebuilt the full preprocessing pipeline in `notebooks/02.1_Preprocessing.ipynb` via five sequential team commits: Kasım removed `Id = 524` from Train only and log-transformed `SalePrice`; Yiğit fixed missing values (`GarageYrBlt` filled with `YearBuilt`, `LotFrontage` with `X_train` neighborhood medians, real basement missing values with `X_train` mode) and capped unseen extreme areas at `X_train` max; Melike added 15 domain features and log-transformed 23 skewed continuous columns before computing `OverallQual_Sq` and `Qual_x_TotalSF`; Zeynep dropped near-constant `Utilities`, applied 19 ordinal mappings + `TotalQual_Score`, and one-hot encoded nominal features (258 final features); Büşra exported the 3 clean CSV files.
- Verified zero missing values and zero data leakage across Train (815), Val (176), and Test (176).
- Next: implement and compare all regression models, hyperparameter tuning, cross-validation, and ablation study in `03_Modelling.ipynb`.

### Phase 7 (Nov 30 – Dec 3, 2026) — Modelling, CV, Ablation Study & Reproducibility (`03_Modelling.ipynb`)
- Completed `notebooks/03_Modelling.ipynb` with leak-free `Pipeline` + `ColumnTransformer` scaling across all five members: Melike built Setup, Baseline (`DummyRegressor`), and Ridge/Lasso (Lasso `Val R² = 0.9041`); Büşra built Decision Tree/CART (`Val R² = 0.7927`), 5-Fold CV (`Mean ± Std`), and the Ablation Study; Zeynep built k-NN with RQ2 scaling/distance/PCA (`Z-Score + Manhattan Val R² = 0.8125`) and Hold-Out Test evaluation; Yiğit built Random Forest (`Val R² = 0.8494`, `PCA R² = 0.8595`); Kasım built Gradient Boosting (Huber loss), XGBoost, Voting Ensemble (`Val R² = 0.9028`), and Section 8 results export.
- On the unseen Test set (176 houses), Gradient Boosting (`Log-RMSE = 0.1510`) and XGBoost (`0.1517`) handled the `Id = 1299` partial-sale anomaly best; on the 175 normal test houses, Voting Ensemble achieved `Test R² = 0.9394` (`Lasso = 0.9377`, `Ridge = 0.9365`, `GB = 0.9342`, `XGBoost = 0.9312`).
- Added `requirements.txt`, `src/README.md` (dataset download links), `README.md`, and exported `results/` tables and figures.
- Next: write the final report and presentation slides, and prepare for individual live-code Q&A.

### Phase 8 (Dec 4 – Dec 6, 2026) — Final Report, Presentation Slides & Q&A Preparation
- Wrote the final report `report/G3_report.pdf`; all five members (Melike, Kasım, Büşra, Zeynep, Yiğit) contributed equally to writing, editing, and reviewing it.
- Prepared the presentation slides `G3_slides.pdf`; all five members contributed equally to their content, design, and final review.
- Each member reviewed their own notebook sections with `SEED = 5016` to prepare for the individual live-code Q&A.
