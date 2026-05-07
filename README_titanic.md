# 🚢 Titanic Dataset — Exploratory Data Analysis

Exploratory data analysis on the Titanic dataset using Python and Pandas.  
The goal is to understand which factors influenced passenger survival through filtering, grouping, and feature engineering.

## 📁 Scripts

### `Es1.py` — Exploration & Survival Analysis
- Dataset inspection: shape, dtypes, missing values per column
- Filtering: first class passengers, women in first class and their average age
- Survival rate by sex and by passenger class
- Feature engineering: `FamilySize` = SibSp + Parch + 1, `IsAlone` (binary)
- Missing value handling: Age filled with mean, Embarked with mode
- Sorting: 10 oldest and 10 youngest passengers
- Bonus: `AgeGroup` column (kid / adult / elderly) and survival rate per group

### `Es2.py` — Combined Analysis
- Survival rate by sex and passenger class combined
- Age group analysis (kid / teenager / adult / elderly) crossed with sex
- Fare vs survival: dataset split into 3 groups with `pd.qcut`
- Family size vs survival (solo / small family / large family)
- Deck extraction from `Cabin` column (`str[0]`) and survival rate per deck

## 🛠️ Libraries used
- `pandas` — data manipulation and analysis

## ▶️ How to run

1. Install the required library:
   ```
   pip install pandas
   ```
2. Download the `titanic.csv` dataset and place it in the same folder as the scripts  
   (available on [Kaggle](https://www.kaggle.com/datasets/yasserh/titanic-dataset))
3. Run either script:
   ```
   python Es1.py
   python Es2.py
   ```

## 📌 Notes
These scripts are part of a personal learning path focused on data analysis with Python.  
Work in progress — more scripts coming soon.
