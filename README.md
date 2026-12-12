# 🎓 Student GPA Predictor

A machine learning web app that predicts a student's GPA from study habits, attendance, and activity data. The model is a **K-Nearest Neighbors (KNN) Regressor** built with scikit-learn, and the interface is built with **Streamlit**.

## Features

- Interactive web UI that fits a laptop screen without scrolling
- Predicts GPA on a 0–4 scale and shows a status badge (Excellent, Very Good, Average, Below Average, At Risk)
- Inputs are scaled with the same `StandardScaler` used during training
- Model and scaler are loaded once and cached for fast predictions

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn (KNeighborsRegressor, StandardScaler)
- Matplotlib, Seaborn (EDA)
- Streamlit (UI)
- joblib (model persistence)

## Project Structure

```
├── app.py                          # Streamlit app
├── Student.pkl                     # Trained KNN model
├── scaler.joblib                   # Fitted StandardScaler
├── Student_performance_knn.ipynb   # EDA, training and evaluation notebook
├── requirements.txt                # Dependencies
└── README.md
```

## Dataset

Student Performance dataset with student demographics, study habits, parental involvement, extracurricular activities, GPA and grade class.

**Features used by the model:**
`Age`, `StudyTimeWeekly`, `Absences`, `Tutoring`, `ParentalSupport`, `Extracurricular`, `Sports`, `Music`, `GradeClass`

**Target:** `GPA`

## Model Workflow

1. Loaded the data and dropped `StudentID`
2. Exploratory data analysis (distributions, scatter plots, correlation heatmap)
3. Dropped `Gender`, `Volunteering`, `Ethnicity` and `ParentalEducation`
4. Train/test split (67% / 33%)
5. Standardized features with `StandardScaler`
6. Trained a `KNeighborsRegressor` (`n_neighbors=2`)
7. Evaluated with MAE, MSE, R² and Adjusted R²
8. Saved the model and scaler with joblib

## Results

| Metric | Value |
|--------|-------|
| MAE | _add your value_ |
| MSE | _add your value_ |
| R² | _add your value_ |
| Adjusted R² | _add your value_ |

## Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/YOUR_USERNAME/student-gpa-predictor.git
cd student-gpa-predictor
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run the app**

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

## Screenshot

_Add a screenshot of the app here, for example:_
`![App Screenshot](screenshot.png)`

## Future Improvements

- Tune `n_neighbors` with cross-validation and compare with other regressors
- Remove `GradeClass` from the features to avoid target leakage, since it is derived from GPA
- Deploy on Streamlit Community Cloud

## Author

**Abhishek Yadav**
Aspiring Machine Learning Engineer

- GitHub: [YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- LinkedIn: _add your link_
