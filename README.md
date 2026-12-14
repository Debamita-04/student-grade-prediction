# Student Grade Prediction

A beginner-friendly machine-learning project that estimates a student's final mathematics grade using the UCI Student Performance dataset.

## Features
- Loads the official UCI mathematics student dataset automatically on first run.
- Cleans and preprocesses numeric and categorical variables with scikit-learn pipelines.
- Trains and compares Linear Regression, Ridge Regression, and Decision Tree Regressor.
- Reports RMSE and R² on a held-out test set.
- Provides a Streamlit interface for entering student details and predicting a grade.
- Displays a cautious academic-support message for estimates below 10/20.

## Dataset
**UCI Student Performance** (mathematics file: `student-mat.csv`), 395 records and 33 original attributes.

- Official dataset page: https://archive.ics.uci.edu/dataset/320/student+performance
- DOI: https://doi.org/10.24432/C5TG7T
- Citation: Cortez, P. (2008). *Student Performance*. UCI Machine Learning Repository.

The dataset is downloaded from UCI when the app is first run, so an internet connection is needed for the first launch. The raw data is not redistributed in this project archive.

## Important feature notes
The UCI dataset does **not** contain a direct attendance percentage or exact weekly study-hours measurement. This project uses:
- `absences` as an attendance-related indicator (more absences generally means lower attendance).
- `studytime` as the dataset's ordinal weekly study-time category (1 = less than 2 hours; 2 = 2–5 hours; 3 = 5–10 hours; 4 = more than 10 hours).
- `Medu` and `Fedu` for mother's and father's education levels.

`G1` and `G2` (earlier-period grades) are included as previous academic marks. They are known before the final grade `G3`, but their strong relationship with G3 can make the task easier than a prediction made at the very beginning of the school year.

## Setup (Windows)
1. Install Python 3.10 or later.
2. Extract this ZIP file.
3. Open Command Prompt in the extracted folder.
4. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Start the application:

```bash
streamlit run app.py
```

The browser will open the Student Grade Prediction app. The first launch downloads the dataset from UCI.

## Project structure
```text
Student_Grade_Prediction/
├── app.py
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   └── model.py
├── data/       # downloaded CSV is stored here on first run
└── outputs/    # reserved for generated evaluation outputs
```

## Evaluation
The app performs an 80/20 train-test split with `random_state=42`. All three models use the same split. The displayed metrics are calculated on the held-out test set:
- **RMSE:** typical prediction error in grade points; lower is better.
- **R²:** proportion of target variance explained by the model; higher is generally better.

No fixed scores are claimed in advance because the metrics are computed when the project is run.

## Limitations and responsible use
- The dataset represents students from two Portuguese schools, not every education system.
- Predictions are estimates and can be wrong; they should not be used to label, punish, or make high-stakes decisions about students.
- Family and background variables may reflect social circumstances rather than ability.
- The model is for learning and demonstration, not a validated educational intervention tool.

## License and attribution
Project source code: MIT License (see `LICENSE`).
Dataset: UCI dataset page identifies the data as CC BY 4.0. Credit the original source and cite Cortez (2008).
