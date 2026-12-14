# Student Grade Prediction — Project Report

## 1. Abstract
This project builds regression models to estimate students' final mathematics grades using historical academic and background information. It compares Linear Regression, Ridge Regression, and Decision Tree Regression using RMSE and R². A Streamlit interface allows a user to enter student details and obtain an estimated final grade.

## 2. Problem statement
Teachers may need an early indication of students who could benefit from additional academic support. The project explores whether selected student attributes from a historical dataset can provide a useful estimate of final grade.

## 3. Dataset
The project uses the mathematics subset (`student-mat.csv`) of the UCI Student Performance dataset. The target variable is `G3`, the final grade on a 0–20 scale. The original dataset contains demographic, family, school, social, and academic attributes.

## 4. Input features
The implementation uses age, studytime, absences, past class failures, mother's education (`Medu`), father's education (`Fedu`), extra educational support, internet access, family educational support, extracurricular activities, intention to pursue higher education, and extra paid classes.

The source dataset does not have a direct attendance-rate or exact weekly-hours field. Absences and the ordinal `studytime` category are used as related indicators. `G1` and `G2` are included as previous academic marks because the assignment asks the model to use previous marks. Since they are closely related to G3, the model should be understood as a later-term estimate rather than a beginning-of-year forecast.

## 5. Methodology
1. Download and load the UCI mathematics CSV.
2. Separate the selected features and target grade.
3. Split the records into training (80%) and testing (20%) subsets with a fixed random seed.
4. Impute numeric missing values using the median and scale numeric features.
5. Impute categorical missing values using the most frequent value and one-hot encode categories.
6. Train Linear Regression, Ridge Regression, and a depth-limited Decision Tree Regressor.
7. Compare test-set RMSE and R².
8. Use the trained Ridge model in the prediction interface.

## 6. Evaluation metrics
- RMSE = square root of the mean squared prediction error. Lower values indicate smaller typical errors.
- R² measures the proportion of variance explained by the model. Higher values are generally preferable; negative values are possible.

The application computes the metrics at runtime. Record the values shown in the Model comparison tab after running the project.

## 7. Application
The Streamlit application has three tabs: grade prediction, model comparison, and dataset information. It clips displayed grade estimates to the valid 0–20 range and shows a cautionary support message for estimates below 10.

## 8. Conclusion
The project demonstrates a complete supervised-learning workflow, from data acquisition and preprocessing to model evaluation and an interactive prediction interface. Results should be interpreted cautiously because the dataset is historical and limited to two Portuguese schools. The model is not intended for high-stakes decisions.

## 9. References
Cortez, P. (2008). *Student Performance*. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
Dataset page: https://archive.ics.uci.edu/dataset/320/student+performance
