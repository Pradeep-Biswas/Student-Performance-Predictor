# Student Performance Predictor

I built this project to get some hands-on experience with machine learning and understand how a model can be used in a real application.

The idea is simple: predict a student's mathematics score using information such as their reading and writing scores, gender, parental education, lunch type, and test preparation status.

I started with the dataset, explored the data, worked on preprocessing, trained a few regression models, and then connected the best-performing model to a Streamlit application.

## What does this project do?

The application takes some basic information about a student and predicts their mathematics score.

It also displays a small performance summary so that users can get a better idea of the prediction.

## Technologies used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Dataset

I used a Students Performance dataset containing 1,000 student records.

It includes the following information:

- Gender
- Race/ethnicity
- Parental level of education
- Lunch type
- Test preparation course
- Reading score
- Writing score
- Mathematics score

For this project, **math score is the target variable**, while the remaining seven columns are used as input features.

## How I built it

I divided the project into a few steps rather than putting everything into one Python file.

1. **Data ingestion:** Loaded the dataset and divided it into training and testing data.
2. **Data transformation:** Handled numerical and categorical features using imputers, StandardScaler, and OneHotEncoder.
3. **Model training:** Trained and compared different regression algorithms.
4. **Model evaluation:** Compared the models using RMSE, MAE, and R² score.
5. **Prediction pipeline:** Created a separate pipeline to load the saved model and make predictions on new inputs.
6. **Streamlit application:** Built an interactive interface where users can enter student information and get a predicted score.

## Models I tried

I experimented with the following algorithms:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- AdaBoost Regressor

I also used GridSearchCV with 5-fold cross-validation to tune the model parameters.

Linear Regression performed best on the test dataset.

## Model results

These are the results I got from the final test dataset:

| Metric | Score |
|---|---:|
| R² Score | 0.8804 |
| MAE | 4.2148 |
| RMSE | 5.3940 |

The R² score indicates that the model explains approximately 88% of the variation in mathematics scores in the test data.

## Running the project locally

First, clone the repository:

```bash
git clone https://github.com/Pradeep-Biswas/Student-Performance-Predictor.git
cd Student-Performance-Predictor
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Generate the preprocessing and model files:

```bash
python -m src.components.data_ingestion
python -m src.components.data_transformation
python -m src.components.model_trainer
```

Finally, start the Streamlit application:

```bash
streamlit run app.py
```

## Project structure

```text
Student-Performance-Predictor/
│
├── artifacts/
├── data/
├── notebooks/
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   │
│   ├── pipeline/
│   │   └── predict_pipeline.py
│   │
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
│
├── app.py
├── test_prediction.py
├── requirements.txt
└── README.md
```

## A few things I want to improve

This is not the end of the project. There are still a few things I would like to work on:

- Improve the model through further experimentation.
- Add more useful visualizations and insights.
- Explore ways to make predictions more reliable.
- Deploy the application so that it can be accessed online.

## Note

This project is made for learning and demonstration purposes. The predicted mathematics score is an estimate from a machine learning model, not an official assessment of a student's academic ability.

---

**Built by [Pradeep Biswas](https://github.com/Pradeep-Biswas)**

[GitHub Repository](https://github.com/Pradeep-Biswas/Student-Performance-Predictor)