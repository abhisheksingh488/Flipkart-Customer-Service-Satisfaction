# Flipkart Customer Service Satisfaction Prediction

**Machine Learning | Classification | Python | Scikit-learn | Streamlit**

## Project Overview

This project focuses on predicting customer satisfaction (CSAT) scores using Machine Learning classification techniques. It analyzes customer support interactions and identifies factors that influence customer satisfaction.

The main objective is to understand customer support experiences, evaluate service quality, and help businesses make data-driven decisions to improve customer satisfaction and customer retention.

## Business Problem

Customer satisfaction plays an important role in business growth and customer loyalty. Poor customer support experiences can negatively affect customer retention and brand reputation.

This project uses historical customer support data to predict CSAT scores and identify patterns related to customer service performance.

## Objectives

- Predict customer satisfaction scores using Machine Learning.
- Analyze factors affecting customer satisfaction.
- Understand customer support response patterns.
- Evaluate different classification models.
- Identify opportunities to improve customer support services.
- Build an interactive application for customer satisfaction prediction.

## Dataset Information

The project uses customer support data containing information such as:

- Communication channel
- Customer category and sub-category
- Customer remarks
- Issue reporting and response timestamps
- Product category
- Agent and supervisor details
- Agent shift and tenure bucket
- Customer Satisfaction Score (CSAT)

## Technologies & Libraries Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| NLTK | Text preprocessing |
| Imbalanced-learn | Handling class imbalance |
| Streamlit | Web application |
| Joblib / Pickle | Model persistence |

## Project Workflow

1. Data Collection and Loading
2. Exploratory Data Analysis (EDA)
3. Data Cleaning and Preprocessing
4. Missing Value Treatment
5. Feature Engineering
6. Text Preprocessing
7. Statistical Analysis and Hypothesis Testing
8. Data Visualization
9. Handling Imbalanced Data
10. Feature Scaling and Transformation
11. Model Building
12. Model Evaluation
13. Hyperparameter Tuning
14. Model Selection
15. Streamlit Application Development

## Machine Learning Models

Multiple classification models were evaluated to identify a suitable prediction model.

The K-Nearest Neighbors (KNN) Classifier was selected as the final model based on the initial model evaluation.

Model performance was evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Project Files

```text
Flipkart-Customer-Service-Satisfaction/
│
├── Copy_of_Sample_ML_Submission_Template (3).ipynb
├── app.py
├── best_knn_model (4).pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Project Locally

**1. Clone the repository**

```bash
git clone https://github.com/abhisheksingh488/Flipkart-Customer-Service-Satisfaction.git
```

**2. Navigate to the project folder**

```bash
cd Flipkart-Customer-Service-Satisfaction
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

## Streamlit Application

The project includes an interactive Streamlit application that provides a user interface for customer satisfaction prediction.

**Live Application:** [Add your deployed Streamlit URL here]

## Business Impact

This project can help businesses:

- Understand factors affecting customer satisfaction.
- Identify potential service quality issues.
- Improve customer support operations.
- Make data-driven decisions.
- Develop strategies to improve customer loyalty and retention.

## Future Improvements

- Improve model performance through advanced algorithms.
- Explore additional customer behavior features.
- Improve prediction accuracy and generalization.
- Add more interactive visualizations.
- Deploy the application with continuous model monitoring.

## Author

**Abhishek Singh**

GitHub: [@abhisheksingh488](https://github.com/abhisheksingh488)

---

**Project:** Flipkart Customer Service Satisfaction Prediction

**Domain:** Machine Learning | Data Analytics | Customer Experience

**Project Type:** Classification


