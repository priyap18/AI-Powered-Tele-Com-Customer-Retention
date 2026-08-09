# 🤖 AI-Powered Telecom Customer Retention

An end-to-end Machine Learning project that predicts whether a telecom customer is likely to **churn** and supports businesses in identifying customers who may require proactive retention strategies.

The project combines **Data Analysis, Data Preprocessing, Feature Engineering, Feature Selection, SMOTE, Machine Learning, Hyperparameter Tuning, Model Evaluation, Logging, Flask, and an Interactive Web Dashboard** into a complete customer-retention solution.

---

## 📌 Project Overview

Customer churn is one of the major challenges faced by telecom companies. When customers discontinue their services, businesses lose recurring revenue and may need to spend additional resources acquiring new customers.

This project develops an **AI-powered customer churn prediction system** that analyzes customer information and predicts whether a customer is likely to leave the telecom service.

The trained Machine Learning model is integrated into a **Flask web application**, allowing users to enter customer information and receive a real-time churn prediction.

The system is designed as an end-to-end Machine Learning pipeline, starting from raw customer data and ending with a deployed prediction application.

---

## 💼 Business Problem

Telecom customers have different characteristics such as:

- Contract type
- Tenure
- Internet service
- Payment method
- Monthly charges
- Total charges
- Technical support
- Online security
- Device protection
- Streaming services
- Billing preferences

These factors can influence customer churn.

Instead of waiting until customers leave, telecom companies can use Machine Learning to identify customers who are potentially at higher risk of churn.

### Business Goal

The system can help businesses:

- Identify customers at risk of churn
- Understand customer behavior
- Support proactive retention strategies
- Reduce customer churn
- Improve customer satisfaction
- Support data-driven business decisions

---

# 🎯 Project Objectives

The main objectives of this project are:

1. Analyze telecom customer data.
2. Perform Exploratory Data Analysis.
3. Identify missing values and data-quality issues.
4. Handle missing values appropriately.
5. Detect and treat outliers.
6. Apply variable transformations.
7. Encode categorical variables.
8. Perform feature engineering.
9. Select relevant features.
10. Handle class imbalance using SMOTE.
11. Train Machine Learning classification models.
12. Perform hyperparameter tuning.
13. Evaluate model performance.
14. Save the trained Machine Learning model.
15. Save the required preprocessing/scaling objects.
16. Develop a Flask-based prediction application.
17. Create an interactive customer-retention dashboard.
18. Implement logging for monitoring and debugging.

---

# 🔄 End-to-End Workflow

```text
Raw Telecom Customer Data
          │
          ▼
Data Understanding
          │
          ▼
Exploratory Data Analysis
          │
          ▼
Missing Value Treatment
          │
          ▼
Outlier Treatment
          │
          ▼
Variable Transformation
          │
          ▼
Categorical Encoding
          │
          ▼
Feature Engineering
          │
          ▼
Feature Selection
          │
          ▼
Train / Test Split
          │
          ▼
SMOTE
          │
          ▼
Model Training
          │
          ▼
Hyperparameter Tuning
          │
          ▼
Model Evaluation
          │
          ▼
Model Serialization
          │
     ┌────┴─────┐
     ▼          ▼
ML Model     Scaler
     │          │
     └────┬─────┘
          ▼
    Flask Backend
          │
          ▼
   Web Dashboard
          │
          ▼
   Customer Input
          │
          ▼
    Preprocessing
          │
          ▼
    Churn Prediction
          │
          ▼
Retention Decision Support


🏗️ Project Architecture

AI-Powered-Tele-Com-Customer-Retention/
│
├── app.py
│
├── CHURN_APP.pkl
├── standard_scaler.pkl
│
├── requirements.txt
├── README.md
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── src/
│   ├── data_ingestion/
│   ├── data_preprocessing/
│   ├── feature_engineering/
│   ├── feature_selection/
│   ├── model_training/
│   ├── model_evaluation/
│   └── logging/
│
├── notebooks/
│   └── churn_analysis.ipynb
│
├── dataset/
│   └── telecom_customer_churn.csv
│
└── logs/
    └── application.log

🧾 Model Features

1.SeniorCitizen
2.tenure_yeo_tri
3.MonthlyCharges_box_CapMS
4.TotalChargesAAA_yeo_CapMS
5.gender_Male
6.Partner_Yes
7.Dependents_Yes
8.PhoneService_ordinal
9.MultipleLines_ordinal
10.InternetService_ordinal
11.OnlineSecurity_ordinal
12.OnlineBackup_ordinal
13.DeviceProtection_ordinal
14.TechSupport_ordinal
15.StreamingTV_ordinal
16.StreamingMovies_ordinal
17.Contract_ordinal
18.PaperlessBilling_ordinal
19.PaymentMethod_ordinal


🧹 Data Preprocessing

Data preprocessing is performed to convert raw customer information into a format suitable for Machine Learning.

The preprocessing pipeline includes:

Data type correction
Missing-value handling
Outlier detection
Outlier treatment
Variable transformation
Categorical encoding
Feature engineering
Feature selection
Feature scaling

Proper preprocessing helps improve the quality and consistency of the data supplied to the Machine Learning model.

📊 Model Evaluation

The model can be evaluated using several classification metrics.

Accuracy

Measures the proportion of correctly classified observations.

Precision

Measures how many predicted positive cases are actually positive.

Recall

Measures how many actual positive cases were correctly identified.

F1 Score

Provides a balance between precision and recall.

ROC-AUC

Measures how well the model distinguishes between the classes across different classification thresholds.

Confusion Matrix

The confusion matrix contains:
                    Predicted
                No Churn   Churn

Actual
No Churn            TN       FP

Churn               FN       TP

📝 Logging

Logging is implemented to monitor important stages of the application and Machine Learning workflow.

Logging helps with:

Debugging
Error tracking
Monitoring
Pipeline execution
Identifying failures
Maintaining application records

Common logging levels include:
INFO
WARNING
ERROR

Example application flow:
Application Started
        ↓
Model Loaded
        ↓
Scaler Loaded
        ↓
Customer Input Received
        ↓
Input Validated
        ↓
Input Preprocessed
        ↓
Prediction Generated
        ↓
Response Returned


🌐 Flask Application

The trained Machine Learning model is integrated into a Flask web application.

The application allows users to enter customer information and obtain a churn prediction.

The architecture is:
User
 │
 ▼
Web Dashboard
 │
 ▼
Flask Application
 │
 ├── Load Model
 ├── Load Scaler
 ├── Validate Input
 ├── Transform Input
 └── Generate Prediction
 │
 ▼
Prediction Result

🐍 Flask Backend

The Flask application loads the serialized Machine Learning artifacts using Joblib.

Example:
import joblib

model = joblib.load("CHURN_APP.pkl")
scaler = joblib.load("standard_scaler.pkl")

🖥️ Frontend Dashboard

The project contains an interactive web dashboard for customer churn prediction.

The dashboard allows users to provide customer information including:

Senior Citizen
Tenure
Monthly Charges
Total Charges
Gender
Partner
Dependents
Phone Service
Multiple Lines
Internet Service
Online Security
Online Backup
Device Protection
Tech Support
Streaming TV
Streaming Movies
Contract
Paperless Billing
Payment Method

The information is submitted to the Flask backend, where it is transformed into the format expected by the Machine Learning model.

🔮 Prediction Workflow

The prediction process works as follows:

1. User enters customer information
              ↓
2. Flask receives the request
              ↓
3. Input values are validated
              ↓
4. Input is converted into model features
              ↓
5. Feature order is aligned
              ↓
6. Scaler transforms required values
              ↓
7. Machine Learning model receives input
              ↓
8. Prediction is generated
              ↓
9. Result is displayed on dashboard

📁 Project Structure

AI-Powered-Tele-Com-Customer-Retention/
│
├── app.py
│
├── CHURN_APP.pkl
├── standard_scaler.pkl
│
├── requirements.txt
├── README.md
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── images/
│
├── src/
│   ├── data_ingestion/
│   ├── data_preprocessing/
│   ├── feature_engineering/
│   ├── feature_selection/
│   ├── model_training/
│   ├── model_evaluation/
│   └── logging/
│
├── notebooks/
│   └── churn_analysis.ipynb
│
├── dataset/
│   └── telecom_customer_churn.csv
│
└── logs/
    └── application.log

🛠️ Technologies Used
Programming:
Python
Data Analysis:
Pandas
NumPy
Data Visualization:
Matplotlib
Seaborn
Machine Learning:
Scikit-learn
SMOTE
GridSearchCV
Web Development:
Flask
HTML
CSS
JavaScript
Model Serialization:
Joblib
Version Control
Git
GitHub

🚀 Future Improvements
1. Explainable AI

Integrate SHAP or similar techniques to explain why a customer is predicted to churn.

Example:
High Monthly Charges
        +
Month-to-Month Contract
        +
Low Tenure
        ↓
Higher Churn Risk
2. Churn Probability

Display the probability associated with the prediction.

Example
Churn Probability: 82%

3. Customer Risk Levels

Categorize customers into:
Low Risk
Medium Risk
High Risk
4. Automated Retention Recommendations

Generate personalized retention suggestions based on customer characteristics.

5. Model Monitoring

Track model performance after deployment.

6. Cloud Deployment

Deploy the application to a cloud platform for public accessibility.

7. Database Integration

Store prediction results and customer interactions in a database.

8. Analytics Dashboard

Add visualizations for:

Overall churn rate
Contract-wise churn
Service-wise churn
Payment-method churn
Customer segments
High-risk customers
🧠 Key Learning Outcomes

Through this project, the following concepts were practiced:

Python Programming
Object-Oriented Programming
Data Analysis
Exploratory Data Analysis
Data Cleaning
Missing Value Handling
Outlier Detection
Interquartile Range
Variable Transformation
Categorical Encoding
Feature Engineering
Feature Selection
SMOTE
Classification
Hyperparameter Tuning
GridSearchCV
Model Evaluation
Model Serialization
Flask
HTML
CSS
JavaScript
Logging
Git
GitHub
End-to-End Machine Learning Deployment
⭐ Project Highlights

✅ End-to-end Machine Learning project

✅ Telecom customer churn prediction

✅ Data preprocessing pipeline

✅ Missing-value handling

✅ Outlier treatment

✅ Variable transformation

✅ Categorical encoding

✅ Feature engineering

✅ Feature selection

✅ SMOTE for class imbalance

✅ Hyperparameter tuning

✅ Model evaluation

✅ Model serialization

✅ Flask web application

✅ Interactive prediction dashboard

✅ Application logging

✅ GitHub-ready project

⭐ Support

If you found this project useful or informative, consider giving the repository a ⭐ on GitHub.

Built with Python, Machine Learning, Flask, and a focus on data-driven customer retention.
