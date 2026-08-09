import pandas as pd
import os
import sys
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
from log_code import setup_logging
logger = setup_logging('all_model_checking')

# importing all models to train
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score , confusion_matrix , classification_report , roc_curve


def knn(X_train,y_train,X_test,y_test):
  global knn_reg
  knn_reg = KNeighborsClassifier(n_neighbors=5)
  knn_reg.fit(X_train,y_train)
  global knn_predictions
  knn_predictions = knn_reg.predict(X_test)
  logger.info(f"KNN Test Accuracy \n : {accuracy_score(y_test , knn_predictions)}\n\n")
  logger.info(f"KNN Confusion Matrix \n : {confusion_matrix(y_test,knn_predictions)}\n\n")
  logger.info(f"KNN Classification report \n : {classification_report(y_test,knn_predictions)}\n\n")

def nb(X_train,y_train,X_test,y_test):
  global nb_reg
  nb_reg = GaussianNB()
  nb_reg.fit(X_train,y_train)
  global nb_predictions
  nb_predictions = nb_reg.predict(X_test)
  logger.info(f"Naive Bayes Test Accuracy \n : {accuracy_score(y_test , nb_predictions)}\n\n")
  logger.info(f"Naive Bayes Confusion Matrix \n : {confusion_matrix(y_test,nb_predictions)}\n\n")
  logger.info(f"Naive Bayes Classification report \n : {classification_report(y_test,nb_predictions)}\n\n")

def lr(X_train,y_train,X_test,y_test):
  global lr_reg
  lr_reg = LogisticRegression(max_iter=1000, random_state=42)
  lr_reg.fit(X_train,y_train)
  global lr_predictions
  lr_predictions = lr_reg.predict(X_test)
  logger.info(f"Logistic Regression Test Accuracy \n : {accuracy_score(y_test , lr_predictions)}\n\n")
  logger.info(f"Logistic Regression Confusion Matrix \n : {confusion_matrix(y_test,lr_predictions)}\n\n")
  logger.info(f"Logistic Regression Classification report \n : {classification_report(y_test,lr_predictions)}\n\n")

def dt(X_train,y_train,X_test,y_test):
  global dt_reg
  dt_reg = DecisionTreeClassifier(criterion="entropy",random_state=42)
  dt_reg.fit(X_train,y_train)
  global dt_predictions
  dt_predictions = dt_reg.predict(X_test)
  logger.info(f"Decision Tree Test Accuracy \n : {accuracy_score(y_test , dt_predictions)}\n\n")
  logger.info(f"Decision Tree Confusion Matrix \n : {confusion_matrix(y_test,dt_predictions)}\n\n")
  logger.info(f"Decision Tree Classification report \n : {classification_report(y_test,dt_predictions)}\n\n")

def rf(X_train,y_train,X_test,y_test):
  global rf_reg
  rf_reg = RandomForestClassifier(criterion="entropy",n_estimators=100 , random_state=42)
  rf_reg.fit(X_train,y_train)
  global rf_predictions
  rf_predictions = rf_reg.predict(X_test)
  logger.info(f"Random Forest Test Accuracy \n : {accuracy_score(y_test , rf_predictions)}\n\n")
  logger.info(f"Random Forest Confusion Matrix \n : {confusion_matrix(y_test,rf_predictions)}\n\n")
  logger.info(f"Random Forest Classification report \n : {classification_report(y_test,rf_predictions)}\n\n")

def ada(X_train,y_train,X_test,y_test):

  global ada_reg
  ada_reg = AdaBoostClassifier(n_estimators=100,random_state=42)
  ada_reg.fit(X_train,y_train)
  global ada_predictions
  ada_predictions = ada_reg.predict(X_test)
  logger.info(f"Adaboost Test Accuracy \n : {accuracy_score(y_test , ada_predictions)}\n\n")
  logger.info(f"Adaboost Confusion Matrix \n : {confusion_matrix(y_test,ada_predictions)}\n\n")
  logger.info(f"Adaboost Classification report \n : {classification_report(y_test,ada_predictions)}\n\n")

def GB(X_train,y_train,X_test,y_test):
  global gb_reg
  gb_reg = GradientBoostingClassifier(n_estimators=100,random_state=42)
  gb_reg.fit(X_train,y_train)
  global gb_predictions
  gb_predictions = gb_reg.predict(X_test)
  logger.info(f"Gradient Boosting Test Accuracy \n : {accuracy_score(y_test , gb_predictions)}\n\n")
  logger.info(f"Gradient Boosting Confusion Matrix \n : {confusion_matrix(y_test,gb_predictions)}\n\n")
  logger.info(f"Gradient Boosting Classification report \n : {classification_report(y_test,gb_predictions)}\n\n")

def xgb_(X_train,y_train,X_test,y_test):
  global xgb_reg
  xgb_reg = XGBClassifier(n_estimators=100,random_state=42,eval_metric='logloss')
  xgb_reg.fit(X_train,y_train)
  global xgb_predictions
  xgb_predictions = xgb_reg.predict(X_test)
  logger.info(f"Xtreme Gradient Boosting Test Accuracy \n : {accuracy_score(y_test , xgb_predictions)}\n\n")
  logger.info(f"Xtreme Gradient Boosting Confusion Matrix \n : {confusion_matrix(y_test,xgb_predictions)}\n\n")
  logger.info(f"Xtreme Gradient Boosting Classification report \n : {classification_report(y_test,xgb_predictions)}\n\n")


def svc_(X_train, y_train, X_test, y_test):
  global svc_reg
  svc_reg = SVC(kernel='rbf', C=1.0, random_state=42)
  svc_reg.fit(X_train, y_train)
  global svc_predictions
  svc_predictions = svc_reg.predict(X_test)
  logger.info(f"Support Vector Machine Test Accuracy \n : {accuracy_score(y_test, svc_predictions)}\n\n")
  logger.info(f"Support Vector Machine Confusion Matrix \n : {confusion_matrix(y_test, svc_predictions)}\n\n")
  logger.info(f"Support Vector Machine Classification Report \n : {classification_report(y_test, svc_predictions)}\n\n")


def all_model_checking(X_train , y_train , X_test , y_test):

  try:
    logger.info("============KNN==========")
    knn(X_train, y_train, X_test, y_test)
    logger.info("============Naive Bayes==========")
    nb(X_train, y_train, X_test, y_test)
    logger.info("============Logistic Regression==========")
    lr(X_train, y_train, X_test, y_test)
    logger.info("============Decision Tree==========")
    dt(X_train, y_train, X_test, y_test)
    logger.info("============Random Forest==========")
    rf(X_train, y_train, X_test, y_test)
    logger.info("============Adaboost==========")
    ada(X_train, y_train, X_test, y_test)
    logger.info("============Gradient Boosting==========")
    GB(X_train, y_train, X_test, y_test)
    logger.info("============Xtreme Gradient Boosting==========")
    xgb_(X_train, y_train, X_test, y_test)
    logger.info('==============Support Vector Machine (SVC)==================')
    svc_(X_train, y_train, X_test, y_test)

    knn_fpr, knn_tpr, _ = roc_curve(y_test, knn_predictions)
    nb_fpr, nb_tpr, _ = roc_curve(y_test,nb_predictions)
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_predictions)
    dt_fpr, dt_tpr, _ = roc_curve(y_test, dt_predictions)
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_predictions)
    ada_fpr, ada_tpr, _ = roc_curve(y_test, ada_predictions)
    gb_fpr, gb_tpr, _ = roc_curve(y_test, gb_predictions)
    xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_predictions)
    svc_fpr, svc_tpr, _ = roc_curve(y_test, svc_predictions)

    # plotting roc_curve for all model...... checking
    plt.figure(figsize=(8, 6))
    plt.plot(knn_fpr, knn_tpr, label="KNN")
    plt.plot(nb_fpr, nb_tpr, label="Naive Bayes")
    plt.plot(lr_fpr, lr_tpr, label="Logistic Regression")
    plt.plot(dt_fpr, dt_tpr, label="Decision Tree")
    plt.plot(rf_fpr, rf_tpr, label="Random Forest")
    plt.plot(ada_fpr, ada_tpr, label="AdaBoost")
    plt.plot(gb_fpr, gb_tpr, label="Gradient Boosting")
    plt.plot(xgb_fpr, xgb_tpr, label="XGBoost")
    plt.plot(svc_fpr, svc_tpr, label="SVC")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    # plt.grid(True)
    plt.show()
  except Exception as e:
    print(e)

