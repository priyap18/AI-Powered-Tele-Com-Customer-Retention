import numpy as np
import pandas as pd
import os
import sys
import matplotlib.pyplot as plt
from scipy.stats import probplot
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from log_code import setup_logging
logger = setup_logging('feature_selection')


def num_selection(x_train_num,x_test_num):
    try:
        logger.info("\n__________________________Feature selection is beginning_________________________\n")
        logger.info(f"Before applying feature selection - Train numerical columns: {x_train_num.columns}\n, {x_train_num.isnull().sum()} \nShape: \n{x_train_num.shape}")
        logger.info(f"Before applying feature selection - Test numerical columns: {x_test_num.columns}\n, {x_test_num.isnull().sum()} \nShape: \n{x_test_num.shape}")

        logger.info("\n_________________Correlation-Based Feature Selection is beginning_________________\n")

        logger.info(f"Checking correlation between numerical features:\n")
        logger.info(f"{x_train_num.corr()}")
        # # heat map
        # plt.figure(figsize=(6, 4))
        # sns.heatmap(x_train_num.corr(), annot=True, fmt='.2f')
        # plt.title("Correlation Heatmap")
        # plt.show()
        logger.info("\n\nRemoving 'TotalCharges_quan_iqr' because it is highly correlated with 'tenure' and 'MonthlyCharges', leading to multicollinearity.\n")

        x_train_num = x_train_num.drop('TotalCharges_quan_iqr',axis=1)
        x_test_num = x_test_num.drop('TotalCharges_quan_iqr',axis=1)

        logger.info(
            f"____________________After applying Correlation-Based Feature Selection_______________________ "
            f"\nTrain numerical columns: {x_train_num.columns}\n"
            f"\n{x_train_num.isnull().sum()} Shape: {x_train_num.shape}")

        logger.info(
            f"\n_____________________________After applying Correlation-Based Feature Selection ________________________ "
            f"\n testing numerical columns: {x_test_num.columns}\n"
            f"{x_test_num.isnull().sum()} Shape: {x_test_num.shape}")

        return x_train_num , x_test_num

    except Exception as e:
        print(e)
