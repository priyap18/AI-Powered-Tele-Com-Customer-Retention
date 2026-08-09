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
logger = setup_logging('outlier_handling')

def out(x_train_num,x_test_num):
    try:
        logger.info("\n__________________________Outlier handling is beginning_________________________\n")
        logger.info(f"Before applying outlier handling - Train numerical columns: {x_train_num.columns}\n, {x_train_num.isnull().sum()} Shape: {x_train_num.shape}")
        logger.info(f"Before applying outlier handling - Test numerical columns: {x_test_num.columns}\n, {x_test_num.isnull().sum()} Shape: {x_test_num.shape}")

        # checking which columns have outliers using iqr method
        for i in x_train_num.columns:

            Q1 = x_train_num[i].quantile(0.25)
            Q3 = x_train_num[i].quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            outliers = x_train_num[(x_train_num[i] < lower) | (x_train_num[i] > upper)]

            logger.info(f"{i} Number of outliers: {len(outliers)}")

        '''Apply outlier handling techniques to the `TotalCharges_quantile` column. The other three columns contain no outlier values, 
         Outliers are detected using the IQR method.'''

        # first on training data

        Q1 = x_train_num['TotalCharges_quan'].quantile(0.25)
        Q3 = x_train_num['TotalCharges_quan'].quantile(0.75)
        iqr = Q3 - Q1

        lower = Q1 - 1.5 * iqr
        upper = Q3 + 1.5 * iqr

        x_train_num['TotalCharges_quan_iqr'] = np.where(x_train_num['TotalCharges_quan'] > upper,upper,np.where(
            x_train_num['TotalCharges_quan'] < lower,lower,x_train_num['TotalCharges_quan']))

        x_test_num['TotalCharges_quan_iqr'] = np.where(x_test_num['TotalCharges_quan'] > upper, upper, np.where(
            x_test_num['TotalCharges_quan'] < lower, lower, x_test_num['TotalCharges_quan']))

        x_train_num = x_train_num.drop('TotalCharges_quan',axis=1)
        x_test_num = x_test_num.drop('TotalCharges_quan',axis=1)


        logger.info( "\n__________________________Outlier handling completed successfully_________________________\n")

        # Again checking which columns have outliers using iqr method
        for i in x_train_num.columns:
            Q1 = x_train_num[i].quantile(0.25)
            Q3 = x_train_num[i].quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            outliers = x_train_num[(x_train_num[i] < lower) | (x_train_num[i] > upper)]

            logger.info(f"{i} Number of outliers: {len(outliers)}")

        logger.info(f"After applying outlier handling - Train numerical columns: {x_train_num.columns}\n, {x_train_num.isnull().sum()} Shape: {x_train_num.shape}")
        logger.info(f"After applying outlier handling - Test numerical columns: {x_test_num.columns}\n, {x_test_num.isnull().sum()} Shape: {x_test_num.shape}")

        return x_train_num , x_test_num

    except Exception as e:
        print(e)