import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys
import warnings
warnings.filterwarnings("ignore")
from log_code import setup_logging
logger = setup_logging("Missing_values_handling")


def missing_value(x_train,x_test):
    try:
        logger.info('_______________________MISSING VALUES HANDLING__________________________\n')
        logger.info(f'Before applying missing value handling techniques to the training data. \n{x_train.isnull().sum()}')
        logger.info(f'Before applying missing value handling techniques to the testing data. \n{x_test.isnull().sum()}')
        for col in x_train:
            if x_train[col].isnull().sum() > 0:
                x_train[col] = x_train[col].fillna(x_train[col].mode()[0])

            if x_test[col].isnull().sum() > 0:
                x_test[col] = x_test[col].fillna(x_train[col].mode()[0])
        logger.info(f'After applying missing value handling techniques to the training data. \n{x_train.isnull().sum()}')
        logger.info(f'After applying missing value handling techniques to the testing data. \n{x_test.isnull().sum()}')

        return x_train, x_test

    except Exception as e:
        print(e)