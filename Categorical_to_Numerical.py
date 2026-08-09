import numpy as np
import pandas as pd
import os
import sys
import warnings
warnings.filterwarnings('ignore')
from log_code import setup_logging
logger = setup_logging('cat_to_num')

def cat_num(x_train_cat,x_test_cat):
    try:
        logger.info("\n__________________________Categorical to Numerical Encoding is beginning_________________________\n")
        logger.info(f"Before applying categorical to numerical encoding - Train categorical columns:\n {x_train_cat.columns}\n, \n{x_train_cat.isnull().sum()} \n\nShape: {x_train_cat.shape}")
        logger.info(f"Before applying categorical to numerical encoding - Test categorical columns: \n{x_test_cat.columns}\n, \n{x_test_cat.isnull().sum()} \n\nShape: {x_test_cat.shape}")

        col = []
        for i in x_train_cat.columns:
            if 'Contract' != i:
                col.append(i)
        # col = x_train_cat.columns.drop("Contract")

        x_train_cat = pd.get_dummies(x_train_cat , columns=col , drop_first=True , dtype=int)
        x_test_cat = pd.get_dummies(x_test_cat , columns=col , drop_first=True , dtype=int)

        x_train_cat['Contract'] = x_train_cat['Contract'].map({'Month-to-month': 0,'One year': 1,'Two year': 2})
        x_test_cat['Contract'] = x_test_cat['Contract'].map({'Month-to-month': 0,'One year': 1,'Two year': 2})

        logger.info("\n__________________________Categorical to Numerical Encoding has been completed_________________________\n")
        logger.info(f"\nAfter applying categorical to numerical encoding - Train categorical columns:\n {x_train_cat.columns}\n, \n{x_train_cat.isnull().sum()} \n\nShape: {x_train_cat.shape}")
        logger.info(f"\nAfter applying categorical to numerical encoding - Test categorical columns: \n{x_test_cat.columns}\n, \n{x_test_cat.isnull().sum()} \n\nShape: {x_test_cat.shape}")


        return x_train_cat,x_test_cat

    except Exception as e:
        print(e)

