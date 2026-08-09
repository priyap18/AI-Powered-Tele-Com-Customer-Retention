import numpy as np
import pandas as pd
import os
import sys
from sklearn.feature_selection import SelectKBest, chi2
import warnings
warnings.filterwarnings('ignore')
from log_code import setup_logging
logger = setup_logging('cat_feature_selection')
def cat_selection(x_train_cat,x_test_cat,y_train):
    try:
        logger.info("\n__________________________Categorical Feature Selection is beginning_________________________\n")
        logger.info(f"\nBefore applying categorical feature selection - Train categorical columns:\n {x_train_cat.columns}\n, \n{x_train_cat.isnull().sum()} \n\nShape: {x_train_cat.shape}")
        logger.info(f"\nBefore applying categorical feature selection - Test categorical columns:\n {x_test_cat.columns}\n, \n{x_test_cat.isnull().sum()} \n\nShape: {x_test_cat.shape}")

        logger.info("\n___________Applying Chi-Square Test for categorical feature selection____________\n")

        selector = SelectKBest(score_func=chi2, k='all')
        selector.fit(x_train_cat, y_train)
        chi_square = pd.DataFrame({'cat_col': x_train_cat.columns,
                                   'chi_score': selector.scores_,
                                   'pvalues': selector.pvalues_})

        logger.info(f"\nChi-Square Test Results:\n{chi_square}")

        logger.info("\n________Categorical features selected for removal (p-value >= 0.05):_______________")

        remove_col = chi_square[chi_square['pvalues'] >= 0.05]['cat_col'].tolist()

        sim_columns = ['SIM_BSNL', 'SIM_Jio', 'SIM_Vi']
        remove_col = [col for col in remove_col if col not in sim_columns]

        for i in remove_col:
            logger.info(f'{i}')
        x_train_cat = x_train_cat.drop(remove_col,axis=1)
        x_test_cat = x_test_cat.drop(remove_col,axis=1)

        logger.info("\n____________After removing categorical features with p-value >= 0.05:_____________")
        logger.info(f"\nRemaining train categorical columns:\n{x_train_cat.columns}\n\nShape: {x_train_cat.shape}")
        logger.info(f"\nRemaining test categorical columns:\n{x_test_cat.columns}\n\nShape: {x_test_cat.shape}")

        duplicate_col = []

        for i in range(len(x_train_cat.columns)):
            for j in range(i + 1, len(x_train_cat.columns)):
                col1 = x_train_cat.iloc[:, i]
                col2 = x_train_cat.iloc[:, j]

                if col1.equals(col2):
                    if x_train_cat.columns[j] not in duplicate_col:
                        duplicate_col.append(x_train_cat.columns[j])

        logger.info("\n_______________Duplicate categorical columns identified for removal:________________\n")
        logger.info(f"\n{duplicate_col}")

        x_train_cat_selection = x_train_cat.drop(duplicate_col, axis=1)
        x_test_cat_selection = x_test_cat.drop(duplicate_col, axis=1)

        logger.info("\n_______________After removing duplicate categorical columns:________________")
        logger.info("\n__________________________Categorical Feature Selection Completed__________________________\n")
        logger.info(f"\nRemaining train categorical columns:\n{x_train_cat_selection.columns}\n\n\n{x_train_cat_selection.isnull().sum()} \n\nShape: {x_train_cat_selection.shape}")
        logger.info(f"\nRemaining test categorical columns:\n{x_test_cat_selection.columns}\n\n\n{x_test_cat_selection.isnull().sum()} \n\nShape: {x_test_cat_selection.shape}")

        return x_train_cat_selection ,x_test_cat_selection

    except Exception as e:
        print(e)
