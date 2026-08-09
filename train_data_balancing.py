import pandas as pd
import os
import sys
import imblearn
from imblearn.over_sampling import SMOTENC
import warnings
warnings.filterwarnings('ignore')
from log_code import setup_logging
logger = setup_logging('train_data_balancing')

def balancing_data(x_train , y_train):
    try:
        logger.info("\n__________________________Data Balancing is beginning__________________________\n")
        logger.info(f"Before applying SMOTENC  on final_train_data shape: {x_train.shape}")
        logger.info(f"Before applying SMOTENC on y_train class distribution:\n{y_train.value_counts()}")

        continuous_cols = ['tenure', 'MonthlyCharges']
        categorical_columns = [col for col in x_train.columns if col not in continuous_cols]
        categorical_indices = [x_train.columns.get_loc(col) for col in categorical_columns] # index storing . we can go with columns names no problem

        over_sample_smotenc = SMOTENC(categorical_features=categorical_indices , sampling_strategy={1:2500},random_state=42)

        x_train_balancing, y_train_balancing = over_sample_smotenc.fit_resample(x_train,y_train)

        logger.info("\n__________________________Data Balancing completed successfully__________________________\n")
        logger.info(f"After applying SMOTENC - X_train shape: {x_train_balancing.shape}")
        logger.info(f"After applying SMOTENC - y_train class distribution:\n{y_train_balancing.value_counts()}")
        logger.info(f'checking null values:\n\n {x_train_balancing.isnull().sum()}')

        return x_train_balancing , y_train_balancing

    except Exception as e:
        print(e)






