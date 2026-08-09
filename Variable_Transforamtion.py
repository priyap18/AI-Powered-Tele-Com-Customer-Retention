import numpy as np
import pandas as pd
import os
import sys
import matplotlib.pyplot as plt
from scipy.stats import probplot
import seaborn as sns

from sklearn.preprocessing import QuantileTransformer
import warnings
warnings.filterwarnings("ignore")
from log_code import setup_logging
logger = setup_logging("variable_transformation")

def Var_Transforamtion(train_num , test_num):
    try:
        logger.info("\n__________________________Variable transformation is beginning_________________________\n")
        logger.info(f"Before applying variable transformation - Train numerical columns: {train_num.columns}\n, {train_num.isnull().sum()} Shape: {train_num.shape}")
        logger.info(f"Before applying variable transformation - Test numerical columns:{test_num.columns}\n, {test_num.isnull().sum()} Shape: {test_num.shape}")

        logger.info('\n---checking skewness:before---')
        for i in train_num:
            logger.info(f'{i} {train_num[i].skew()}')

        '''The skewness values indicate that  TotalCharges (0.97) are positively skewed, 
        while tenure (0.25) and MonthlyCharges (-0.22) fall within the acceptable range of -0.5 to +0.5, 
        indicating an approximately normal distribution. Therefore, a variable transformation technique 
        will be applied only to the TotalCharges column to reduce its skewness and improve normality, 
        while no transformation is required for the remaining continuous variables. '''

        # Apply Quantile Transformation to normalize the distribution of
        # 'TotalCharges' by reducing skewness .

        for i in ['TotalCharges']:

            qt = QuantileTransformer(output_distribution='normal', random_state=42)

            train_num[i+'_quan'] = qt.fit_transform(train_num[[i]])
            test_num[i+'_quan'] = qt.transform(test_num[[i]])

            train_num = train_num.drop(i, axis=1)
            test_num = test_num.drop(i, axis=1)

        logger.info("\n__________________________Variable transformation completed successfully_________________________\n")
        logger.info(f"After applying variable transformation - Train numerical columns: {train_num.columns}\n {train_num.isnull().sum()}\n Shape: {train_num.shape}")
        logger.info(f"After applying variable transformation - Test numerical columns: {test_num.columns}\n{test_num.isnull().sum()}\nShape: {test_num.shape}")

        logger.info('\n---checking skewness:after---')
        for i in train_num:
            logger.info(f'{i} {train_num[i].skew()}')
        return train_num , test_num
            # plt.figure(figsize=(8, 3))
            #

            # plt.subplot(1, 3, 1)
            # train_num[i].plot(kind='kde', label=i)
            #
            # plt.subplot(1, 3, 2)
            # sns.boxplot(x=train_num[i])
            #
            # plt.subplot(1, 3, 3)
            # probplot(train_num[i], dist='norm', plot=plt)
            # plt.tight_layout()
            # plt.show()

    except Exception as e:
        print(e)