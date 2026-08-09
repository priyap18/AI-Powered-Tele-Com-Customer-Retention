# main file
import numpy as np
import pandas as pd
import logging
import io
from sklearn.model_selection import train_test_split
from Missing_values_handling import missing_value
from Variable_Transforamtion import Var_Transforamtion
from Outlier_handling import out
from Numerical_Feature_selection import num_selection
from Categorical_to_Numerical import cat_num
from categorical_feature_selection import cat_selection
from sklearn.preprocessing import StandardScaler ,MinMaxScaler
from train_data_balancing import balancing_data
from all_model_check import all_model_checking
from sklearn.ensemble import GradientBoostingClassifier
from hyperparameter_tuning import  tuning_Gradien_Boosting
from sklearn.metrics import accuracy_score , confusion_matrix,classification_report
from sklearn.metrics import roc_auc_score
import pickle
from log_code import setup_logging
logger = setup_logging('main')
logger.info("Saving Final Model")
class Telecom_Customer_Churn:

    def __init__(self, path):
        try:
            # loading data set
            self.df = pd.read_csv(path)

            logger.info(f'Displays the first 5 rows of the dataset.\n{self.df.head()}\n')
            logger.info(f'the dataset shape is {self.df.shape}\n')
            logger.info(f'Check column names{self.df.columns}\n')
            logger.info(f'dataset information \n')
            buffer = io.StringIO()
            self.df.info(buf=buffer)
            logger.info(buffer.getvalue())

            logger.info('____________________convert string into numerical data ______________________')
            self.df['TotalCharges'] = pd.to_numeric(self.df['TotalCharges'], errors='coerce') # this columns contains numbers but they are in strings formate so convert into numbers
            logger.info(f'after converting string data into numeric :\nTotalCharges is {self.df['TotalCharges'].dtype}\n')
            self.df['SeniorCitizen'] = self.df['SeniorCitizen'].map({0:'0', 1:'1'})

            # removing unwanted columns customerID
            self.df = self.df.drop('customerID', axis = 1)

            # Adding a new column "sim"
            sim = ['Jio', 'Airtel', 'Vi', 'BSNL']
            d = np.random.randint(0, len(sim), len(self.df))
            self.df['SIM'] = [sim[i] for i in d]

            # checking our target variable information
            logger.info(f'checking how many times each unique value appears in the Churn column')
            logger.info(f'{self.df['Churn'].value_counts()}')

            # Convert 'Yes' to 1 and 'No' to 0 using map()
            self.df['Churn'] = self.df['Churn'].map({'No':0 , 'Yes':1})

            logger.info(f'\n Now checking updated data set after removing customer id and adding new column SIM  :\n ')
            buffer = io.StringIO()
            self.df.info(buf=buffer)
            logger.info(buffer.getvalue())
            logger.info('Checking null values :\n')
            logger.info(self.df.isnull().sum())

            # splitting data into X  independent columns  and y dependent columns
            logger.info('__________________Splitting data into Dependent and Independent columns _________________')
            self.x = self.df.drop(['Churn'], axis=1)
            self.y = self.df['Churn']

            logger.info(f' independent columns x shape \n {self.x.shape}\n independent columns names in  X :\n {self.x.columns}')
            logger.info(f'dependent columns :{self.y.shape}\n')

            # Split the data into train and test sets before preprocessing to prevent data leakage.
            logger.info('split the data into train and test sets before preprocessing to prevent data leakage')

            self.x_train,self.x_test,self.y_train,self.y_test = train_test_split(self.x, self.y, test_size=0.2, random_state = 42)

            logger.info(f'training data set shape of x_train and y_train : {self.x_train.shape} and {self.y_train.shape}')
            logger.info(f'testing data set shape of x_test and y_test : {self.x_test.shape} and {self.y_test.shape}\n')
            # print(self.y_train.value_counts())


        except Exception as e:
            print(e)

    def missing_values(self):
        try:
            logger.info('_______________________MISSING VALUES HANDLING__________________________\n')
            logger.info(f'Before applying missing value handling techniques to the training data. \n{self.x_train.isnull().sum()}')
            logger.info(f'Before applying missing value handling techniques to the testing data. \n{self.x_test.isnull().sum()}')
            logger.info(f'{self.x_train.shape}')
            logger.info(f'{self.x_test.shape}')

            self.x_train, self.x_test = missing_value(self.x_train,self.x_test)

            logger.info(f'After applying missing value handling techniques to the training data. \n{self.x_train.isnull().sum()}')
            logger.info(f'After applying missing value handling techniques to the testing data. \n{self.x_test.isnull().sum()}')
            logger.info(f'{self.x_train.shape}')
            logger.info(f'{self.x_test.shape}')
            logger.info('_________________missing values handling completed_________________________\n')

        except Exception as e:
            print(e)

    def data_separation(self):
        try:
            logger.info(f'================ Splitting the data into categorical and numerical data =================')
            logger.info(f'Before splitting the Train columns {self.x_train.columns}')
            logger.info(f'Before splitting the Test columns {self.x_test.columns}\n')

            self.x_train_num = self.x_train.select_dtypes(include=['number'])
            self.x_train_cat = self.x_train.select_dtypes(exclude=['number'])

            self.x_test_num = self.x_test.select_dtypes(include=['number'])
            self.x_test_cat = self.x_test.select_dtypes(exclude=['number'])

            logger.info(f'\nAfter splitting the Train numerical columns {self.x_train_num.columns} : \n {self.x_train_num.shape}')
            logger.info(f'\nAfter splitting the Train categorical  columns {self.x_train_cat.columns} : \n {self.x_train_cat.shape}')

            logger.info(f'\nAfter splitting the Test numerical columns {self.x_test_num.columns} : \n {self.x_test_num.shape}')
            logger.info(f'\nAfter splitting the Test categorical  columns {self.x_test_cat.columns} : \n {self.x_test_cat.shape}')
            logger.info('____________Data successfully split into categorical and numerical columns_________')

        except Exception as e:
            print(e)

    def variable_transform(self):
        try:
            logger.info("\n__________________________Variable transformation is beginning_________________________\n")
            logger.info(f"Before applying variable transformation - Train numerical columns: {self.x_train_num.columns}\n, {self.x_train_num.isnull().sum()} Shape: {self.x_train_num.shape}")
            logger.info(f"Before applying variable transformation - Test numerical columns:{self.x_test_num.columns}\n, {self.x_test_num.isnull().sum()} Shape: {self.x_test_num.shape}")

            self.x_train_num, self.x_test_num = Var_Transforamtion(self.x_train_num, self.x_test_num)

            logger.info("\n__________________________Variable transformation completed successfully_________________________\n")
            logger.info(f"After applying variable transformation - Train numerical columns: {self.x_train_num.columns}\n {self.x_train_num.isnull().sum()}\n Shape: {self.x_train_num.shape}")
            logger.info(f"After applying variable transformation - Test numerical columns: {self.x_test_num.columns}\n{self.x_test_num.isnull().sum()}\nShape: {self.x_test_num.shape}")

        except Exception as e:
            print(e)

    def outliers(self):
        try:
            logger.info("\n__________________________Outlier handling is beginning_________________________\n")
            logger.info(f"Before applying outlier handling - Train numerical columns: {self.x_train_num.columns}\n, {self.x_train_num.isnull().sum()} Shape: {self.x_train_num.shape}")
            logger.info(f"Before applying outlier handling - Test numerical columns: {self.x_test_num.columns}\n, {self.x_test_num.isnull().sum()} Shape: {self.x_test_num.shape}")

            self.x_train_num,self.x_test_num = out(self.x_train_num,self.x_test_num)

            logger.info( "\n__________________________Outlier handling completed successfully_________________________\n")

            logger.info(f"After applying outlier handling - Train numerical columns: {self.x_train_num.columns}\n, {self.x_train_num.isnull().sum()} Shape: {self.x_train_num.shape}")
            logger.info(f"After applying outlier handling - Test numerical columns: {self.x_test_num.columns}\n, {self.x_test_num.isnull().sum()} Shape: {self.x_test_num.shape}")

        except Exception as e:
            print(e)

    def num_selection_method(self):
        try:
            logger.info("\n__________________________Feature selection is beginning_________________________\n")
            logger.info(f"Before applying feature selection - Train numerical columns: {self.x_train_num.columns}\n, {self.x_train_num.isnull().sum()} Shape: {self.x_train_num.shape}")
            logger.info(f"Before applying feature selection - Test numerical columns: {self.x_test_num.columns}\n, {self.x_test_num.isnull().sum()} Shape: {self.x_test_num.shape}")

            self.x_train_num_selection, self.x_test_num_selection = num_selection(self.x_train_num,self.x_test_num)

            logger.info("\n__________________________Feature selection completed successfully_________________________\n")
            logger.info(f"After applying feature selection - Train numerical columns: {self.x_train_num_selection.columns}\n, {self.x_train_num_selection.isnull().sum()} Shape: {self.x_train_num_selection.shape}")
            logger.info(f"After applying feature selection - Test numerical columns: {self.x_test_num_selection.columns}\n, {self.x_test_num_selection.isnull().sum()} Shape: {self.x_test_num_selection.shape}")


        except Exception as e:
            print(e)

    def feature_scaling(self):

        try:
            logger.info(f'\n Before training data is :\n')
            logger.info(f'\n{self.x_train_num_selection.head()}')

            logger.info(f'\n Before testing data is :\n')
            logger.info(f'\n{self.x_test_num_selection.head()}')
            scaling = StandardScaler()
            # storing column names of data set ......
            train_column_names = self.x_train_num_selection.columns
            test_column_names = self.x_test_num_selection.columns


            self.scaled_train_data = scaling.fit_transform(self.x_train_num_selection)
            self.scaled_test_data = scaling.transform(self.x_test_num_selection)

            # it give array type data so we have to conver it again data frame type train and test

            self.x_train_num_selection = pd.DataFrame(self.scaled_train_data , columns=train_column_names)
            self.x_test_num_selection = pd.DataFrame(self.scaled_test_data , columns=test_column_names)

            logger.info(f"____________________________After applying StandardScaler - Train numerical columns:___________________\n")
            logger.info(f'\n{self.x_train_num_selection.head()}')
            logger.info(f"\n{self.x_train_num_selection.columns}\n")
            logger.info(f"\n{self.x_train_num_selection.isnull().sum()}\n")
            logger.info(f"Shape: {self.x_train_num_selection.shape}")

            logger.info(f"_________________________________After applying StandardScaler - Test numerical columns:___________________________\n")
            logger.info(f'\n{self.x_test_num_selection.head()}')
            logger.info(f"\n{self.x_test_num_selection.columns}\n")
            logger.info(f"\n{self.x_test_num_selection.isnull().sum()}\n")
            logger.info(f"Shape: {self.x_test_num_selection.shape}")
            # Save the trained scaler
            with open("scaler.pkl", "wb") as file:
                pickle.dump(scaling, file)
            logger.info("StandardScaler saved successfully as 'scaler.pkl'")

        except Exception as e:
            print(e)

    def cat_to_num(self):
        try:
            logger.info("\n__________________________Categorical to Numerical Encoding is beginning_________________________\n")
            logger.info(f"\nBefore applying categorical to numerical encoding - Train categorical columns:\n {self.x_train_cat.columns}\n, \n{self.x_train_cat.isnull().sum()} \n\nShape: {self.x_train_cat.shape}")
            logger.info(f"\nBefore applying categorical to numerical encoding - Test categorical columns: \n{self.x_test_cat.columns}\n, \n{self.x_test_cat.isnull().sum()} \n\nShape: {self.x_test_cat.shape}")

            self.x_train_cat,self.x_test_cat=cat_num(self.x_train_cat,self.x_test_cat)

            logger.info("\n__________________________Categorical to Numerical Encoding has been completed_________________________\n")
            logger.info(f"\nAfter applying categorical to numerical encoding - Train categorical columns:\n {self.x_train_cat.columns}\n, \n{self.x_train_cat.isnull().sum()} \n\nShape: {self.x_train_cat.shape}")
            logger.info(f"\nAfter applying categorical to numerical encoding - Test categorical columns: \n{self.x_test_cat.columns}\n, \n{self.x_test_cat.isnull().sum()} \n\nShape: {self.x_test_cat.shape}")


        except Exception as e:
            print(e)

    def cat_selection_method(self):
        try:
            logger.info("\n__________________________Categorical Feature Selection is beginning_________________________\n")
            logger.info(f"\nBefore applying categorical feature selection - Train categorical columns:\n {self.x_train_cat.columns}\n, \n{self.x_train_cat.isnull().sum()} \n\nShape: {self.x_train_cat.shape}")
            logger.info(f"\nBefore applying categorical feature selection - Test categorical columns:\n {self.x_test_cat.columns}\n, \n{self.x_test_cat.isnull().sum()} \n\nShape: {self.x_test_cat.shape}")

            self.x_train_cat_selection, self.x_test_cat_selection = cat_selection(self.x_train_cat,self.x_test_cat,self.y_train)

            logger.info("\n__________________________Categorical Feature Selection Completed__________________________\n")
            logger.info(f"\nRemaining train categorical columns:\n{self.x_train_cat_selection.columns}\n\n\n{self.x_train_cat_selection.isnull().sum()} \n\nShape: {self.x_train_cat_selection.shape}")
            logger.info(f"\nRemaining test categorical columns:\n{self.x_test_cat_selection.columns}\n\n\n{self.x_test_cat_selection.isnull().sum()} \n\nShape: {self.x_test_cat_selection.shape}")


        except Exception as e:
            print(e)

    def combine_data(self):
        try:
            logger.info("__________________Before Combining Features__________________\n")

            logger.info(f"Train numerical top five rows:\n{self.x_train_num_selection.head()}")
            logger.info(f"Train categorical top five rows:\n{self.x_train_cat_selection.head()}")

            logger.info(f"Test numerical top five rows:\n{self.x_test_num_selection.head()}")
            logger.info(f"Test categorical top five rows:\n{self.x_test_cat_selection.head()}")

            self.x_train_num_selection = self.x_train_num_selection.reset_index(drop=True)
            self.x_test_num_selection = self.x_test_num_selection.reset_index(drop=True)

            self.x_train_cat_selection = self.x_train_cat_selection.reset_index(drop=True)
            self.x_test_cat_selection = self.x_test_cat_selection.reset_index(drop=True)

            # Combine train data
            self.final_train_data = pd.concat(
                [self.x_train_num_selection, self.x_train_cat_selection],
                axis=1
            )

            # Combine test data
            self.final_test_data = pd.concat(
                [self.x_test_num_selection, self.x_test_cat_selection],
                axis=1
            )

            logger.info("Combined Train Data")
            logger.info(self.final_train_data.head())
            logger.info(self.final_train_data.shape)

            logger.info("Combined Test Data")
            logger.info(self.final_test_data.head())
            logger.info(self.final_test_data.shape)

        except Exception as e:
            logger.error(f"Error in combine_data(): {e}")
            print(e)
    def data_balancing(self):
        try:

            logger.info("\n__________________________Data Balancing is beginning__________________________\n")
            logger.info(f"Before applying SMOTENC  on final_train_data shape: {self.final_train_data.shape}")
            logger.info(f"Before applying SMOTENC on y_train class distribution:\n{self.y_train.value_counts()}")

            self.x_train_balance, self.y_train_balance = balancing_data(self.final_train_data, self.y_train)

            logger.info(f"After applying SMOTENC - X_train shape: {self.x_train_balance.shape}")
            logger.info(f"After applying SMOTENC - y_train class distribution:\n{self.y_train_balance.value_counts()}")

        except Exception as e:
            print(e)

    def all_models_comparison(self):
        try:
            logger.info("\n__________________________Comparing All Models__________________________\n")

            all_model_checking(self.x_train_balance,self.y_train_balance, self.final_test_data,  self.y_test)

            logger.info("_____________________________Model comparison completed successfully________________________.")
            logger.info("_________________:- Best model: Gradient Boosting -: ___________")
        except Exception as e:
            print(e)
    def tune_best_model(self):
        try:

            logger.info("\n__________________________Tuning Best Model__________________________\n")
            self.best_model = tuning_Gradien_Boosting(self.x_train_balance,self.y_train_balance)
            logger.info(f"Tuned best model ready: {self.best_model}")
            logger.info("\n__________________Testing Tuned Gradient Boosting Model__________________\n")

            self.y_pred = self.best_model.predict(self.final_test_data)

            logger.info(f"Accuracy : \n{accuracy_score(self.y_test, self.y_pred)}")
            logger.info(confusion_matrix(self.y_test, self.y_pred))
            logger.info(classification_report(self.y_test, self.y_pred))
            logger.info("Prediction on test data completed successfully.")

        except Exception as e:
            print(e)

    def train_final_model(self):
        try:
            logger.info("\n__________________________Training Final Model (Gradient Boosting)__________________________\n")
            # self.gb_final = GradientBoostingClassifier(n_estimators=100, learning_rate=0.19, max_depth=5, min_samples_leaf=3,
            #                                             min_samples_split=4, random_state=42, subsample=0.8)
            self.gb_final = GradientBoostingClassifier(n_estimators=100, random_state=42)
            self.gb_final.fit(self.x_train_balance, self.y_train_balance)

            logger.info(f"Final model trained: {self.gb_final}")

            logger.info("\n__________________________Evaluating Final Model on Test Data__________________________\n")

            self.y_pred_final = self.gb_final.predict(self.final_test_data)

            logger.info(f"Final Model Accuracy : {accuracy_score(self.y_test, self.y_pred_final)}")
            logger.info(f"Confusion Matrix:\n{confusion_matrix(self.y_test, self.y_pred_final)}")
            logger.info(f"\nClassification Report:\n{classification_report(self.y_test, self.y_pred_final)}")
            self.y_prob = self.gb_final.predict_proba(self.final_test_data)[:, 1]
            roc_auc = roc_auc_score(self.y_test, self.y_prob)
            logger.info(f"ROC-AUC Score (Test Data): {roc_auc:.4f}")
            logger.info("Final model evaluation completed successfully.")

            feature_importance = pd.DataFrame({
                "Feature": self.x_train_balance.columns,
                "Importance": self.gb_final.feature_importances_ })

            feature_importance = feature_importance.sort_values( by="Importance",ascending=False)

            logger.info(f'{feature_importance}')

        except Exception as e:
            print(e)

    def save_model(self):
        try:
            logger.info("\n__________________________Saving Final Model__________________________\n")

            with open("final_churn_model.pkl", "wb") as file:
                pickle.dump(self.gb_final, file)
            logger.info("Model saved successfully as 'final_churn_model.pkl'")

            with open("model_columns.pkl", "wb") as file:
                pickle.dump(list(self.final_train_data.columns), file)
            logger.info("Model columns saved successfully as 'model_columns.pkl'")

        except Exception as e:
            logger.error(f"Error saving model: {e}")
            print(e)
        # print(self.final_train_data.columns)

if __name__ == '__main__':
    obj = Telecom_Customer_Churn('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    obj.missing_values()
    obj.data_separation()
    obj.variable_transform()
    obj.outliers()
    obj.num_selection_method()
    obj.feature_scaling()
    obj.cat_to_num()
    obj.cat_selection_method()
    obj.combine_data()
    obj.data_balancing()
    obj.all_models_comparison()
    obj.tune_best_model()
    obj.train_final_model()
    obj.save_model()
