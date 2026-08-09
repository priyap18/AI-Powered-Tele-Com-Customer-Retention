import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from log_code import setup_logging
logger = setup_logging('hyperparameter_tuning')

def tuning_Gradien_Boosting(x_train,y_train):
    try:
        logger.info('\n______________________________Hyperparameter Tuning Gradient Boosting__________________________\n')
        gd = GradientBoostingClassifier(random_state=42)
        param_grid = {
            "n_estimators": [100],
            "learning_rate": [0.19, 0.3, 0.35, 0.2, 0.1],
            "max_depth": [2, 3, 4, 5],
            "min_samples_split": [2, 3, 4],
            "min_samples_leaf": [3, 2, 4],
            "subsample": [0.8, 0.9, 1.0],
            "max_features": ["sqrt", "log2", None]}
        random_search = RandomizedSearchCV(
            estimator = gd,
            param_distributions= param_grid,
            n_iter=30,
            cv=5,
            scoring='roc_auc',
            verbose=2,
            random_state=42,
            n_jobs=-1)
        random_search.fit(x_train,y_train  )

        # best hyper parameters
        logger.info(f"Best Parameters:\n{random_search.best_params_}")
        logger.info(f"Best Cross-Validation roc_auc: {random_search.best_score_:.4f}")
        logger.info(f'{random_search.best_estimator_}')
        return random_search.best_estimator_

    except Exception as e:
        print(e)
