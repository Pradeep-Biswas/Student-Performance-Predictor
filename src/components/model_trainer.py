
import os
import sys
from dataclasses import dataclass

import numpy as np

from sklearn.model_selection import GridSearchCV, KFold

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor
)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from src.logger import logger
from src.exception import CustomException
from src.utils import save_object


@dataclass
class ModelTrainerConfig:

    trained_model_file_path: str = os.path.join(
        "artifacts",
        "best_model.pkl"
    )


class ModelTrainer:

    def __init__(self):

        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):

        try:

            logger.info("Starting model training")

            # Step 1: Separate input features and target
            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            # Step 2: Define regression models and parameter grids
            models = {

                "Linear Regression": {
                    "model": LinearRegression(),
                    "params": {
                        "fit_intercept": [True, False]
                    }
                },

                "Decision Tree": {
                    "model": DecisionTreeRegressor(
                        random_state=42
                    ),
                    "params": {
                        "max_depth": [3, 5, 8, 10, None],
                        "min_samples_split": [2, 5, 10],
                        "min_samples_leaf": [1, 2, 4]
                    }
                },

                "Random Forest": {
                    "model": RandomForestRegressor(
                        random_state=42
                    ),
                    "params": {
                        "n_estimators": [100, 200],
                        "max_depth": [None, 5, 10],
                        "min_samples_split": [2, 5],
                        "min_samples_leaf": [1, 2]
                    }
                },

                "Gradient Boosting": {
                    "model": GradientBoostingRegressor(
                        random_state=42
                    ),
                    "params": {
                        "n_estimators": [100, 200],
                        "learning_rate": [0.05, 0.1],
                        "max_depth": [2, 3],
                        "min_samples_split": [2, 5]
                    }
                },

                "AdaBoost": {
                    "model": AdaBoostRegressor(
                        random_state=42
                    ),
                    "params": {
                        "n_estimators": [50, 100, 200],
                        "learning_rate": [0.01, 0.1, 1.0]
                    }
                }
            }

            # Step 3: Configure 5-Fold Cross Validation
            cv = KFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )

            model_report = {}
            best_models = {}

            # Step 4: Hyperparameter tuning
            for model_name, model_info in models.items():

                print(f"\nTraining {model_name}...")

                logger.info(
                    f"Starting GridSearchCV for {model_name}"
                )

                grid_search = GridSearchCV(
                    estimator=model_info["model"],
                    param_grid=model_info["params"],
                    scoring="neg_root_mean_squared_error",
                    cv=cv,
                    n_jobs=-1,
                    verbose=1,
                    refit=True
                )

                grid_search.fit(X_train, y_train)

                best_model = grid_search.best_estimator_

                best_models[model_name] = best_model

                best_rmse = -grid_search.best_score_

                model_report[model_name] = {
                    "RMSE": best_rmse,
                    "Best Parameters": grid_search.best_params_
                }

                print(f"Best CV RMSE: {best_rmse:.4f}")
                print(
                    f"Best Parameters: {grid_search.best_params_}"
                )

                logger.info(
                    f"{model_name} CV RMSE: {best_rmse}"
                )

            # Step 5: Select the model with lowest CV RMSE
            best_model_name = min(
                model_report,
                key=lambda name: model_report[name]["RMSE"]
            )

            best_model = best_models[best_model_name]

            print("\n" + "=" * 50)
            print("CROSS-VALIDATION MODEL COMPARISON")
            print("=" * 50)

            for model_name, result in model_report.items():

                print(f"\n{model_name}")
                print(f"CV RMSE: {result['RMSE']:.4f}")
                print(f"Parameters: {result['Best Parameters']}")

            print("\nSelected Model:", best_model_name)

            logger.info(
                f"Best model selected: {best_model_name}"
            )

            # Step 6: Final evaluation on untouched test data
            y_test_pred = best_model.predict(X_test)

            test_r2 = r2_score(y_test, y_test_pred)

            test_mae = mean_absolute_error(
                y_test,
                y_test_pred
            )

            test_rmse = np.sqrt(
                mean_squared_error(y_test, y_test_pred)
            )

            print("\n" + "=" * 50)
            print("FINAL TEST PERFORMANCE")
            print("=" * 50)

            print(f"Best Model: {best_model_name}")
            print(f"Test R2 Score: {test_r2:.4f}")
            print(f"Test MAE: {test_mae:.4f}")
            print(f"Test RMSE: {test_rmse:.4f}")

            # Step 7: Save the selected model
            save_object(
                self.model_trainer_config.trained_model_file_path,
                best_model
            )

            print(
                "\nBest model saved at:",
                self.model_trainer_config.trained_model_file_path
            )

            logger.info(
                "Model training completed successfully"
            )

            return {
                "best_model_name": best_model_name,
                "test_r2": float(test_r2),
                "test_mae": float(test_mae),
                "test_rmse": float(test_rmse),
                "model_path": self.model_trainer_config.trained_model_file_path
            }

        except Exception as e:

            logger.exception("Error occurred during model training")

            raise CustomException(e, sys)


# Step 8: Execute complete training pipeline
if __name__ == "__main__":

    from src.components.data_transformation import DataTransformation

    # Data Transformation
    data_transformation = DataTransformation()

    train_arr, test_arr, _ = (
        data_transformation.initiate_data_transformation(
            "artifacts/train.csv",
            "artifacts/test.csv"
        )
    )

    # Model Training
    model_trainer = ModelTrainer()

    result = model_trainer.initiate_model_trainer(
        train_arr,
        test_arr
    )

    print("\nModel Training Pipeline Completed!")
    print(result)
