import sys
import os

import pandas as pd
import numpy as np

from dataclasses import dataclass


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.logger import logger
from src.exception import CustomException
from src.utils import save_object


NUMERICAL_COLUMNS = [
    "reading score",
    "writing score"
]

CATEGORICAL_COLUMNS = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course"
]

TARGET_COLUMN = "math score"


num_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


cat_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        ("num_pipeline", num_pipeline, NUMERICAL_COLUMNS),
        ("cat_pipeline", cat_pipeline, CATEGORICAL_COLUMNS)
    ]
)


@dataclass
class DataTransformationConfig:

    preprocessor_obj_file_path: str = os.path.join(
        "artifacts",
        "preprocessor.pkl"
    )
    
    
class DataTransformation:

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()
        
    def initiate_data_transformation(self, train_path, test_path):

        try:
            logger.info("Starting data transformation")

            # Load training and testing datasets
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logger.info("Training and testing datasets loaded")

            # Separate input features and target variable
            input_feature_train_df = train_df.drop(
                columns=[TARGET_COLUMN],
                axis=1
            )

            target_feature_train_df = train_df[TARGET_COLUMN]

            input_feature_test_df = test_df.drop(
                columns=[TARGET_COLUMN],
                axis=1
            )

            target_feature_test_df = test_df[TARGET_COLUMN]

            logger.info("Separated input features and target variable")

            # Fit preprocessing on training data and transform it
            input_feature_train_arr = preprocessor.fit_transform(
                input_feature_train_df
            )

            # Transform testing data using the fitted preprocessor
            input_feature_test_arr = preprocessor.transform(
                input_feature_test_df
            )

            # Convert sparse matrices to dense arrays if necessary
            if hasattr(input_feature_train_arr, "toarray"):
                input_feature_train_arr = input_feature_train_arr.toarray()

            if hasattr(input_feature_test_arr, "toarray"):
                input_feature_test_arr = input_feature_test_arr.toarray()

            # Combine transformed features with target variable
            train_arr = np.c_[
                input_feature_train_arr,
                target_feature_train_df.to_numpy()
            ]

            test_arr = np.c_[
                input_feature_test_arr,
                target_feature_test_df.to_numpy()
            ]

            logger.info("Data transformation completed successfully")

            # Save fitted preprocessing object
            save_object(
                self.data_transformation_config.preprocessor_obj_file_path,
                preprocessor
            )

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            raise CustomException(e, sys)

if __name__ == "__main__":

    obj = DataTransformation()

    train_arr, test_arr, preprocessor_path = (
        obj.initiate_data_transformation(
            train_path=os.path.join("artifacts", "train.csv"),
            test_path=os.path.join("artifacts", "test.csv")
        )
    )

    print("Data Transformation Completed!")
    print("Training array shape:", train_arr.shape)
    print("Testing array shape:", test_arr.shape)
    print("Preprocessor saved at:", preprocessor_path)