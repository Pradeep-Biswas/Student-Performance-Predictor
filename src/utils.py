import os
import sys
import joblib

from src.logger import logger
from src.exception import CustomException


def save_object(file_path, obj):

    try:
        directory = os.path.dirname(file_path)

        os.makedirs(directory, exist_ok=True)

        joblib.dump(obj, file_path)

        logger.info(f"Object saved successfully at: {file_path}")

    except Exception as e:
        raise CustomException(e, sys)
    
def load_object(file_path):

    try:
        with open(file_path, "rb") as file_obj:
            return joblib.load(file_obj)

    except Exception as e:
        raise CustomException(e, sys)