import pandas as pd
import os
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from src.logger import logger

@dataclass
class DataIngestionConfig:
    train_data_path :str = os.path.join("artifacts","train.csv")
    test_data_path :str = os.path.join("artifacts","test.csv")
    raw_data_path :str = os.path.join("artifacts","raw.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()
        
    def initiate_data_ingestion(self):
        df = pd.read_csv("data/StudentsPerformance.csv")
        logger.info("Dataset is Loaded Successfully.")
        
        os.makedirs("artifacts", exist_ok=True)
        
        df.to_csv(
            self.ingestion_config.raw_data_path,
            index = False,
            header = True
        )
        
        logger.info("Performing train test split")
        train_df, test_df = train_test_split(
            df,
            test_size = 0.2,
            random_state=42
        )
        logger.info("Train test split is completed")
        train_df.to_csv(
            self.ingestion_config.train_data_path,
            index = False,
            header = True
        )
        
        test_df.to_csv(
            self.ingestion_config.test_data_path,
            index= False,
            header= True
        )
        
        return(
            self.ingestion_config.train_data_path,
            self.ingestion_config.test_data_path
        )
if __name__ == "__main__":

    obj = DataIngestion()

    train_path, test_path = obj.initiate_data_ingestion()

    print("Data Ingestion Completed!")
    print("Training data:", train_path)
    print("Testing data:", test_path)