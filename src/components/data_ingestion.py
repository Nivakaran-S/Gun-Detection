import os 
import kagglehub
import shutil
from config.data_ingestion_config import *
from src.exception.custom_exception import NetworkSecurityException
from src.logging import logger
import sys
import zipfile

class DataIngestion:
    def __init__(self, dataset_name:str, target_dir:str):
        self.dataset_name = dataset_name
        self.target_dir = target_dir

    def create_raw_dir(self):
        raw_dir = os.path.join(self.target_dir, "raw")
        if not os.path.exists(raw_dir):
            try:
                os.makedirs(raw_dir)
                logger.logging.info(f"Raw directory created at {raw_dir}")
            except Exception as e:
                logger.error("Error while creating directory..")
                raise NetworkSecurityException(e, sys)
        return raw_dir

    def extract_images_and_labels(self, path:str, raw_dir:str):
        try:
            if path.endswith(".zip"):
                logger.info("Extracting zip file")

                with zipfile.ZipFile(path, 'r') as zip_ref:
                    zip_ref.extractall(path)
            
            images_folder = os.path.join(raw_dir, "images")
            labels_folder = os.path.join(raw_dir, "labels")

            if os.path.exists(images_folder):
                shutil.move(images_folder, os.path.join(raw_dir, "Images"))
                logger.info("Images moved successfully")
            else:
                logger.info("Images folder dont exist..")

            if os.path.exists(labels_folder):
                shutil.move(labels_folder, os.path.join(raw_dir, "Labels"))
                logger.info("Labels moved successfully")
            else:
                logger.info("Labels folder dont exist..")

        except Exception as e:
            logger.error("Error while extracting zip file..")
            raise NetworkSecurityException(e, sys)
        
    
    def download_dataset(self, raw_dir:str):
        try:
            path = kagglehub.dataset_download(self.dataset_name)
            logger.info(f"Download the data from {path}")

            self.extract_images_and_labels(path, raw_dir)
        except Exception as e:
            logger.error("Error while downloading...")
            raise NetworkSecurityException(e, sys)

    def run(self):
        try:
            raw_dir = self.create_raw_dir()
            self.download_dataset(raw_dir)

        except Exception as e:
            logger.error("Error in Data ingestion pipeline")
            raise NetworkSecurityException(e, sys)

if __name__ == "__main__":
    data_ingestion = DataIngestion(DATASET_NAME, TARGET_DIR)
    data_ingestion.run()
            