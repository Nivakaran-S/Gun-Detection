import os 
import kagglehub
import shutil
from config.data_ingestion_config import *
from src.exception.custom_exception import GunDetectionException
from src.logging.logger import logging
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
                logging.info(f"Raw directory created at {raw_dir}")
            except Exception as e:
                logging.error("Error while creating directory..")
                raise GunDetectionException(e, sys)
        return raw_dir

    def find_folder(self, source_dir:str, name:str):
        """
        Locate a folder by name under source_dir, ignoring case.
        Returns the full path, or None when it is not present.
        """
        for entry in os.listdir(source_dir):
            if entry.lower() == name.lower() and os.path.isdir(os.path.join(source_dir, entry)):
                return os.path.join(source_dir, entry)
        return None

    def extract_images_and_labels(self, path:str, raw_dir:str):
        try:
            # kagglehub returns an already extracted directory, but keep the
            # zip branch so a raw archive path also works.
            if path.endswith(".zip"):
                logging.info("Extracting zip file")
                extract_dir = os.path.join(raw_dir, "_extracted")

                with zipfile.ZipFile(path, 'r') as zip_ref:
                    zip_ref.extractall(extract_dir)
                source_dir = extract_dir
            else:
                source_dir = path

            for folder in ("Images", "Labels"):
                found = self.find_folder(source_dir, folder)

                if found:
                    destination = os.path.join(raw_dir, folder)
                    shutil.copytree(found, destination, dirs_exist_ok=True)
                    logging.info(f"{folder} copied successfully to {destination}")
                else:
                    logging.error(f"{folder} folder dont exist in {source_dir}..")
                    raise FileNotFoundError(f"{folder} folder not found in {source_dir}")

        except Exception as e:
            logging.error("Error while extracting the dataset..")
            raise GunDetectionException(e, sys)


    def download_dataset(self, raw_dir:str):
        try:
            path = kagglehub.dataset_download(self.dataset_name)
            logging.info(f"Download the data from {path}")

            self.extract_images_and_labels(path, raw_dir)
        except Exception as e:
            logging.error("Error while downloading...")
            raise GunDetectionException(e, sys)

    def run(self):
        try:
            raw_dir = self.create_raw_dir()
            self.download_dataset(raw_dir)

        except Exception as e:
            logging.error("Error in Data ingestion pipeline")
            raise GunDetectionException(e, sys)

if __name__ == "__main__":
    data_ingestion = DataIngestion(DATASET_NAME, TARGET_DIR)
    data_ingestion.run()
            