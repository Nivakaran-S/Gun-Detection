import os 
import torch
from torch.utils.data import DataLoader, random_split
from torch import optim
from src.components.model_architecture import FasterRCNNModel
from src.components.data_preprocessing import GunDataset
from torch.utils.tensorboard import SummaryWriter
import time
from src.logging.logger import logging
from src.exception.custom_exception import GunDetectionException
import sys

model_save_path = "artifacts/models/"
os.makedirs(model_save_path, exist_ok=True)

class ModelTraining:
    def __init__(self, model_class, num_classes, learning_rate, epochs, dataset_path, device):
        self.model_class = model_class
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.dataset_path = dataset_path
        self.device = device

        timestamp = time.strftime("%Y%m%d-%H%M%S")
        self.log_dir = f"tensorboard_logs/{timestamp}"
        os.makedirs(self.log_dir, exist_ok=True)

        self.writer = SummaryWriter(log_dir=self.log_dir)

        logging.info("ModelTraining class initialized.")

        try:
            self.model = self.model_class(self.num_classes, self.device).model
            self.model.to(self.device)
            logging.info("Model moved to device")

            self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
            logging.info(f"Optimizer initialized with learning rate {self.learning_rate}")
        except Exception as e:
            logging.error(f"Error during ModelTraining initialization: {e}")
            raise GunDetectionException(e, sys)

    def collate_fn(self, batch):
        return tuple(zip(*batch))

    def split_dataset(self):
        try: 
            dataset = GunDataset(self.dataset_path, self.device)
            dataset = torch.utils.data.Subset(dataset, range(len(dataset)))  # Ensure dataset is a Subset for random_split
            train_size = int(0.8 * len(dataset))
            val_size = len(dataset) - train_size
            train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

            train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=self.collate_fn, num_workers=0)
            val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=self.collate_fn, num_workers=0)

            logging.info(f"Dataset split into train ({train_size}) and validation ({val_size})") 
            return train_loader, val_loader
        
        except Exception as e:
            logging.error(f"Error while splitting dataset: {e}")
            raise GunDetectionException(e, sys)

    def train(self):
        try:
            train_loader, val_loader = self.split_dataset()

            for epoch in range(self.epochs):
                logging.info(f"Starting epoch {epoch + 1}/{self.epochs}")
                self.model.train()

                for i, (images, targets) in enumerate(train_loader):
                    self.optimizer.zero_grad()
                    losses = self.model(images, targets)

                    if isinstance(losses, dict):
                        total_loss = 0
                        for key, value in losses.items():
                            if isinstance(value, torch.Tensor):
                                total_loss += value

                        if total_loss == 0:
                            logging.error("Total loss is zero, skipping backward pass.")
                            raise ValueError("Total loss is zero, cannot perform backward pass.")

                        self.writer.add_scalar('Loss/train', total_loss.item(), epoch * len(train_loader) + i)

                    else:
                        total_loss=losses[0]
                        self.writer.add_scaler("Loss/train", total_loss.item(), epoch*len(train_loader)+ i)

                    total_loss.backward()
                    self.optimizer.step()

                self.writer.flush()

                self.model.eval()
                with torch.no_grad():
                    for images, targets in val_loader:
                        val_losses = self.model(images, targets)
                        logging.info(type(val_losses))
                        logging.info(f"Validation losses: {val_losses}")

                model_path  = os.path.join(model_save_path, "fasterrcnn.pth")
                torch.save(self.model.state_dict(), model_path)
                logging.info(f"Model saved at {model_path}")


        except Exception as e:
            logging.error(f"Error during training: {e}")
            raise GunDetectionException(e, sys)

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    training = ModelTraining(
        model_class=FasterRCNNModel,
        num_classes=2,  # 1 class (gun) + background
        learning_rate=1e-4,
        dataset_path="artifacts/raw",
        device=device,
        epochs=1)
    
    training.train()