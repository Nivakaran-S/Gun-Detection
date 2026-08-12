import torch
from torch.optim import Adam
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm
from src.logging.logger import logging
from src.exception.custom_exception import GunDetectionException
import sys 

class FasterRCNNModel:
    def __init__(self, num_classes, device):
        self.num_classes = num_classes
        self.device = device
        self.optimizer = None
        self.model = self.create_model().to(self.device)
        logging.info("FasterRCNN Model Architectre initialized")
    
    def create_model(self):
        try:
            model = fasterrcnn_resnet50_fpn(pretrained=True)
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)
            return model
        except Exception as e:
            logging.error(f"Error while creating the model: {e}")
            raise GunDetectionException(e, sys)

    def compile(self, lr=1e-4):
        try:
            self.optimizer = Adam(self.model.parameters(), lr=lr)
            logging.info(f"Model compiled with Adam optimizer and learning rate {lr}")
        except Exception as e:
            logging.error(f"Error while compiling the model: {e}")
            raise GunDetectionException(e, sys)

    def train(self, train_loader, num_epochs=10):
        try:
            self.model.train()
            for epoch in range(1, num_epochs+1):
                total_loss=0
                logging.info(f"Starting epoch {epoch + 1}/{num_epochs}")
                for images, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}"):
                    images = list(image.to(self.device) for image in images)
                    targets = [{key: val.to(self.device) for key, val in target.items()} for target in targets]

                    loss_dict = self.model(images, targets)
                    loss = sum(loss for loss in loss_dict.values())

                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                    total_loss += loss.item()

                logging.info(f"Epoch {epoch} completed with total loss: {total_loss:.4f}")
        except Exception as e:
            logging.error(f"Error during training: {e}")
            raise GunDetectionException(e, sys)