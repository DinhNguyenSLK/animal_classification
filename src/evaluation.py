import torch
import torch.nn as nn
from tqdm import tqdm
import shutil

from dataloader import dataloader
from dataset import AnimalDataset
from transform import transform_img
import os
import logging
import yaml
from utils import load_config, load_checkpoint, load_model_weights_for_inference, save_plot
from model_builder import SimpleCNN, EfficientNetV2S
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns 

logging.getLogger(__name__)

config = load_config()

DATA_PATH = config['dataset']['root']
NUM_CLASSES = config['training']['num_classes']
NUM_WORKERS = config['training']['num_workers']
BATCH_SIZE = config['training']['batch_size']
LR = config['training']['lr']
checkpoint_path = config['checkpoint']['path']
evaluation_path = config['evaluation']['path']
logging.info('Setup all configuration variables')

test_transform = transform_img('test')
logging.info('Setup test transform success')

test_dataset = AnimalDataset(DATA_PATH, 'test', transform=test_transform)
logging.info('Setup test dataset success')

test_dataloader = dataloader(test_dataset, 'test')

logging.info('Setup test dataloader success')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
logging.info(f'Device: {device}')

model = EfficientNetV2S(NUM_CLASSES)
model = load_model_weights_for_inference(model, os.path.join(checkpoint_path, 'best.pt'), device )

def evaluation(model, test_dataloader, device, evaluation_path):
    all_labels = []
    all_predicts = []
    num_iter = len(test_dataloader)

    progress_bar = tqdm(test_dataloader)
    for imgs, labels in progress_bar:
        
        all_labels.extend(labels)

        imgs = imgs.to(device)
        labels = labels.to(device)
        output = model(imgs)
        predictions = torch.argmax(output.cpu(), dim=1)
        all_predicts.extend(predictions)

    all_labels = [label.item() for label in all_labels]
    all_predicts = [pre.item() for pre in all_predicts]

    save_plot(all_labels, all_predicts, evaluation_path)
    
if __name__ == '__main__':
    evaluation(model, test_dataloader, device, evaluation_path)