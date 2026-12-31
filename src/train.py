import torch
import torch.nn as nn
from tqdm import tqdm
import shutil
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from dataloader import dataloader
from dataset import AnimalDataset
from model_builder import SimpleCNN, EfficientNetV2S
from transform import transform_img
import os

import yaml
from utils import load_config, load_checkpoint, save_checkpoint, setup_writer
import logging

logging.getLogger(__name__)

config = load_config()

DATA_PATH = config['dataset']['root']
NUM_CLASSES = config['training']['num_classes']
NUM_EPOCHS = config['training']['num_epochs']
NUM_WORKERS = config['training']['num_workers']
BATCH_SIZE = config['training']['batch_size']
LR = config['training']['lr']
checkpoint_path = config['checkpoint']['path']
logs_path = config['logs']['path']

logging.info('Setup all configuration variables')

train_transform = transform_img('train')
val_transform = transform_img('test')
logging.info('Setup transform success')

train_dataset = AnimalDataset(DATA_PATH, 'train', transform=train_transform)
print(len(train_dataset))
valid_dataset = AnimalDataset(DATA_PATH, 'valid', transform=val_transform)
logging.info('Setup dataset success')

train_dataloader = dataloader(train_dataset, 'train')
valid_dataloader = dataloader(valid_dataset, 'valid')
logging.info('Setup dataloader success')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
logging.info(f'Device: {device}')


model = EfficientNetV2S(num_classes=NUM_CLASSES)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

model, optimizer, start_epoch, best_acc = load_checkpoint(model, optimizer, '../new', device)

writer = setup_writer(logs_path)

def train(train_dataloader, valid_dataloader, model, optimizer, start_epoch, best_acc, writer):
    global NUM_EPOCHS
    global device
    
    num_iters = len(train_dataloader)

    logging.info(f'Start training at epoch {start_epoch}')
    for epoch in range(start_epoch, NUM_EPOCHS):

        model.train()
        progress_bar = tqdm(train_dataloader)

        running_train_loss = 0
        running_valid_loss = 0
        
        for iter, (imgs, labels) in enumerate(progress_bar):
            
            imgs = imgs.to(device)
            labels = labels.to(device)

            output = model(imgs)
            loss_value = criterion(output, labels)
            running_train_loss += loss_value.item()

            progress_bar.set_description(f'Epoch {epoch}/{NUM_EPOCHS}. Iter {iter}/{num_iters}. Loss {loss_value:.3f}')

            optimizer.zero_grad()
            loss_value.backward()
            optimizer.step()
        average_train_loss= running_train_loss/len(train_dataloader)
        writer.add_scalar('Train/Loss', average_train_loss, epoch)
            
        model.eval()
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for iter, (imgs, labels) in enumerate(valid_dataloader):
                imgs = imgs.to(device)
                labels = labels.to(device)

                output = model(imgs)
                predictions = torch.argmax(output.cpu(), dim=1)

                loss_value = criterion(output, labels)
                running_valid_loss += loss_value

                all_predictions.extend(predictions)
                all_labels.extend(labels)

        all_labels = [label.item() for label in all_labels]
        all_predictions = [prediction.item() for prediction in all_predictions]
        accuracy = accuracy_score(all_labels, all_predictions)
        print("Epoch {}: Accuracy: {}".format(epoch, accuracy))
        
        writer.add_scalar('Valid/Loss', running_valid_loss/len(valid_dataloader), epoch)
        writer.add_scalar('Accuracy',accuracy, epoch )

        if accuracy > best_acc:
            best_acc = accuracy
            save_checkpoint(model, optimizer, epoch, average_train_loss, best_acc, '../new', best=True)
        save_checkpoint(model, optimizer, epoch, average_train_loss, best_acc, '../new')

        logging.info(f'Complete epoch {epoch}')
    writer.close()
if __name__ == '__main__':
    train(train_dataloader, valid_dataloader, model, optimizer, start_epoch, best_acc, writer)
 

            

