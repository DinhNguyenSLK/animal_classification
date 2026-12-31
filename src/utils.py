import yaml
import logging
import os
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import torch
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
# Setup logging
def setup_logging(log_path='../logging.log'):
    if not os.path.exists(log_path):
        Path(log_path).touch()

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    log_format = "%(asctime)s - %(module)s - %(levelname)s - %(message)s"
    logging.basicConfig(
            level=logging.INFO,
            format = log_format,
            handlers= [
                logging.FileHandler(log_path, 'a', encoding='utf-8')       
            ]
    )
    logging.info('---------- NEW LOGGING SESSION -----------')

# Load file config
def load_config(config_path='../configs/config.yaml'):
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f) 
        logging.info(f'Configuration Loaded ')
        return config
    except FileNotFoundError:
        logging.error(f'File {config_path} not found!')
        raise
    except Exception as e:
        logging.error(f'Error: {e}')
        raise 

def setup_writer(folder_path):
    try:
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            logging.info(f'Create SummaryWriter folder {folder_path}')
        writer = SummaryWriter(folder_path)
        logging.info('Initialize writer')
        return writer
    except Exception as e:
        logging.error(f'Error when setup writer {e}')
        raise

def save_checkpoint(model, optimizer, epoch, loss, best_acc, checkpoint_path, best=False):
    
    if not os.path.exists(checkpoint_path):
        logging.info(f'Create new folder in {checkpoint_path} to save checkpoint')
        os.makedirs(checkpoint_path, exist_ok=True)
    
    try:
        # Save last epoch
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'loss': loss,
            'best_acc': best_acc
        }
        if best:   
            file_name = 'best.pt' 
        else: 
            file_name = 'last.pt'
        
        torch.save(checkpoint, f'{checkpoint_path}/{file_name}')
        logging.info(f'Save {file_name} checkpoint at epoch: {epoch}')
    except Exception as e:
        logging.error(f'Error: {e}')
        raise



def load_checkpoint(model, optimizer, checkpoint_path, device, file_name='last.pt'):
    file_path = os.path.join(checkpoint_path, file_name)
    if not os.path.exists(file_path):
        logging.warning(f'Không tìm thấy checkpoint tại {file_path}, Bắt đầu train từ đầu')
        start_epochs = 0
        best_acc = 0
        return model, optimizer, start_epochs, best_acc
    try:
        checkpoint = torch.load(file_path, map_location=device)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epochs = checkpoint['epoch'] + 1
        loss_value = checkpoint.get('loss', -1)
        best_acc= checkpoint.get('best_acc', 0)
        logging.info(f'Đã tải checkpoint từ {file_path}. Bắt đầu train từ epoch {start_epochs} với loss cũ {loss_value:.4f}')

        return model, optimizer, start_epochs, best_acc

    except Exception as e:
        logging.error(f"Lỗi khi tải checkpoint: {e}. Bắt đầu train từ đầu.", exc_info=True)
        return model, optimizer, 0, 0


def load_model_weights_for_inference(model, weights_path, device):

    if not os.path.exists(weights_path):
        logging.error(f'Not found model weights at {weights_path}')
        raise FileNotFoundError(f'{weights_path} not found')
    try:
        checkpoint = torch.load(weights_path, map_location=device)
        if 'model_state_dict' not in checkpoint:
            raise KeyError("Checkpoint missing 'model_state_dict'")
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        return model
    except Exception as e:

        logging.error(f'Error when load model weights at {weights_path}')
        raise e

def save_plot(all_labels, all_predicts, evaluation_path):
    if not os.path.exists(evaluation_path):
        os.makedirs(evaluation_path)
    try:
        accurancy = accuracy_score(all_labels, all_predicts)
        precision = precision_score(all_labels, all_predicts, average='macro')
        recall = recall_score(all_labels, all_predicts, average='macro')
        f1 = f1_score(all_labels, all_predicts, average='macro')
        score = pd.DataFrame({
                            'acc': [accurancy],
                            'pre': [precision],
                            're': [recall],
                            'f1': [f1]
                            })
        logging.info(f'Acc: {accurancy}, precision: {precision}')
        metrics = score.iloc[0]
        plt.figure(figsize=(6,4))
        metrics.plot(kind='bar', color=['skyblue','orange','green','red'])
        plt.ylim(0,1)
        plt.title("Evaluation Metrics")
        plt.ylabel("Score")
        plt.xticks(rotation=0)
        plt.tight_layout()

        # Lưu ảnh
        plt.savefig(os.path.join(evaluation_path, "metrics_bar.png"), dpi=300)
        plt.close()

        cm = confusion_matrix(all_labels, all_predicts)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap="Blues")

        
        plt.savefig(os.path.join(evaluation_path, "confusion_matrix.png"), dpi=300)
        plt.close()
    except Exception as e:
        logging.error(f'Error {e}')
        raise e