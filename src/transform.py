from torchvision.transforms.v2 import Compose, Resize, RandomResizedCrop, ToImage, Normalize, ToDtype, RandomHorizontalFlip, ColorJitter, RandomRotation
import torch

def transform_img(set_name):
    if set_name == 'train':
        trans = Compose([
                    RandomResizedCrop((224, 224), scale=(0.8, 1.0)),
                    RandomHorizontalFlip(p=0.5),
                    ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
                    RandomRotation(degrees=(0, 40)),
                    ToImage(),
                    ToDtype(torch.float32, scale=True),
                    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
    elif set_name in ['test', 'valid']:
        trans = Compose([
                    Resize((224, 224)),
                    ToImage(),
                    ToDtype(torch.float32, scale=True),
                    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
    else:
        raise ValueError('Invalid set name')
    return trans


if __name__ == '__main__':
    train_transforms = transform_img('train')
    val_test_transforms = transform_img('test')