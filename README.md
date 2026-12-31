# AniVision AI — Animal Image Classification

An end-to-end deep learning pipeline and interactive Flask web application for classifying images across **10 animal species** (Animals-10: *Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel*).

Built with **PyTorch** and **EfficientNetV2-S** transfer learning, the project covers data preprocessing and augmentation, configurable training with checkpointing and TensorBoard tracking, quantitative evaluation, CLI inference, and a modern browser-based prediction dashboard.

---

## Key Features

- **Transfer Learning & Custom Baseline:** Fine-tunes pretrained `EfficientNetV2-S` (`torchvision`) and also includes a 5-block `SimpleCNN` baseline in `src/model_builder.py`.
- **Modular Training Pipeline:** YAML-driven configuration (`configs/config.yaml`), `torchvision.transforms.v2` data augmentation (random resized crop, flip, color jitter, rotation), automatic best/last checkpointing with resume support, and TensorBoard scalar logging.
- **Automated Evaluation:** Evaluates saved checkpoints on the test split and generates summary metric bar charts and confusion matrices (`output/evaluation/`).
- **Interactive Web App (`AniVision AI`):** Flask backend (`app.py`) serving a responsive glassmorphism UI (`templates/index.html`, `static/`) with drag-and-drop image upload, instant preview, top prediction confidence badge, and a real-time Chart.js class probability chart.

---

## Results & Achievements

Fine-tuned **EfficientNetV2-S** (ImageNet pretrained weights, `224×224` input, Adam optimizer, `lr = 0.005`, `batch_size = 32`, 5 epochs, Cross-Entropy loss) on the 10-class animal dataset:

- **Validation:** Reached **82.40%** peak validation accuracy (training loss reduced from `2.052` to `0.287`).
- **Test Set Evaluation** *(500 images — 50 images per class)*:

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **84.80%** *(424 / 500)* |
| **Macro Precision** | **85.81%** |
| **Macro Recall** | **84.80%** |
| **Macro F1-Score** | **84.87%** |

- **Class Highlights:** Strongest performance on *Butterfly* (96.0% F1), *Spider* (93.9% F1), *Chicken* (89.3% F1), and *Squirrel* (88.2% F1). Most remaining misclassifications occur between visually similar quadrupeds (*Cow* / *Horse* / *Sheep* and *Cat* / *Dog*).

| Evaluation Metrics | Confusion Matrix |
| :---: | :---: |
| ![Evaluation Metrics](output/evaluation/metrics_bar.png) | ![Confusion Matrix](output/evaluation/confusion_matrix.png) |

---

## Project Structure

```text
image_classification/
├── app.py                   # Flask web server for real-time image inference
├── configs/
│   └── config.yaml          # Training hyperparameters and directory paths
├── src/
│   ├── dataset.py           # Custom PyTorch Dataset (train / valid / test)
│   ├── dataloader.py        # DataLoader factory
│   ├── transform.py         # Data augmentation and normalization pipelines
│   ├── model_builder.py     # EfficientNetV2S and SimpleCNN architectures
│   ├── train.py             # Training & validation loop with TensorBoard
│   ├── evaluation.py        # Test-set evaluation and plot generation
│   ├── predict.py           # Single-image CLI inference
│   ├── utils.py             # Config, logging, checkpoint, and plotting helpers
│   └── setup_logging.py     # Logging initialization script
├── templates/
│   └── index.html           # AniVision AI web interface
├── static/
│   ├── style.css            # Glassmorphism styling & responsive layout
│   └── script.js            # Drag-and-drop upload & Chart.js visualization
├── output/
│   └── evaluation/          # Saved metrics chart and confusion matrix
└── test/
    └── cow.jpg              # Sample image for quick CLI inference
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install torch torchvision flask pillow pyyaml scikit-learn matplotlib seaborn pandas tqdm tensorboard
```

### 2. Prepare Dataset

Organize the Animals-10 dataset into `train`, `valid`, and `test` splits under `data/` (with one subfolder per class in alphabetical order):

```text
data/
├── train/<class_name>/*.jpg
├── valid/<class_name>/*.jpg
└── test/<class_name>/*.jpg
```

### 3. Train, Evaluate & Predict (CLI)

Scripts in `src/` resolve relative paths from inside `src/`:

```bash
cd src

# Train the model
python train.py

# Evaluate on the test set (saves charts to output/evaluation/)
python evaluation.py

# Run single-image CLI inference on the sample image
python predict.py
```

### 4. Launch the Web Application

Place the trained checkpoint at `output/model/best.pt`, then run from the project root:

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser, upload an animal image (`JPG`, `PNG`, `JPEG`), and view the predicted class along with the 10-class probability distribution.

---

## Tech Stack

- **Deep Learning:** PyTorch, Torchvision (`EfficientNetV2-S`), TensorBoard
- **Data & Evaluation:** scikit-learn, Pandas, Matplotlib, Seaborn, Pillow, PyYAML
- **Web Application:** Flask, HTML5, CSS3, JavaScript, Chart.js
