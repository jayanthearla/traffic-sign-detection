# Traffic Sign Classification with CNN

A PyTorch-based Convolutional Neural Network (CNN) for classifying German traffic signs using the **GTSRB (German Traffic Sign Recognition Benchmark)** dataset.

---

## Overview

This project trains a custom CNN to recognize **43 classes** of traffic signs from real-world images. The model is trained, validated, and evaluated on the GTSRB dataset, achieving competitive accuracy on the official test set.

---

## Dataset

**GTSRB – German Traffic Sign Recognition Benchmark**

- Source: [Kaggle – meowmeowmeowmeowmeow/gtsrb-german-traffic-sign](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
- **43 traffic sign classes** (e.g., speed limits, stop signs, yield, no entry, etc.)
- Split: 80% training / 20% validation from `Train.csv`; official `Test.csv` for final evaluation

---

## Project Structure

```
Traffic_Classification.ipynb   # Main notebook
traffic_cnn.pth                # Saved model weights (generated after training)
gtsrb/                         # Dataset directory
├── Train.csv
├── Test.csv
└── Test/                      # Test images
```

---

## Model Architecture — `TrafficCNN`

A custom CNN with the following structure:

**Convolutional Backbone:**
| Layer | Out Channels | Kernel | Extras |
|-------|-------------|--------|--------|
| Conv2d | 32 | 3×3 | BatchNorm, ReLU, MaxPool2d |
| Conv2d | 64 | 3×3 | BatchNorm, ReLU, MaxPool2d |
| Conv2d | 128 | 3×3 | BatchNorm, ReLU, MaxPool2d |

**Fully Connected Head:**
| Layer | Size |
|-------|------|
| Flatten | 128×2×2 = 512 |
| Linear → ReLU → Dropout(0.5) | 256 |
| Linear → ReLU → Dropout(0.5) | 128 |
| Linear (output) | 43 classes |

---

## Requirements

```bash
pip install torch torchvision pandas matplotlib Pillow kaggle
```

> **Note:** This notebook was originally developed on Google Colab. GPU acceleration is recommended for faster training.

---

## Setup & Usage

### 1. Download the Dataset

```bash
mkdir -p ~/.kaggle
echo YOUR_KAGGLE_TOKEN > ~/.kaggle/access_token
chmod 600 ~/.kaggle/access_token

pip install kaggle
kaggle datasets download -d meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
unzip -q gtsrb-german-traffic-sign.zip -d gtsrb
```

### 2. Train the Model

Run all cells in `Traffic_Classification.ipynb`. Training is set to **5 epochs** with:

- **Optimizer:** Adam (lr=0.001)
- **Loss:** CrossEntropyLoss
- **Batch size:** 64
- **Input size:** 32×32 RGB, normalized to `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`

Training and validation accuracy/loss are plotted after training.

### 3. Evaluate on Test Set

The model is evaluated on the official GTSRB test split and prints the final test accuracy.

### 4. Save / Load Model

```python
# Save
torch.save(model.state_dict(), "traffic_cnn.pth")

# Load
model = TrafficCNN().to(device)
model.load_state_dict(torch.load("traffic_cnn.pth", map_location=device))
model.eval()
```

### 5. Predict on a Single Image

```python
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        predicted = torch.argmax(output, dim=1).item()
    return predicted

prediction = predict_image("path/to/image.png")
print("Traffic Sign:", classes[prediction])
```

---

## Traffic Sign Classes (43 Total)

| ID    | Sign                                              |
| ----- | ------------------------------------------------- |
| 0     | Speed limit (20km/h)                              |
| 1     | Speed limit (30km/h)                              |
| 2     | Speed limit (50km/h)                              |
| 3     | Speed limit (60km/h)                              |
| 4     | Speed limit (70km/h)                              |
| 5     | Speed limit (80km/h)                              |
| 6     | End of speed limit (80km/h)                       |
| 7     | Speed limit (100km/h)                             |
| 8     | Speed limit (120km/h)                             |
| 9     | No passing                                        |
| 10    | No passing vehicles over 3.5 tons                 |
| 11    | Right-of-way at intersection                      |
| 12    | Priority road                                     |
| 13    | Yield                                             |
| 14    | Stop                                              |
| 15    | No vehicles                                       |
| 16    | Vehicles over 3.5 tons prohibited                 |
| 17    | No entry                                          |
| 18    | General caution                                   |
| 19–42 | Curve warnings, road work, pedestrians, and more… |

---

## Results

After 5 epochs of training, the model generates:

- **Training vs Validation Accuracy** plot
- **Training vs Validation Loss** plot
- **Official Test Accuracy** printed to console

---

## License

This project uses the GTSRB dataset, which is publicly available for research purposes. See the [Kaggle dataset page](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) for license details.
