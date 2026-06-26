# Traffic Sign Detection

A full-stack web app that classifies German traffic signs using a custom CNN (PyTorch) and a Flask web interface. Upload an image of a traffic sign and the app instantly returns the sign type.

---

## Project Structure

```
traffic-sign-detection/
├── app.py                  # Flask web application
├── model.py                # CNN model definition (TrafficCNN)
├── predict.py              # Inference logic and class labels
├── traffic_cnn.pth         # Pre-trained model weights
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Web UI
├── static/
│   └── style.css           # Styles
├── images/                 # Sample test images
├── results/                # Sample prediction screenshots
└── training/               # Model training code and notebooks
    ├── Traffic_Classification.ipynb
    ├── traffic_classification.py
    └── README.md
```

---

## How It Works

1. User uploads a traffic sign image via the web interface
2. Flask saves the image temporarily and passes it to `predict_image()`
3. The image is resized to 32×32, normalized, and fed into `TrafficCNN`
4. The predicted class label is returned and displayed on the page
5. The uploaded file is deleted after prediction

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
python app.py
```

Then open `http://localhost:5000` in your browser.

> The pre-trained weights (`traffic_cnn.pth`) are included — no training required.

---

## Model

`TrafficCNN` is a custom CNN trained on the [GTSRB dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) and classifies **43 traffic sign types**.

Architecture: 3 convolutional blocks (Conv → BatchNorm → ReLU → MaxPool), followed by 3 fully connected layers with Dropout.

See [`training/README.md`](training/README.md) for full training details.

---

## Requirements

- Python 3.x
- Flask
- PyTorch
- torchvision
- Pillow
- numpy
