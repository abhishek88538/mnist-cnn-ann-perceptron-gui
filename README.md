# MNIST Handwritten Digit Classifier (Perceptron, ANN & CNN)

An interactive Streamlit web GUI to draw or upload handwritten digits (`0–9`) and compare predictions side-by-side across three Keras models trained on MNIST in `CNN .ipynb`:

- **Perceptron** (`perceptron.keras`) — single-layer softmax classifier (~90.9% validation accuracy after 5 epochs)
- **ANN** (`ann.keras`) — 2-hidden-layer dense network (`128 -> 64 -> 10`, ~97.8% validation accuracy after 5 epochs)
- **CNN** (`cnn.keras`) — convolutional network with `Conv2D`, `MaxPooling2D`, `Dropout(0.5)`, and `Dense` layers (~99.1% validation accuracy after 5 epochs)

## Features

- **Draw digit**: Built-in 280×280 HTML5 drawing canvas (`st.components.v2`) with adjustable brush thickness and clear button.
- **Upload image**: Upload `.png`, `.jpg`, `.jpeg`, or `.webp` digit images with optional color inversion for dark-on-light images.
- **MNIST preprocessing**: Automatically crops, centers into a 20×20 box inside a 28×28 frame, normalizes pixels to `[0, 1]`, and shows the exact `28×28` input preview.
- **Model comparison**: Side-by-side predicted digits, confidence percentages, and a `0–9` class probability bar chart.

## Project Structure

- `app.py` — Streamlit GUI application
- `CNN .ipynb` — Jupyter notebook used to train and evaluate the three models
- `perceptron.keras`, `ann.keras`, `cnn.keras` — Saved Keras models
- `requirements.txt` — Python dependencies

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Click **Create app** -> **Deploy a public app from GitHub**.
3. Select repository **`abhishek88538/mnist-cnn-ann-perceptron-gui`**, branch **`main`**, and main file path **`app.py`**.
4. Click **Deploy**.

