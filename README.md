# MNIST Handwritten Digit Classifier (Perceptron, ANN & CNN)

A deep learning and computer vision web application built with **Streamlit** and **TensorFlow/Keras** for handwritten digit recognition (`0–9`). The app lets you draw digits on an interactive canvas or upload images and compare real-time predictions side-by-side across three trained neural network architectures: **Perceptron**, **ANN**, and **CNN**.

---

## 🌟 Features

- **✏️ Interactive Drawing Canvas**: Built-in `280×280` HTML5 drawing pad (`st.components.v2`) with adjustable brush thickness and one-click clear.
- **🖼️ Image Upload & Auto-Inversion**: Upload `.png`, `.jpg`, `.jpeg`, or `.webp` digit images with optional color inversion for dark-on-light handwriting.
- **🔍 MNIST-Style Preprocessing & Preview**: Automatically crops, centers into a `20×20` box inside a `28×28` frame, normalizes pixels to `[0, 1]`, and previews the exact `28×28` input fed to the models.
- **⚡ Side-by-Side Model Comparison**: Toggle any combination of **Perceptron**, **ANN**, and **CNN** to compare predicted digits and confidence percentages simultaneously.
- **📊 Class Probability Visualizer**: Interactive bar chart displaying predicted confidence across all 10 digits (`0–9`).

---

## 📊 Dataset & Model Performance

- **Dataset:** MNIST Handwritten Digits (`28×28` grayscale images, 10 classes: `0–9`)
- **Training Samples:** 60,000 images (`mnist_train.csv`, 785 columns: `label` + 784 pixels)
- **Training Setup:** 5 epochs, batch size 32, `categorical_crossentropy` loss

| Model | Architecture | Optimizer | Test Accuracy | Saved Artifact |
| --- | --- | --- | --- | --- |
| **Perceptron** | `Flatten(28, 28)` → `Dense(10, softmax)` | `sgd` | **90.92%** | `perceptron.keras` |
| **ANN** | `Flatten(28, 28)` → `Dense(128, relu)` → `Dense(64, relu)` → `Dense(10, softmax)` | `adam` | **97.81%** | `ann.keras` |
| **CNN** | `Conv2D(32, 3×3)` → `MaxPool` → `Conv2D(64, 3×3)` → `MaxPool` → `Flatten` → `Dense(128)` → `Dropout(0.5)` → `Dense(10, softmax)` | `adam` | **99.09%** | `cnn.keras` |

---

## 🛠️ Tech Stack & Dependencies

- **Web GUI:** Python 3.x, Streamlit (`st.components.v2` custom drawing canvas)
- **Deep Learning:** TensorFlow / Keras (`perceptron.keras`, `ann.keras`, `cnn.keras`)
- **Data & Image Processing:** `numpy`, `pandas`, `pillow` (`PIL`)
- **Training & Experimentation:** Jupyter Notebook (`CNN .ipynb`), `matplotlib`, `seaborn`, `scikit-learn`

---

## 🚀 How to Run the Web Application

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/abhishek88538/mnist-cnn-ann-perceptron-gui.git
   cd mnist-cnn-ann-perceptron-gui
   ```

2. **Install Dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

3. **Train the Models (Optional - Pre-trained `.keras` models provided):**
   Open and run `CNN .ipynb` if you want to retrain `perceptron.keras`, `ann.keras`, and `cnn.keras`.

4. **Start the Web Application:**
   ```bash
   python -m streamlit run app.py
   ```

5. **Open in Browser:**
   Navigate to [http://localhost:8501](http://localhost:8501) in your web browser.

---

## ☁️ Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Select repository **`abhishek88538/mnist-cnn-ann-perceptron-gui`**, branch **`main`**, and main file path **`app.py`**.
4. Click **Deploy**.

---

## 📜 License

Distributed under the MIT License.
