<div align="center">

# ✍️🔢 Digit Recognizer

### 🧠 A neural network built from scratch in NumPy that recognises the digits you draw

*Draw ✏️ → Preprocess 🧹 → Predict 🎯*

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-From_Scratch-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Drawing_Canvas-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Dataset](https://img.shields.io/badge/Dataset-MNIST-orange?style=for-the-badge)](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)

[🧠 Network](#-the-neural-network) •
[📥 Dataset](#-dataset) •
[🚀 How to Run](#-how-to-run) •
[🧮 The Math](#-the-math) •
[🗺️ Roadmap](#️-roadmap)

</div>

---

## 📖 About

This project trains a **two-layer neural network from scratch**, using only NumPy for the maths (no TensorFlow, no PyTorch), on the classic **MNIST** handwritten-digit dataset. It then lets you **draw a digit with your mouse** in an OpenCV window and tells you what the network thinks it is, along with a confidence score.

It has two parts:

| Script | Role |
|---|---|
| 🏋️ `digit_recognition.py` | Loads MNIST, trains the network with gradient descent, and saves the weights to `mnist_model.npz` |
| 🎨 `test.py` | Opens a drawing canvas, cleans up your drawing so it looks like MNIST, and predicts the digit using the saved weights |

---

## 🧠 The Neural Network

The network is small: **784 → 10 → 10**.

```mermaid
flowchart LR
    subgraph IN["📥 Input layer<br/>784 neurons"]
        direction TB
        I1(("x₁"))
        I2(("x₂"))
        I3(("x₃"))
        I4(("⋮"))
        I5(("x₇₈₄"))
    end

    subgraph HID["🟦 Hidden layer<br/>10 neurons · ReLU"]
        direction TB
        H1(("a₀"))
        H2(("a₁"))
        H3(("⋮"))
        H4(("a₉"))
    end

    subgraph OUT["🟩 Output layer<br/>10 neurons · Softmax"]
        direction TB
        O0(("0"))
        O1(("1"))
        O2(("⋮"))
        O9(("9"))
    end

    IN -->|"W1 (10×784) + b1"| HID
    HID -->|"W2 (10×10) + b2"| OUT
    OUT --> P["🎯 argmax → predicted digit<br/>max → confidence"]
```

| Layer | Size | What it does |
|---|---|---|
| 📥 **Input** | 784 | A 28×28 greyscale image flattened into 784 pixel values (scaled to 0–1) |
| 🟦 **Hidden** | 10 | Learns simple stroke and shape features. Uses the **ReLU** activation. |
| 🟩 **Output** | 10 | One neuron per digit (0–9). **Softmax** turns the scores into probabilities that add up to 1. |

**Total trainable parameters:** 784×10 + 10 + 10×10 + 10 = **7,960**.

### 🔄 The full pipeline

```mermaid
flowchart TB
    subgraph TRAIN["🏋️ Training: digit_recognition.py"]
        direction LR
        T1[("📄 mnist_train.csv<br/>60,000 images")] --> T2["🔀 Shuffle +<br/>1,000 dev / rest train"]
        T2 --> T3["➗ Scale pixels<br/>÷ 255"]
        T3 --> T4["🔁 Gradient descent<br/>2000 iterations · α=0.10"]
        T4 --> T5[("💾 mnist_model.npz<br/>W1 b1 W2 b2")]
    end

    subgraph PREDICT["🎨 Prediction: test.py"]
        direction LR
        P1["🖱️ Draw on<br/>500×500 canvas"] --> P2["🧹 Preprocess<br/>invert · blur · crop<br/>20×20 · centre in 28×28"]
        P2 --> P3["🧠 Forward pass<br/>with saved weights"]
        P3 --> P4["🔢 Digit + confidence"]
    end

    T5 -.->|loaded by| P3
```

---

## 📥 Dataset

This project uses **MNIST**: 70,000 greyscale images of handwritten digits, each 28×28 pixels. The training script expects the **CSV version**, where each row is one image:

```
label, pixel1, pixel2, ..., pixel784
```

- 📦 **Download (CSV format):** [MNIST in CSV on Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv). You need a free Kaggle account. Get `mnist_train.csv`.
- 🌐 Original source: [Yann LeCun's MNIST page](http://yann.lecun.com/exdb/mnist/)

> 💡 You **don't need the dataset** just to try the drawing app. A trained `mnist_model.npz` is included, so you can jump straight to [step 3](#-how-to-run).

---

## 🚀 How to Run

### 📋 Prerequisites

- 🐍 Python 3.8+
- 🖥️ A desktop with a display and a mouse (the canvas is an OpenCV window)

### 📦 1. Install

```bash
git clone https://github.com/paritosh264/<your-repo-name>.git
cd <your-repo-name>

pip install numpy pandas matplotlib opencv-python scipy
```

### 🏋️ 2. Train the model *(optional: a trained model is included)*

1. Download `mnist_train.csv` and put it in the project folder.
2. Open `digit_recognition.py` and change the path on the line that loads the data so it points to your file:

   ```python
   data = pd.read_csv("mnist_train.csv")
   ```

3. Run it:

   ```bash
   python digit_recognition.py
   ```

   It prints the accuracy every 10 iterations, saves `mnist_model.npz`, and then shows one sample digit with its prediction.

### 🎨 3. Draw and predict

1. In `test.py`, make sure the model path points to your `mnist_model.npz`:

   ```python
   data = np.load("mnist_model.npz")
   ```

2. Run it:

   ```bash
   python test.py
   ```

3. Draw a digit with your mouse in the **"Draw Digit"** window.

### ⌨️ Controls

| Key / Action | What it does |
|---|---|
| 🖱️ **Left-click and drag** | Draw |
| **`S`** | **S**ubmit your drawing for prediction |
| **`C`** | **C**lear the canvas |
| **`Esc`** | Quit |

After you press `S`, the terminal prints the prediction and confidence (for example, `Prediction: 7 | Confidence: 0.93`). A second window, **"MNIST Input"**, shows the 28×28 image the network actually saw. If confidence is below **0.6**, it prints `Not confident` instead.

---

## 🧮 The Math

<details>
<summary><b>➡️ Forward propagation</b></summary>

<br>

```
Z1 = W1 · X + b1          (10 × m)
A1 = ReLU(Z1)             = max(0, Z1)
Z2 = W2 · A1 + b2         (10 × m)
A2 = softmax(Z2)          = e^Z2 / Σ e^Z2
```

The predicted digit is `argmax(A2)`, and the confidence is `max(A2)`.

</details>

<details>
<summary><b>⬅️ Backward propagation (gradients)</b></summary>

<br>

```
dZ2 = A2 − one_hot(Y)
dW2 = (1/m) · dZ2 · A1ᵀ
db2 = (1/m) · Σ dZ2
dZ1 = W2ᵀ · dZ2 ⊙ ReLU'(Z1)      (ReLU' is 1 where Z1 > 0, else 0)
dW1 = (1/m) · dZ1 · Xᵀ
db1 = (1/m) · Σ dZ1
```

</details>

<details>
<summary><b>🔧 Gradient descent update</b></summary>

<br>

```
W = W − α · dW        (α = 0.10 learning rate)
b = b − α · db
```

Repeated for **2000 iterations**, with accuracy printed every 10.

</details>

<details>
<summary><b>🧹 How your drawing is converted to MNIST format</b></summary>

<br>

MNIST digits are white on black, small, and centred. Your drawing is black on white, large, and anywhere on the canvas. `preprocess()` in `test.py` fixes that:

1. 🔄 **Invert** the colours (black on white → white on black)
2. 🌫️ **Gaussian blur** to smooth the strokes, like real handwriting scans
3. ✂️ **Crop** tightly around the digit
4. 📏 **Resize** to fit 20×20 while keeping the aspect ratio
5. 🎯 **Centre** it in a 28×28 image using the **centre of mass** (how MNIST was made)
6. ➗ **Normalise** to 0–1 and flatten to 784 values

</details>

---

## 🗂️ Project Structure

```
digit-recognizer/
├── 🏋️ digit_recognition.py   # Load MNIST, train the network, save the weights
├── 🎨 test.py                # Drawing canvas + live prediction
├── 💾 mnist_model.npz        # Trained weights: W1, b1, W2, b2
└── 📄 README.md
```

---

## 💡 Tips for Better Predictions

- ✏️ Draw **one digit, big and clear**, in the middle of the canvas
- 🔢 Draw digits the way people usually write them. MNIST has no unusual styles, so a **7 with a crossbar** or a **1 with a flag and base** may confuse it.
- 🧽 Press `C` to clear before each new digit. The predicted number is written onto the canvas, and it will be part of the next drawing if you don't.
- 📈 The network is tiny (10 hidden neurons), so it's right on most clean digits but not all. Try more hidden neurons for higher accuracy.

---

## 🛠️ Tech Stack

| Purpose | Library |
|---|---|
| 🧮 Neural network maths | [NumPy](https://numpy.org/) |
| 📊 Loading the CSV | [pandas](https://pandas.pydata.org/) |
| 📈 Showing sample digits | [Matplotlib](https://matplotlib.org/) |
| 🎨 Drawing canvas and image processing | [OpenCV](https://opencv.org/) · [SciPy](https://scipy.org/) |

---

## 🗺️ Roadmap

- [ ] 🧱 Add more hidden layers and neurons
- [ ] 📊 Report accuracy on the held-out dev set and the official MNIST test set
- [ ] 📉 Plot the loss and accuracy curves
- [ ] 🧊 Use a numerically stable softmax in training (as `test.py` already does)
- [ ] 🌐 Turn the canvas into a web app (Flask or Streamlit)
- [ ] 🧪 Convolutional network (CNN) for higher accuracy
- [ ] 📦 `requirements.txt` and relative paths instead of hardcoded ones

---

## 🙏 Acknowledgements

- 🔢 [MNIST database](http://yann.lecun.com/exdb/mnist/) by Yann LeCun, Corinna Cortes and Christopher Burges
- 📚 The from-scratch two-layer network approach follows the well-known NumPy MNIST tutorial style

---

<div align="center">

### 👨‍💻 Made by [Kumar Paritosh](https://github.com/paritosh264)

⭐ **If you liked this, give it a star!** ⭐

</div>
