# Deep Learning Practical Exam — Set C
## Video Explanation -https://drive.google.com/file/d/19XeBsUkJBFjFAQeEt74UHJqTpogOr7f6/view?usp=sharing
Five standalone Deep Learning mini-projects built for the Red & White Skill Education "Deep Learning Set C" practical exam: **ANN**, **OpenCV**, **CNN vs ANN**, **GRU time-series forecasting**, and **Hugging Face Transformers**.

---

## 📋 Project Overview

| Step | Topic | What it does |
|------|-------|---------------|
| 1 | **ANN** | Multi-class tabular classification — predicts wine cultivar from chemical analysis |
| 2 | **OpenCV** | Colour spaces, morphology, edge detection, Haar-cascade face detection |
| 3 | **CNN** | Handwritten digit recognition, benchmarked against a plain ANN baseline |
| 4 | **RNN (GRU)** | Univariate time-series forecasting of daily minimum temperature |
| 5 | **Transformers** | Fill-mask, question answering, and text generation using pre-trained pipelines |
| 6 | **Comparison & Reflection** | Summary table + written reflection across all five tasks |

---

## 📁 Datasets & Links

| Step | Dataset | Source |
|------|---------|--------|
| 1 | Wine Recognition Dataset (178 rows, 13 features, 3 classes) | `sklearn.datasets.load_wine()` / [UCI](https://archive.ics.uci.edu/dataset/109/wine) |
| 2 | 5 images (2 own + 3 from scikit-image) | `img_lena.jpg`, `img_messi.jpg`, `skimage.data.astronaut()/coffee()/chelsea()` |
| 3 | MNIST Handwritten Digits (20,000 train / 4,000 test slice) | [github.com/phoebetronic/mnist](https://github.com/phoebetronic/mnist) *(CSV mirror of the same dataset `tensorflow.keras.datasets.mnist` serves)* |
| 4 | Daily Minimum Temperatures, Melbourne 1981–1990 (3,650 days) | [raw.githubusercontent.com/jbrownlee/Datasets](https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv) |
| 5 | 5 original India-related paragraphs (ISRO, Taj Mahal, Indian Railways, UPI, Mumbai) | Hand-written + Hugging Face models `distilbert-base-uncased`, `distilbert-base-cased-distilled-squad`, `distilgpt2` |

> **⚠️ Network note:** This notebook was built/executed in a sandboxed environment that blocks `storage.googleapis.com` (Keras' default MNIST download) and `huggingface.co` (Transformers model downloads). Step 3 therefore loads the *identical* MNIST dataset from a public GitHub CSV mirror. Step 5 attempts the real Hugging Face pipelines first and only falls back to clearly `(OFFLINE MOCK)`-tagged placeholder output if that download fails, so the notebook still runs end-to-end. **On any machine with normal internet access, both steps transparently use the original/real sources — no code changes needed.**

---

## 🚀 How to Run

```bash
git clone https://github.com/<your-username>/deep-learning-practical-exam-set-c.git
cd deep-learning-practical-exam-set-c
pip install -r requirements.txt
jupyter notebook DeepLearning_Practical_Exam_SetC.ipynb
```

Then **Run All Cells**. The notebook is fully self-contained — it loads/downloads its own data, trains and evaluates every model, saves the `.h5` files, and writes every plot into `outputs/`.

---

## 📊 Results Summary

| Step / Topic | Task Type | Dataset Used | Key Metric | Result Achieved |
|---|---|---|---|---|
| ANN | Multi-class Classification | Wine Recognition (178 rows, 13 features) | Accuracy | **97.2%** |
| OpenCV | Preprocessing & Detection | 5 images (own + scikit-image) | Faces detected | **3 / 5** images |
| CNN | Classification | MNIST (20,000 train / 4,000 test) | Accuracy | CNN **97.3%** vs ANN **95.1%** |
| RNN (GRU) | Time-series Regression | Melbourne daily min. temps (3,650 days) | RMSE (°C) | GRU **2.37°C** vs naive baseline **2.49°C** |
| Transformer | Inference (3 pipelines) | 5 paragraphs + 10 Q + 5 masks + 3 prompts | Accuracy (manual) |

Full classification reports, confusion matrices, training curves, and written reflections for every step are inside the notebook.

---

## 🗂 Repository Contents

```
DeepLearning_Practical_Exam_SetC.ipynb   # fully executed notebook — all 5 steps + Step 6
ann_wine_model.h5                        # saved Step 1 ANN
cnn_mnist_model.h5                       # saved Step 3 CNN
rnn_temperature_model.h5                 # saved Step 4 GRU
outputs/                                 # OpenCV images, training curves, confusion matrices, CSVs
summary_report.md                        # ~500-word written summary
requirements.txt                         # Python dependencies
README.md                                # this file
```



---

**"Quality is our Motto."** — Red & White Skill Education, Deep Learning Practical Exam (Set C)
