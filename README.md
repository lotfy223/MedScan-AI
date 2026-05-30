# 🏥 MedScan-AI — Chest X-Ray Disease Classifier

![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red)
![AUC](https://img.shields.io/badge/Mean%20AUC-0.746-green)
![Diseases](https://img.shields.io/badge/Diseases-14-orange)

## 🎯 Project Overview
A deep learning CNN model that analyzes chest X-ray images
and detects **14 different diseases** simultaneously.
Trained on **78,000+ real medical images** from ChestMNIST.

## 📊 Results
| Metric | Score |
|--------|-------|
| Mean AUC | **0.746** |
| Best Disease (Edema) | **0.860** |
| Training Samples | **78,468** |
| Parameters | **391,886** |

## 🦠 Detected Diseases
| Disease | AUC | Status |
|---------|-----|--------|
| Edema | 0.860 | 🟢 Good |
| Cardiomegaly | 0.857 | 🟢 Good |
| Effusion | 0.826 | 🟢 Good |
| Pneumothorax | 0.788 | 🟢 Good |
| Consolidation | 0.772 | 🟢 Good |
| Atelectasis | 0.751 | 🟢 Good |
| Emphysema | 0.748 | 🟡 Fair |
| Hernia | 0.739 | 🟡 Fair |
| Fibrosis | 0.730 | 🟡 Fair |
| Mass | 0.722 | 🟡 Fair |
| Pleural | 0.694 | 🟡 Fair |
| Pneumonia | 0.681 | 🟡 Fair |
| Infiltration | 0.673 | 🟡 Fair |
| Nodule | 0.610 | 🔴 Low |

## 🛠️ Tech Stack
- **PyTorch** — Model building & training
- **MedMNIST** — Medical imaging dataset
- **Gradio** — Interactive web app
- **Matplotlib** — Visualizations
- **Scikit-learn** — Evaluation metrics

## 📁 Project Structure
- notebook.ipynb — Full training code
- chest_cnn.pth — Trained model weights
- app.py — Gradio web app
- results.png — AUC per disease chart
- chest_samples.png — Dataset samples

## 👤 Author
Ahmed Lotfy — Data Analyst & ML Enthusiast
