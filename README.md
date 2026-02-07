# Speech Emotion Recognition using CNN

This repository contains the submission for the AI Club Recruitment Task (Round 2). The project implements a Convolutional Neural Network (CNN) to classify speech audio into 8 emotions (Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised) using the RAVDESS dataset.

## 👤 Author Details
* **Name:** Akshey Tiwari
* **ID:** 2025B3PS1003P

## 📊 Model Performance
* **Final Test Accuracy:** ~74.4%
* **Pitch Bias Analysis:**
    * **Male Speaker Accuracy:** 73.40%
    * **Female Speaker Accuracy:** 75.42%
    * **Observation:** The model is balanced, showing no significant bias towards either gender (difference < 5%).

## 🧠 Training Details
The model processes raw audio by converting it into **Log-Mel Spectrograms**, treating the task as an image classification problem.

### Key Settings
* **Architecture:** 2D CNN with 3 Convolutional Blocks (Conv2D -> BatchNorm -> MaxPool -> Dropout).
* **Optimizer:** Adam
* **Loss Function:** Categorical Crossentropy
* **Epochs:** 30
* **Batch Size:** 32

### Data Augmentation & Preprocessing
To prevent overfitting and handle the small dataset size, the following techniques were applied:
1.  **Silence Trimming:** Removed dead air from the start and end of clips.
2.  **Padding/Cropping:** All audio clips were standardized to a fixed length of **3 seconds**.
3.  **Noise Injection:** Random noise was added to training samples to improve generalization.

## 📂 Repository Structure
* `train_model.ipynb`: The Jupyter Notebook containing the EDA, preprocessing pipeline, model training, and evaluation graphs.
* `predict.py`: A standalone inference script to predict emotions from new audio files.
* `best_model.h5`: The saved weights of the best-performing model.
* `requirements.txt`: List of dependencies required to run the project.

## 🚀 How to Run

### 1. Install Dependencies
Ensure you have Python installed. Install the required libraries using:
```bash
pip install -r requirements.txt