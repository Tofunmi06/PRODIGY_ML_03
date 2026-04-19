
# Cat vs Dog Image Classification (SVM)

This project is a machine learning image classification system that distinguishes between cats and dogs using a Support Vector Machine (SVM) model.

# Project Structure

project/
│── PetImages/
│ ├── Cat/
│ ├── Dog/
│── main.py
│── svm_model.pkl
│── scaler.pkl
│── requirements.txt


# How it works

1. Loads cat and dog images from folders
2. Converts images to grayscale
3. Resizes images to 64x64 pixels
4. Flattens images into feature vectors
5. Labels data (Cat = 0, Dog = 1)
6. Splits dataset into training and testing sets
7. Scales features using StandardScaler
8. Trains an SVM (RBF kernel)
9. Evaluates accuracy
10. Saves trained model and scaler using joblib

# Model Used

- Algorithm: Support Vector Machine (SVM)
- Kernel: RBF
- Input: Flattened grayscale images (64x64)

# Installation

Install dependencies:

```bash
pip install -r requirements.txt

To Run script:

python main.py