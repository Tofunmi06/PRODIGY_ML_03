import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib

# 1. BASE PATH SETUP

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "PetImages")
CAT_DIR = os.path.join(DATA_DIR, "Cat")
DOG_DIR = os.path.join(DATA_DIR, "Dog")

# 2. IMAGE PROCESSING FUNCTION

def process_image(img_path, label):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        return None, None

    try:
        img = cv2.resize(img, (64, 64))
        img = img.flatten()
        return img, label
    except:
        return None, None

# 3. LOAD DATA

data = []
labels = []

# Cats
for img_name in os.listdir(CAT_DIR):
    img_path = os.path.join(CAT_DIR, img_name)

    img, label = process_image(img_path, 0)
    if img is not None:
        data.append(img)
        labels.append(label)

# Dogs
for img_name in os.listdir(DOG_DIR):
    img_path = os.path.join(DOG_DIR, img_name)

    img, label = process_image(img_path, 1)
    if img is not None:
        data.append(img)
        labels.append(label)

# 4. CONVERTING TO NUMPY ARRAYS

X = np.array(data)
y = np.array(labels)

# 5. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. FEATURE SCALING

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 7. TRAINING SVM MODEL

model = SVC(kernel='rbf')
model.fit(X_train, y_train)

# 8. PREDICTION + EVALUATION

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# 9. SAVING MODEL

joblib.dump(model, os.path.join(BASE_DIR, "svm_model.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "scaler.pkl"))

print("Model and scaler saved successfully!")