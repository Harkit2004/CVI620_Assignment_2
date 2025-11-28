import numpy as np
import glob
import cv2
import joblib
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical
from keras import Sequential

# UTILITY
def one_hot_encode(y: np.ndarray) -> np.ndarray:
    label_encoder = LabelEncoder()
    integer_encoded_labels = label_encoder.fit_transform(y)

    num_classes = len(label_encoder.classes_)
    one_hot_encoded_vectors = to_categorical(integer_encoded_labels, num_classes=num_classes)
    
    return one_hot_encoded_vectors

def print_classifier_accuracy(model, X_test: np.ndarray, y_test: np.ndarray):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f'[INFO]: Classifier Accuracy: { accuracy * 100 :.2f}%')

def print_nn_accuracy(model: Sequential, X_test: np.ndarray, y_test: np.ndarray, batch_size: int = 8):
    _, accuracy = model.evaluate(X_test, y_test, batch_size=batch_size)
    print(f'[INFO]: Neural Network Accuracy: { accuracy * 100 :.2f}%')

def save_model(model, filename: str):
    joblib.dump(model, filename)
    print(f'[INFO]: Model saved to { filename }')

# DATA
def preprocess_data(dataset_path) -> tuple[np.ndarray, np.ndarray]:
    data_list = []
    label_list = []

    for i, address in enumerate(glob.glob(dataset_path)):
        image = cv2.imread(address)
        if image is None:
            continue
        image = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
        image = image / 255
        image = image.flatten()

        data_list.append(image)
        label_list.append(address.split('\\')[-2])

        if i % 200 == 0:
            print(f'[INFO]: Processed { i + 1 } images')

    return np.array(data_list), np.array(label_list)