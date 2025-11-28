import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.utils import shuffle
from keras.utils import to_categorical
from keras import Sequential, layers

# UTILITY
def one_hot_encode(y: np.ndarray) -> np.ndarray:
    one_hot_encoded_vectors = to_categorical(y)
    return one_hot_encoded_vectors

def print_classifier_accuracy(model, X_test: np.ndarray, y_test: np.ndarray):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f'[INFO]: Classifier Accuracy: { accuracy * 100 :.2f}%')

def print_nn_accuracy(model: Sequential, X_test: np.ndarray, y_test: np.ndarray, batch_size: int = 8):
    _, accuracy = model.evaluate(X_test, y_test, batch_size=batch_size)
    print(f'[INFO]: Neural Network Accuracy: { accuracy * 100 :.2f}%')

# DATA
def preprocess_data(path):
    data = pd.read_csv(path, header=None)
    X = data.iloc[:, 1:] / 255
    y = data.iloc[:, 0]
    return X, y

# MODELS
def knn_model(X_train, y_train, k=3):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model

def sgd_model(X_train, y_train):
    model = SGDClassifier()
    model.fit(X_train, y_train)
    return model

def nn_model(X_train: np.ndarray, y_train: np.ndarray, num_classes: int, batch_size: int) -> Sequential:
    model = Sequential([
        layers.Dense(64, activation='sigmoid'),
        layers.Dense(32, activation='sigmoid'),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=10, batch_size=batch_size)

    return model

# EVALUATION
X_train, y_train = preprocess_data('mnist_train.csv')
X_train, y_train = shuffle(X_train, y_train) # type: ignore
X_test, y_test = preprocess_data('mnist_test.csv')
X_test, y_test = shuffle(X_test, y_test) # type: ignore

knn_model_instance = knn_model(np.array(X_train), np.array(y_train), k=7)
sgd_model_instance = sgd_model(np.array(X_train), np.array(y_train))

y_one_hot_train = one_hot_encode(np.array(y_train))
y_one_hot_test = one_hot_encode(np.array(y_test))

batch_size = 64
nn_model_instance = nn_model(np.array(X_train), y_one_hot_train, num_classes=y_one_hot_train.shape[1], batch_size=batch_size)

print_classifier_accuracy(sgd_model_instance, np.array(X_test), np.array(y_test))
print_classifier_accuracy(knn_model_instance, np.array(X_test), np.array(y_test))
print_nn_accuracy(nn_model_instance, np.array(X_test), y_one_hot_test, batch_size=batch_size)