from sklearn.linear_model import SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils import shuffle
from keras import layers
from preprocess_utils import *

# MODEL
def knn_model(X_train: np.ndarray, y_train: np.ndarray, k: int) -> KNeighborsClassifier:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model

def sgd_model(X_train: np.ndarray, y_train: np.ndarray) -> SGDClassifier:
    model = SGDClassifier()
    model.fit(X_train, y_train)
    return model

def nn_model(X_train: np.ndarray, y_train: np.ndarray, num_classes: int, batch_size: int) -> Sequential:
    model = Sequential([
        layers.Dense(512, activation='sigmoid'),
        layers.Dense(512, activation='sigmoid'),
        layers.Dense(128, activation='sigmoid'),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=50, batch_size=batch_size)

    return model

# EVALUATION
X_train, y_train = preprocess_data('train\\*\\*')
X_train, y_train = shuffle(X_train, y_train) # type: ignore
X_test, y_test = preprocess_data('test\\*\\*')
X_test, y_test = shuffle(X_test, y_test) # type: ignore

knn_model_instance = knn_model(np.array(X_train), np.array(y_train), k=7)
sgd_model_instance = sgd_model(np.array(X_train), np.array(y_train))

y_one_hot_train = one_hot_encode(np.array(y_train))
y_one_hot_test = one_hot_encode(np.array(y_test))

batch_size = 8
nn_model_instance = nn_model(np.array(X_train), y_one_hot_train, num_classes=y_one_hot_train.shape[1], batch_size=batch_size)

print_classifier_accuracy(sgd_model_instance, np.array(X_test), np.array(y_test))
print_classifier_accuracy(knn_model_instance, np.array(X_test), np.array(y_test))
print_nn_accuracy(nn_model_instance, np.array(X_test), y_one_hot_test, batch_size=batch_size)

save_model(sgd_model_instance, 'sgd_model.joblib')
save_model(knn_model_instance, 'knn_model.joblib')
nn_model_instance.save('nn_model.h5')