from keras.models import load_model
from sklearn.utils import shuffle
from preprocess_utils import *

X_test, y_test = preprocess_data('online_test\\*\\*')
X_test, y_test = shuffle(X_test, y_test) # type: ignore

sgd_model_instance = joblib.load('sgd_model.joblib')
knn_model_instance = joblib.load('knn_model.joblib')
nn_model_instance = load_model('nn_model.h5')

y_one_hot_test = one_hot_encode(np.array(y_test))

print_classifier_accuracy(sgd_model_instance, np.array(X_test), np.array(y_test))
print_classifier_accuracy(knn_model_instance, np.array(X_test), np.array(y_test))
print_nn_accuracy(nn_model_instance, np.array(X_test), y_one_hot_test, batch_size=8) # type: ignore
