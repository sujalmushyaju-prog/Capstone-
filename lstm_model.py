import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import numpy as np

class LSTMWeatherModel:
    def __init__(self, sequence_length, n_features):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = self._build_model()
        # Keep scaler if you want to use this class standalone;
        # in the end-to-end pipeline we usually scale outside.
        self.scaler = MinMaxScaler()

    def _build_model(self):
        model = Sequential()
        model.add(LSTM(units=50, activation='relu',
                       input_shape=(self.sequence_length, self.n_features),
                       return_sequences=True))
        model.add(Dropout(0.2))
        model.add(LSTM(units=50, activation='relu'))
        model.add(Dropout(0.2))
        model.add(Dense(units=1))
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        return model

    def train(self, X_train, y_train, epochs=100, batch_size=32, validation_split=0.2):
        self.model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
                       validation_split=validation_split, verbose=1)

    def predict(self, X_test):
        return self.model.predict(X_test)

    def save_model(self, path):
        self.model.save(path)

    def load_model(self, path):
        self.model = tf.keras.models.load_model(path)

    def preprocess_data(self, data):
        # 'data' is a pandas DataFrame or numpy array of features
        scaled_data = self.scaler.fit_transform(data)
        return scaled_data

    def create_sequences(self, data, target_column_index):
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:(i + self.sequence_length), :])
            y.append(data[i + self.sequence_length, target_column_index])
        return np.array(X), np.array(y)
