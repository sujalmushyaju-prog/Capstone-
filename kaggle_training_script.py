"""
Weather Forecasting LSTM Training Script (Tailored to your weather_data.csv)
Keeps your structure; replaces Jena columns with:
Date_Time, Temperature_C, Humidity_pct, Precipitation_mm, Wind_Speed_kmh
Optionally includes Location (ignored for v1).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings, os, json, pickle
from datetime import datetime
import gc

warnings.filterwarnings('ignore')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

class WeatherLSTMTrainer:
    def __init__(self, data_path, sequence_length=24, test_split=0.2):
        self.data_path = data_path
        self.sequence_length = sequence_length
        self.test_split = test_split
        self.scaler = MinMaxScaler()
        self.model = None
        self.history = None

        self.output_dir = './weather_forecast_outputs'
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(f'{self.output_dir}/models', exist_ok=True)
        os.makedirs(f'{self.output_dir}/plots', exist_ok=True)
        os.makedirs(f'{self.output_dir}/logs', exist_ok=True)

        print(f"WeatherLSTMTrainer initialized with sequence length: {sequence_length}")
        print(f"Output directory: {self.output_dir}")

    def load_and_preprocess_data(self):
        """Load and preprocess the weather dataset (your schema)."""
        print("Loading weather dataset...")
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset loaded: {self.df.shape}")

        # Date parse + sort
        self.df['Date_Time'] = pd.to_datetime(self.df['Date_Time'], errors='coerce')
        self.df = self.df.dropna(subset=['Date_Time']).sort_values('Date_Time').reset_index(drop=True)

        # Optional: filter/scope by Location if you have multiple
        # self.df = self.df[self.df['Location'] == 'San Diego']  # example

        print("Performing feature engineering...")
        self.df['hour'] = self.df['Date_Time'].dt.hour
        self.df['day_of_year'] = self.df['Date_Time'].dt.dayofyear
        self.df['month'] = self.df['Date_Time'].dt.month
        self.df['day_of_week'] = self.df['Date_Time'].dt.dayofweek

        # Rolling features (36≈6h and 144≈24h; adjust for your sampling interval)
        self.df['temp_ma_6h']   = self.df['Temperature_C'].rolling(window=36,  min_periods=1).mean()
        self.df['temp_ma_24h']  = self.df['Temperature_C'].rolling(window=144, min_periods=1).mean()
        self.df['hum_ma_6h']    = self.df['Humidity_pct'].rolling(window=36,  min_periods=1).mean()
        self.df['wind_ma_6h']   = self.df['Wind_Speed_kmh'].rolling(window=36,  min_periods=1).mean()
        self.df['rain_ma_6h']   = self.df['Precipitation_mm'].rolling(window=36,  min_periods=1).mean()

        # Select features (all exist in your CSV / engineered above)
        self.feature_columns = [
            'Temperature_C', 'Humidity_pct', 'Precipitation_mm', 'Wind_Speed_kmh',
            'hour', 'day_of_year', 'month', 'day_of_week',
            'temp_ma_6h', 'temp_ma_24h', 'hum_ma_6h', 'wind_ma_6h', 'rain_ma_6h'
        ]
        self.target_column = 'Temperature_C'

        # Drop rows with any NaNs left after rolling
        self.df = self.df.dropna().reset_index(drop=True)
        print(f"Data after preprocessing: {self.df.shape}")
        print("\nTarget variable statistics:")
        print(self.df[self.target_column].describe())
        return self.df

    def create_sequences(self, data, target):
        X, y = [], []
        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i])
            y.append(target[i])
        return np.array(X), np.array(y)

    def prepare_training_data(self):
        print("Preparing training data...")
        features = self.df[self.feature_columns].values
        target = self.df[self.target_column].values

        features_scaled = self.scaler.fit_transform(features)
        X, y = self.create_sequences(features_scaled, target)

        split_idx = int(len(X) * (1 - self.test_split))
        self.X_train, self.X_test = X[:split_idx], X[split_idx:]
        self.y_train, self.y_test = y[:split_idx], y[split_idx:]

        print(f"Training data shape: X={self.X_train.shape}, y={self.y_train.shape}")
        print(f"Testing data shape: X={self.X_test.shape}, y={self.y_test.shape}")

        with open(f'{self.output_dir}/models/scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        return self.X_train, self.X_test, self.y_train, self.y_test

    def build_lstm_model(self, lstm_units=[50, 50], dropout_rate=0.2, learning_rate=0.001):
        print("Building LSTM model...")
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.LSTM(
            lstm_units[0], return_sequences=True,
            input_shape=(self.sequence_length, len(self.feature_columns))
        ))
        model.add(tf.keras.layers.Dropout(dropout_rate))
        model.add(tf.keras.layers.LSTM(lstm_units[1]))
        model.add(tf.keras.layers.Dropout(dropout_rate))
        model.add(tf.keras.layers.Dense(25, activation='relu'))
        model.add(tf.keras.layers.Dense(1))

        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        self.model = model
        model.summary()
        return model

    def train_model(self, epochs=100, batch_size=32, validation_split=0.2):
        print(f"Training model for {epochs} epochs...")
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7, verbose=1),
            tf.keras.callbacks.ModelCheckpoint(filepath=f'{self.output_dir}/models/best_model.h5',
                                               monitor='val_loss', save_best_only=True, verbose=1)
        ]
        self.history = self.model.fit(
            self.X_train, self.y_train,
            epochs=epochs, batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks, verbose=1
        )
        pd.DataFrame(self.history.history).to_csv(f'{self.output_dir}/logs/training_history.csv', index=False)
        return self.history

    def evaluate_model(self):
        print("Evaluating model performance...")
        train_predictions = self.model.predict(self.X_train)
        test_predictions = self.model.predict(self.X_test)

        train_mae = mean_absolute_error(self.y_train, train_predictions)
        train_rmse = np.sqrt(mean_squared_error(self.y_train, train_predictions))
        train_r2 = r2_score(self.y_train, train_predictions)

        test_mae = mean_absolute_error(self.y_test, test_predictions)
        test_rmse = np.sqrt(mean_squared_error(self.y_test, test_predictions))
        test_r2 = r2_score(self.y_test, test_predictions)

        self.metrics = {
            'train_mae': float(train_mae),
            'train_rmse': float(train_rmse),
            'train_r2': float(train_r2),
            'test_mae': float(test_mae),
            'test_rmse': float(test_rmse),
            'test_r2': float(test_r2)
        }
        print(self.metrics)
        with open(f'{self.output_dir}/logs/evaluation_metrics.json', 'w') as f:
            json.dump(self.metrics, f, indent=2)
        return self.metrics

    def plot_results(self):
        print("Generating visualization plots...")
        # 1. Loss + MAE histories
        fig = plt.figure(figsize=(18, 10))

        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(self.history.history['loss'], label='Train Loss')
        ax1.plot(self.history.history['val_loss'], label='Val Loss')
        ax1.set_title('Loss'); ax1.legend()

        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(self.history.history['mae'], label='Train MAE')
        ax2.plot(self.history.history['val_mae'], label='Val MAE')
        ax2.set_title('MAE'); ax2.legend()

        # 2. Pred vs Actual (test)
        test_predictions = self.model.predict(self.X_test).flatten()
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.scatter(self.y_test, test_predictions, s=4, alpha=0.5)
        lo, hi = self.y_test.min(), self.y_test.max()
        ax3.plot([lo, hi], [lo, hi], 'r--')
        ax3.set_title('Pred vs Actual (Test)')
        ax3.set_xlabel('Actual'); ax3.set_ylabel('Predicted')

        # 3. Sample timeseries
        ax4 = fig.add_subplot(2, 2, 4)
        n = min(500, len(self.y_test))
        ax4.plot(range(n), self.y_test[:n], label='Actual')
        ax4.plot(range(n), test_predictions[:n], label='Pred')
        ax4.legend(); ax4.set_title('Sample Prediction')

        fig.tight_layout()
        fig.savefig(f'{self.output_dir}/plots/model_evaluation.png', dpi=200)

    def save_model(self):
        print("Saving model and artifacts...")
        self.model.save(f'{self.output_dir}/models/lstm_weather_model.h5')
        model_config = {
            'sequence_length': self.sequence_length,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'test_split': self.test_split,
            'model_architecture': self.model.to_json()
        }
        with open(f'{self.output_dir}/models/model_config.json', 'w') as f:
            json.dump(model_config, f, indent=2)

    def run_complete_training(self, epochs=100, batch_size=32):
        print("Starting complete training pipeline...")
        self.load_and_preprocess_data()
        self.prepare_training_data()
        self.build_lstm_model()
        self.train_model(epochs=epochs, batch_size=batch_size)
        self.evaluate_model()
        self.plot_results()
        self.save_model()
        print("Training pipeline completed successfully!")
        return self.model, self.metrics

if __name__ == "__main__":
    # Change this to your real path if needed:
    DATA_PATH = './weather_data.csv'  # or '/kaggle/input/.../weather_data.csv'
    SEQUENCE_LENGTH = 24
    EPOCHS = 100
    BATCH_SIZE = 32

    print("Weather Forecasting LSTM Training")
    print("="*50)
    print(f"Data path: {DATA_PATH}")

    trainer = WeatherLSTMTrainer(
        data_path=DATA_PATH,
        sequence_length=SEQUENCE_LENGTH
    )
    model, metrics = trainer.run_complete_training(
        epochs=EPOCHS, batch_size=BATCH_SIZE
    )

    print("\nFinal Test MAE: {:.3f}°C".format(metrics['test_mae']))
    print("Final Test RMSE: {:.3f}°C".format(metrics['test_rmse']))
    print("Final Test R²: {:.3f}".format(metrics['test_r2']))
