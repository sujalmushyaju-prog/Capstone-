import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import numpy as np

def load_data(filepath):
    """Loads data from a CSV file."""
    df = pd.read_csv(filepath)
    return df

def clean_data(df):
    """Handles missing values and outliers (simple imputation + capping)."""
    # Fill missing numerical values with the mean
    for col in df.select_dtypes(include=np.number).columns:
        df[col] = df[col].fillna(df[col].mean())

    # Outlier handling (simple capping)
    for col in df.select_dtypes(include=np.number).columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[col] = np.clip(df[col], lower_bound, upper_bound)
    return df

def feature_engineer(df):
    """Creates new features from existing data for your columns."""
    # Parse your ISO timestamp column
    df["Date_Time"] = pd.to_datetime(df["Date_Time"], errors="coerce")
    df = df.dropna(subset=["Date_Time"]).sort_values("Date_Time").reset_index(drop=True)

    # Calendar/time features
    df["hour"] = df["Date_Time"].dt.hour
    df["day_of_year"] = df["Date_Time"].dt.dayofyear
    df["month"] = df["Date_Time"].dt.month
    df["day_of_week"] = df["Date_Time"].dt.dayofweek

    # Moving averages (use 36≈6h and 144≈24h as safe defaults; adjust if your sampling is hourly)
    df["temp_ma_6h"] = df["Temperature_C"].rolling(window=36, min_periods=1).mean()
    df["temp_ma_24h"] = df["Temperature_C"].rolling(window=144, min_periods=1).mean()
    df["hum_ma_6h"] = df["Humidity_pct"].rolling(window=36, min_periods=1).mean()
    df["wind_ma_6h"] = df["Wind_Speed_kmh"].rolling(window=36, min_periods=1).mean()
    df["rain_ma_6h"] = df["Precipitation_mm"].rolling(window=36, min_periods=1).mean()

    return df

def scale_data(df, features_to_scale, scaler_type='minmax'):
    """Scales numerical features."""
    if scaler_type == 'minmax':
        scaler = MinMaxScaler()
    elif scaler_type == 'standard':
        scaler = StandardScaler()
    else:
        raise ValueError("scaler_type must be 'minmax' or 'standard'")

    df[features_to_scale] = scaler.fit_transform(df[features_to_scale])
    return df, scaler

def create_sequences(data, sequence_length, target_index):
    """Creates sequences for LSTM input."""
    X, y = [], []
    for i in range(len(data) - sequence_length):
        X.append(data[i:(i + sequence_length), :])
        y.append(data[i + sequence_length, target_index])
    return np.array(X), np.array(y)

if __name__ == '__main__':
    # Example Usage with your schema
    # (Generates a tiny synthetic file just to verify the pipeline shape end-to-end)
    dummy_data = {
        'Date_Time': pd.date_range(start='2024-01-01', periods=200, freq='30min').astype(str),
        'Temperature_C': np.random.rand(200) * 25 + 5,
        'Humidity_pct': np.random.rand(200) * 60 + 20,
        'Precipitation_mm': np.random.rand(200) * 10,
        'Wind_Speed_kmh': np.random.rand(200) * 40
    }
    dummy_df = pd.DataFrame(dummy_data)
    dummy_df.to_csv('dummy_weather_data.csv', index=False)

    # Load and preprocess
    df = load_data('dummy_weather_data.csv')
    df = clean_data(df)
    df = feature_engineer(df)

    # Define features and target for YOUR CSV
    features = [
        'Temperature_C', 'Humidity_pct', 'Precipitation_mm', 'Wind_Speed_kmh',
        'hour', 'day_of_year', 'month', 'day_of_week',
        'temp_ma_6h', 'temp_ma_24h', 'hum_ma_6h', 'wind_ma_6h', 'rain_ma_6h'
    ]
    target_feature = 'Temperature_C'
    # Scale a copy so we keep original for any post-analysis if needed
    df_scaled, scaler = scale_data(df.copy(), features, scaler_type='minmax')

    # Build sequences from the SCALED feature matrix
    sequence_length = 24
    target_index = features.index(target_feature)
    X, y = create_sequences(df_scaled[features].values, sequence_length, target_index)

    print(f"Processed data shape: {df.shape}")
    print(f"LSTM input X shape: {X.shape}")
    print(f"LSTM target y shape: {y.shape}")
