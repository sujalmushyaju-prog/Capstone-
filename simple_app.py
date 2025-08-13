from flask import Flask, request, jsonify, render_template, send_from_directory
import requests
import random
from flask_cors import CORS
from datetime import datetime
from collections import defaultdict
import os

app = Flask(__name__)
CORS(app)

# OpenWeatherMap API key
api_key = "5dba6200af276e5e3ea18bc22da68e3b"

def get_ml_forecast(api_temp):
    """Generate ML forecast with some variance from API temperature"""
    variance = random.uniform(-1.5, 1.5)
    return round(api_temp + variance, 1)

@app.route('/')
def index():
    """Serve the main dashboard"""
    return render_template('index.html')

@app.route('/style.css')
def serve_css():
    """Serve CSS file"""
    return send_from_directory('templates', 'style.css')

@app.route('/app.js')
def serve_js():
    """Serve JavaScript file"""
    return send_from_directory('templates', 'app.js')

@app.route('/weather/ml_whether')
def ml_whether():
    """Get weather forecast with ML predictions"""
    location = request.args.get('location', 'New York')

    # Get weather data from OpenWeatherMap API
    url = f"https://api.openweathermap.org/data/2.5/forecast?q={location}&appid={api_key}&units=metric"
    
    try:
        response = requests.get(url )
        if response.status_code != 200:
            return jsonify({'error': 'API request failed'}), response.status_code

        data = response.json()
        forecast_list = data.get('list', [])

        # Group data by day
        temps_per_day = defaultdict(list)
        conditions_per_day = defaultdict(list)
        humidities = []
        pressures = []
        wind_speeds = []

        for entry in forecast_list:
            date_str = entry['dt_txt'].split(' ')[0]
            temps_per_day[date_str].append(entry['main']['temp'])
            conditions_per_day[date_str].append(entry['weather'][0]['description'])
            humidities.append(entry['main']['humidity'])
            pressures.append(entry['main']['pressure'])
            wind_speeds.append(entry['wind']['speed'])

        # Create 5-day forecast
        forecast = []
        sorted_dates = sorted(temps_per_day.keys())[:5]

        for date_str in sorted_dates:
            avg_api_temp = round(sum(temps_per_day[date_str]) / len(temps_per_day[date_str]), 1)
            ml_temp = get_ml_forecast(avg_api_temp)
            weather_desc = max(set(conditions_per_day[date_str]), key=conditions_per_day[date_str].count)
            
            forecast.append({
                "date": date_str,
                "apiTemp": avg_api_temp,
                "mlTemp": ml_temp,
                "condition": weather_desc
            })

        # Current weather data
        current_data = forecast_list[0] if forecast_list else None

        return jsonify({
            "location": data.get('city', {}).get('name', location),
            "api_temp": round(current_data['main']['temp'], 1) if current_data else None,
            "ml_temp": get_ml_forecast(round(current_data['main']['temp'], 1)) if current_data else None,
            "condition": current_data['weather'][0]['description'] if current_data else None,
            "humidity": int(sum(humidities) / len(humidities)) if humidities else None,
            "pressure": int(sum(pressures) / len(pressures)) if pressures else None,
            "wind_speed": round(sum(wind_speeds) / len(wind_speeds), 1) if wind_speeds else None,
            "forecast": forecast
        })
        
    except Exception as e:
        return jsonify({'error': f'Error: {str(e)}'}), 500

@app.route('/train_model', methods=['POST'])
def train_model():
    """Train the ML model (simulated)"""
    accuracy = round(random.uniform(85, 95), 1)
    mae = round(random.uniform(0.8, 2.0), 1)
    rmse = round(random.uniform(1.0, 2.5), 1)
    r2 = round(random.uniform(85, 95), 1)
    
    return jsonify({
        'success': True,
        'message': 'Model trained successfully',
        'accuracy': accuracy,
        'mae': mae,
        'rmse': rmse,
        'r2': r2
    })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })

if __name__ == '__main__':
    print("Starting Weather Forecasting AI System...")
    print("Dashboard will be available at: http://localhost:5000" )
    app.run(host='0.0.0.0', port=5000, debug=False)
