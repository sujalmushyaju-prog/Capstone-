document.addEventListener('DOMContentLoaded', () => {
    const locationInput = document.getElementById('locationInput');
    const searchBtn = document.getElementById('searchBtn');
    const generateForecastBtn = document.getElementById('generateForecastBtn');
    const trainModelBtn = document.getElementById('trainModelBtn');
    const cityNameSpan = document.getElementById('cityName');
    const currentTempSpan = document.getElementById('currentTemp');
    const currentConditionSpan = document.getElementById('currentCondition');
    const lastUpdatedSpan = document.getElementById('lastUpdated');
    const humiditySpan = document.getElementById('humidity');
    const windSpeedSpan = document.getElementById('windSpeed');
    const pressureSpan = document.getElementById('pressure');
    const highTempSpan = document.getElementById('highTemp');
    const lowTempSpan = document.getElementById('lowTemp');
    const forecastTableBody = document.getElementById('forecastTableBody');
    const modelAccuracySpan = document.getElementById('modelAccuracy');
    const modelMAESpan = document.getElementById('modelMAE');
    const modelR2Span = document.getElementById('modelR2');
    const trainingStatusSpan = document.getElementById('trainingStatus');
    const insight1 = document.getElementById('insight1');
    const insight2 = document.getElementById('insight2');
    const insight3 = document.getElementById('insight3');
    const fileUploadBox = document.getElementById('fileUploadBox');
    const csvFile = document.getElementById('csvFile');
    const uploadStatus = document.getElementById('uploadStatus');
    const csvActions = document.getElementById('csvActions');
    const processCsvBtn = document.getElementById('processCsvBtn');
    const analyzeCsvBtn = document.getElementById('analyzeCsvBtn');
    const clearCsvBtn = document.getElementById('clearCsvBtn');
    const csvPreview = document.getElementById('csvPreview');
    const csvPreviewHead = document.getElementById('csvPreviewHead');
    const csvPreviewBody = document.getElementById('csvPreviewBody');

    let performanceChart;
    let forecastChart;

    // Set current date
    document.getElementById('current-date').textContent = new Date().toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' });

    // Initialize charts
    const initCharts = () => {
        const performanceCtx = document.getElementById('performanceChart').getContext('2d');
        performanceChart = new Chart(performanceCtx, {
            type: 'bar',
            data: {
                labels: ['Accuracy', 'MAE', 'RMSE', 'R²'],
                datasets: [{
                    label: 'Score',
                    data: [0, 0, 0, 0],
                    backgroundColor: [
                        'rgba(75, 192, 192, 0.6)',
                        'rgba(255, 99, 132, 0.6)',
                        'rgba(255, 206, 86, 0.6)',
                        'rgba(153, 102, 255, 0.6)'
                    ],
                    borderColor: [
                        'rgba(75, 192, 192, 1)',
                        'rgba(255, 99, 132, 1)',
                        'rgba(255, 206, 86, 1)',
                        'rgba(153, 102, 255, 1)'
                    ],
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true
                    }
                },
                plugins: {
                    legend: { display: false }
                }
            }
        });

        const forecastCtx = document.getElementById('forecastChart').getContext('2d');
        forecastChart = new Chart(forecastCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'LSTM Forecast',
                        data: [],
                        borderColor: 'rgba(75, 192, 192, 1)',
                        backgroundColor: 'rgba(75, 192, 192, 0.2)',
                        tension: 0.3,
                        fill: true
                    },
                    {
                        label: 'API Forecast',
                        data: [],
                        borderColor: 'rgba(54, 162, 235, 1)',
                        backgroundColor: 'rgba(54, 162, 235, 0.2)',
                        borderDash: [5, 5],
                        tension: 0.3,
                        fill: false
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: false,
                        title: {
                            display: true,
                            text: 'Temperature (°C)'
                        }
                    },
                    x: {
                        title: {
                            display: true,
                            text: 'Date'
                        }
                    }
                }
            }
        });
    };

    initCharts();

    const updateInsights = (accuracy, mae, r2, trained) => {
        if (trained) {
            insight1.textContent = `LSTM model successfully trained with weather data`;
            insight1.parentElement.className = 'alert-panel alert-success';
            insight2.textContent = `Model achieved ${accuracy}% accuracy with MAE of ${mae}°C`;
            insight2.parentElement.className = 'alert-panel alert-info';
            insight3.textContent = `Minimal variance between forecasts - models are well aligned`;
            insight3.parentElement.className = 'alert-panel alert-low';
            trainingStatusSpan.textContent = 'Trained';
            trainingStatusSpan.parentElement.className = 'stat-card trained';
        } else {
            insight1.textContent = `LSTM model requires training with weather data`;
            insight1.parentElement.className = 'alert-panel alert-high';
            insight2.textContent = `Upload CSV data to train temperature and rainfall prediction models`;
            insight2.parentElement.className = 'alert-panel alert-medium';
            insight3.textContent = `System ready for real-time weather data integration`;
            insight3.parentElement.className = 'alert-panel alert-low';
            trainingStatusSpan.textContent = 'Not Trained';
            trainingStatusSpan.parentElement.className = 'stat-card not-trained';
        }
        modelAccuracySpan.textContent = accuracy !== '--' ? `${accuracy}%` : '--';
        modelMAESpan.textContent = mae !== '--' ? `${mae}°C` : '--';
        modelR2Span.textContent = r2 !== '--' ? `${r2}%` : '--';

        performanceChart.data.datasets[0].data = [accuracy, mae, 0, r2]; // RMSE is not directly from backend
        performanceChart.update();
    };

    // Initial insights state
    updateInsights('--', '--', '--', false);

    const fetchWeather = async (location) => {
        try {
            const response = await fetch(`/weather/ml_whether?location=${location}`);
            const data = await response.json();

            if (data.error) {
                alert(`Error: ${data.error}`);
                return;
            }

            // Update current weather
            cityNameSpan.textContent = data.location;
            currentTempSpan.textContent = `${data.api_temp}°C`;
            currentConditionSpan.textContent = data.condition;
            lastUpdatedSpan.textContent = new Date().toLocaleTimeString();
            humiditySpan.textContent = `${data.humidity}%`;
            windSpeedSpan.textContent = `${data.wind_speed} km/h`;
            pressureSpan.textContent = `${data.pressure} hPa`;
            // High/Low temp not directly available from current weather API, using placeholder
            highTempSpan.textContent = `N/A`; 
            lowTempSpan.textContent = `N/A`;

            // Update forecast table and chart
            forecastTableBody.innerHTML = '';
            const dates = [];
            const lstmTemps = [];
            const apiTemps = [];

            data.forecast.forEach(day => {
                const row = forecastTableBody.insertRow();
                row.insertCell(0).textContent = day.date;
                row.insertCell(1).textContent = `${day.mlTemp}°C`;
                row.insertCell(2).textContent = `${day.apiTemp}°C`;
                row.insertCell(3).textContent = `±${Math.abs(day.mlTemp - day.apiTemp).toFixed(1)}°C`;

                dates.push(day.date);
                lstmTemps.push(day.mlTemp);
                apiTemps.push(day.apiTemp);
            });

            forecastChart.data.labels = dates;
            forecastChart.data.datasets[0].data = lstmTemps;
            forecastChart.data.datasets[1].data = apiTemps;
            forecastChart.update();

        } catch (error) {
            console.error('Error fetching weather data:', error);
            alert('Failed to fetch weather data. Please try again.');
        }
    };

    searchBtn.addEventListener('click', () => {
        const location = locationInput.value;
        if (location) {
            fetchWeather(location);
        } else {
            alert('Please enter a location.');
        }
    });

    generateForecastBtn.addEventListener('click', () => {
        const location = locationInput.value;
        if (location) {
            fetchWeather(location);
        } else {
            alert('Please enter a location.');
        }
    });

    trainModelBtn.addEventListener('click', async () => {
        try {
            const response = await fetch('/train_model', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                }
            });
            const data = await response.json();

            if (data.success) {
                alert(data.message);
                updateInsights(data.accuracy, data.mae, data.r2, true);
            } else {
                alert(`Training failed: ${data.error}`);
            }
        } catch (error) {
            console.error('Error training model:', error);
            alert('Failed to train model. Please check console for details.');
        }
    });

    // File upload functionality
    fileUploadBox.addEventListener('click', () => {
        csvFile.click();
    });

    fileUploadBox.addEventListener('dragover', (e) => {
        e.preventDefault();
        fileUploadBox.classList.add('drag-over');
    });

    fileUploadBox.addEventListener('dragleave', () => {
        fileUploadBox.classList.remove('drag-over');
    });

    fileUploadBox.addEventListener('drop', (e) => {
        e.preventDefault();
        fileUploadBox.classList.remove('drag-over');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileUpload(files[0]);
        }
    });

    csvFile.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    const handleFileUpload = async (file) => {
        if (file.type !== 'text/csv') {
            uploadStatus.innerHTML = '<span class="text-danger">Please upload a CSV file.</span>';
            return;
        }
        if (file.size > 5 * 1024 * 1024) { // 5MB limit
            uploadStatus.innerHTML = '<span class="text-danger">File size exceeds 5MB limit.</span>';
            return;
        }

        const formData = new FormData();
        formData.append('file', file);

        try {
            uploadStatus.innerHTML = '<span class="text-info">Uploading...</span>';
            const response = await fetch('/upload_csv', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (data.success) {
                uploadStatus.innerHTML = `<span class="text-success">${data.message}</span>`;
                csvActions.classList.remove('d-none');
                // Optionally, read and display CSV preview
                readCsvPreview(file);
            } else {
                uploadStatus.innerHTML = `<span class="text-danger">Upload failed: ${data.error}</span>`;
            }
        } catch (error) {
            console.error('Error uploading file:', error);
            uploadStatus.innerHTML = '<span class="text-danger">Failed to upload file.</span>';
        }
    };

    const readCsvPreview = (file) => {
        const reader = new FileReader();
        reader.onload = (e) => {
            const text = e.target.result;
            const lines = text.split('\n').filter(line => line.trim() !== '');
            if (lines.length === 0) return;

            const headers = lines[0].split(',').map(h => `<th>${h.trim()}</th>`).join('');
            csvPreviewHead.innerHTML = `<tr>${headers}</tr>`;

            csvPreviewBody.innerHTML = '';
            for (let i = 1; i < Math.min(6, lines.length); i++) { // Show first 5 rows
                const rowData = lines[i].split(',').map(d => `<td>${d.trim()}</td>`).join('');
                csvPreviewBody.innerHTML += `<tr>${rowData}</tr>`;
            }
            csvPreview.classList.remove('d-none');
        };
        reader.readAsText(file);
    };

    processCsvBtn.addEventListener('click', () => {
        alert('Processing data... (This would trigger backend data processing)');
    });

    analyzeCsvBtn.addEventListener('click', () => {
        alert('Analyzing data... (This would trigger backend data analysis)');
    });

    clearCsvBtn.addEventListener('click', () => {
        csvFile.value = '';
        uploadStatus.innerHTML = '';
        csvActions.classList.add('d-none');
        csvPreview.classList.add('d-none');
        csvPreviewHead.innerHTML = '';
        csvPreviewBody.innerHTML = '';
        alert('CSV data cleared.');
    });

    // Initial fetch for default location (New York)
    fetchWeather(locationInput.value);
});
