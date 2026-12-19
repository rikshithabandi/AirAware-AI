# 🌍 AirAware AI – Breathe Smarter Through Winter Smog

🚀 An AI-powered air-quality monitoring and personalized guidance platform that combines live environmental data, interactive visualizations, Machine Learning and Google Gemini AI to help people make more informed decisions about air pollution.

After building my first AirAware project, I took it a step further by developing AirAware AI with live air-quality monitoring, AI-powered recommendations and automated data workflows.

## 🚀 Live Dashboard

### 🌐 [CLICK HERE TO OPEN AIR AWARE AI](https://airaware-ai.streamlit.app/)

Explore live air-quality monitoring, pollutant concentrations, forecasts, health advisories and personalized Google Gemini AI recommendations.

---
## 📸 Dashboard Preview

![AirAware AI Dashboard](dashboard.png)

## ✨ Key Features

### 🌍 1. Live Air Quality Monitoring
- Live air-quality information using the Open-Meteo Air Quality API.
- US AQI and European AQI indicators.
- Monitoring of eight atmospheric pollutants:
  - PM2.5 – Fine Particulate Matter
  - PM10 – Coarse Particulate Matter
  - NO₂ – Nitrogen Dioxide
  - CO – Carbon Monoxide
  - O₃ – Ground-Level Ozone
  - SO₂ – Sulphur Dioxide
  - Dust – Mineral Dust
  - AOD – Aerosol Optical Depth
- Comparisons against WHO air-quality guidelines.

### 📊 2. Air Quality Analysis and Visualization
- Interactive air-quality charts.
- Pollutant concentration analysis.
- Historical air-quality trends.
- Upcoming air-quality forecast visualizations.
- Identification of dominant pollutants.
- Health advisories based on current pollution conditions.

### 🤖 3. Google Gemini AI Smart Assistant
- Context-aware recommendations based on live air-quality information.
- Personalized guidance using household and commute profiles.
- Answers questions about:
  - Children's outdoor activities and school runs.
  - Outdoor exercise safety.
  - Masks and pollution exposure.
  - Cooking fumes and indoor air quality.
  - Winter smog and pollution conditions.

### 🧠 4. Machine Learning and Deep Learning Experiments

Machine Learning and Deep Learning approaches were explored using historical PM2.5 measurements.

**Random Forest Regression**
- Used historical pollution readings and lag-based features.
- Experimented with PM2.5 prediction.
- Evaluated predictions against a previous-reading baseline.

**LSTM (Long Short-Term Memory)**
- Explored neural-network-based time-series forecasting.
- Studied sequential patterns in historical pollution data.

**Model Evaluation**
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- R² Score.
- Comparison with baseline forecasting approaches.

*Note: Random Forest and LSTM were experimental models. They are not presented as the forecasting engine of the current live dashboard.*

### 🔄 5. Automated Data Updates
- OpenAQ API integration for historical station-level air-quality observations.
- GitHub Actions workflow scheduled for daily execution.
- Automatically fetches newly available data.
- Updates the dataset and commits changes to GitHub when new records are available.

---
## 📂 Repository Details

The repository contains the main dashboard, data collection scripts, data preprocessing utilities, machine learning experiments, deep learning experiments and automation workflows.

### Main Application
- `dashboard.py` – Main Streamlit application containing live air-quality monitoring, visualizations, forecasts and Google Gemini AI recommendations.

### Data Collection
- `download_data.py` – Downloads air-quality data.
- `download_hyderabad.py` – Collects Hyderabad air-quality data.
- `download_mumbai.py` – Collects Mumbai air-quality data.
- `download_new_stations.py` – Collects data from additional monitoring stations.
- `find_stations.py` – Helps identify monitoring stations.
- `get_sensor.py` – Retrieves sensor information.

### Data Cleaning and Integration
- `clean_data.py`
- `clean_hyderabad.py`
- `clean_mumbai.py`
- `clean_new_stations.py`
- `combine_data.py`
- `combine_all_stations.py`

These scripts support cleaning, preparing and combining historical air-quality datasets.

### Data Analysis and Visualization
- `analyze_gaps.py`
- `analyze_mumbai_errors.py`
- `analyze_stations_v2.py`
- `check_outliers.py`
- `check_repeated.py`
- `check_sensor_history.py`
- `inspect_mumbai_dates.py`
- `plot_mumbai.py`
- `station_boxplot_v2.py`
- `visualize_data.py`

These scripts support exploratory data analysis, data-quality investigation, station comparisons and visualizations.

### Machine Learning and Deep Learning
- `train_ml.py`
- `train_ml_v2.py`
- `train_gradient.py`
- `train_lstm.py`
- `feature_importance.py`
- `predict.py`

These scripts contain machine-learning and deep-learning experiments, model training and prediction workflows.

### Model Evaluation and Comparison
- `compare_baseline.py`
- `compare_fair.py`
- `compare_flagged_models.py`
- `compare_ml_outliers.py`
- `compare_outliers.py`
- `compare_stations_v2.py`
- `plot_predictions.py`
- `test_model.py`

These scripts support model evaluation, prediction comparisons and investigation of unusual observations.

### Automated Data Updates
- `update_air_quality.py` – Fetches new OpenAQ observations and updates the combined dataset.
- `.github/workflows/daily-update.yml` – GitHub Actions workflow scheduled to run the data-update script daily.

### Important Data and Model Files
- `airaware_dataset_v2_flagged.csv` – Combined historical air-quality dataset with high-PM2.5 flags.
- `airaware_model_v2.pkl` – Saved Random Forest model.
- `model_features_v2.pkl` – Saved model feature information.
- `airaware_lstm.pth` – Saved LSTM experiment weights.
- `requirements.txt` – Python dependencies.

The analysis and experiment scripts are supporting development files; `dashboard.py` is the main application entry point.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly, Matplotlib |
| Generative AI | Google Gemini API |
| Live Air Quality Data | Open-Meteo Air Quality API |
| Historical Air Quality Data | OpenAQ API |
| Machine Learning | Scikit-learn, Random Forest Regression |
| Deep Learning | PyTorch, LSTM |
| Automation | GitHub Actions |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

---

## 📁 Project Structure

```text
AirAware-AI/
│
├── .github/
│   └── workflows/
│       └── daily-update.yml
│
├── dashboard.py
├── update_air_quality.py
├── airaware_dataset_v2_flagged.csv
├── airaware_model_v2.pkl
├── model_features_v2.pkl
├── train_ml_v2.py
├── train_lstm.py
├── requirements.txt
└── README.md
```

The repository also includes supporting scripts for data collection, data cleaning, exploratory analysis, visualization, anomaly investigation and model experiments.

---

## ⚙️ Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/rikshithabandi/AirAware-AI.git
cd AirAware-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API Credentials

Set your API credentials as environment variables. Never commit API keys to GitHub.

Example for PowerShell:

```powershell
$env:OPENAQ_API_KEY = "your_openaq_api_key"
$env:GOOGLE_API_KEY = "your_gemini_api_key"
```

Use the exact Gemini environment-variable name expected by your dashboard code.

### 5. Run the Streamlit Application

```bash
python -m streamlit run dashboard.py
```

Open the local URL displayed in your terminal.

---

## 📡 Data Sources

**Open-Meteo Air Quality API**
- Provides live and forecast air-quality information.

**OpenAQ API**
- Provides historical station-level air-quality observations used for data analysis and Machine Learning experiments.

Data availability and forecast accuracy may vary. US AQI and European AQI use different scales and should not be directly compared numerically.

---

## 🎯 Project Objective

The main objective of AirAware AI is to make air-quality information easier to understand and more useful in everyday life.

By combining environmental data, Data Science and Generative AI, the platform aims to help individuals and families make more informed decisions about pollution exposure, outdoor activities and daily routines.

---

## 👩‍💻 Author

**Rikshitha Bandi**

GitHub: [rikshithabandi](https://github.com/rikshithabandi)

**Project Repository:** [AirAware AI on GitHub](https://github.com/rikshithabandi/AirAware-AI)

**Live Application:** [Launch AirAware AI](https://airaware-ai.streamlit.app/)

---

⭐ If you find AirAware AI interesting, feel free to explore the project and its source code!

