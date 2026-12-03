# Crop Recommendation AI System — Dashboard Upgrade

A responsive Flask dashboard for your Crop Recommendation AI project. It includes:
- Dashboard KPI cards (records, crop classes, model status and dataset status)
- Crop distribution doughnut chart and crop comparison bar chart
- Dataset preview and feature averages
- Crop prediction form using a saved Random Forest model
- Automatic Random Forest training if a valid dataset exists and no model file is present
- Responsive layout for laptop and mobile

## 1. Project structure

```text
crop_recommendation_ai_dashboard/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── Crop_recommendation.csv   # add your dataset here
├── models/
│   └── crop_model.pkl            # generated after training/prediction
├── templates/
│   ├── base.html
│   ├── dashboard.html
│   ├── recommend.html
│   ├── analytics.html
│   └── dataset.html
└── static/
    └── style.css
```

## 2. Run on Windows

1. Extract the ZIP.
2. Open the extracted folder in VS Code.
3. Put your `Crop_recommendation.csv` file inside the `data` folder.
4. Open Terminal in VS Code and run:

```bash
python -m venv venv
```

Windows Command Prompt:
```bash
venv\\Scripts\\activate
```

PowerShell:
```powershell
.\\venv\\Scripts\\Activate.ps1
```

5. Install packages:

```bash
pip install -r requirements.txt
```

6. Start the application:

```bash
python app.py
```

7. Open `http://127.0.0.1:5000` in your browser.

## 3. Dataset format

The CSV should include these columns (case-sensitive feature names are recommended):

`N, P, K, temperature, humidity, ph, rainfall, label`

The `label` column contains the crop name. If your dataset uses `crop` or `crop_name` as the target column, the app attempts to recognize it.

## Important notes

- Dashboard charts use the real CSV data once the file is added. Without the CSV, the dashboard displays setup guidance instead of fabricated statistics.
- If `models/crop_model.pkl` exists, the app loads it. Otherwise, it trains a Random Forest model from the CSV when you first submit the recommendation form.
- The displayed model score, when available, is a score on the dataset supplied to the app, not an independent test-set accuracy. For a formal project report, evaluate with a train/test split.
- Use model recommendations as decision support, not a substitute for local agronomist advice.
- For deployment, set a secure `SECRET_KEY`, use production hosting settings, and avoid committing sensitive data.
