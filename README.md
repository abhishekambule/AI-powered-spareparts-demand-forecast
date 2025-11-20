# Spare Parts Demand Forecasting & Inventory Optimization

Short: Forecast weekly demand for spare parts and compute safety stock / reorder recommendations.

## Features
- Synthetic dataset generator (`src/generate_data.py`)
- ETL, weekly feature engineering (lags, rolling means)
- RandomForest-based forecasting model (train + save)
- Inventory policy heuristic (safety stock, reorder point, order qty)
- Evaluation script with plots
- CLI prediction script and unit test

## Tech stack
- Python, Pandas, scikit-learn, Matplotlib, Joblib

## Setup
```bash
git clone https://github.com/youruser/spareparts-demand-forecast.git
cd spareparts-demand-forecast
python -m venv .venv
source .venv/bin/activate  # or .\.venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt
```

## Run (happy path)
```bash
python src/generate_data.py
python src/evaluate.py
python src/predict.py --input data/synthetic_spareparts.csv --output outputs/predictions.csv
pytest -q
```

## Expected results
- `outputs/model.joblib` model artifact (after evaluate)
- `outputs/figures/forecast_vs_actual.png`
- `outputs/predictions.csv` with forecasts and inventory suggestions

## Roadmap / Improvements
- Per-SKU hyperparameter tuning
- Probabilistic forecasting (Quantile models)
- Multi-site optimization & supplier lead-time distributions
- Integration with ERP API / real purchase order data

## License
MIT License — see `LICENSE`.
