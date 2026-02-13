# MicroGPT Streamlit App

This app wraps a minimal microGPT-style train/inference loop in a Streamlit UI with four sections:

1. Upload training files
2. Train a model from any uploaded file
3. Run inference with sample count + temperature and store daily CSV logs
4. View previous runs and open detailed records

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Storage layout

- `data/uploads/`: uploaded training files
- `data/models/`: trained model artifacts (`.pkl`)
- `data/runs/YYYY-MM-DD.csv`: daily generation run index
- `data/run_details/<run_id>.json`: per-run detailed samples
