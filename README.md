# MicroGPT Streamlit App

A multipage Streamlit app wrapping a minimal microGPT-style train/inference loop.

## Pages

- Home: intro, acknowledgement, and usage steps
- Upload: add and review training files
- Train: train a model from uploaded data
- Run: generate samples and persist run logs
- View: inspect run history and open detailed run records
- Explanation: detailed walkthrough of `microgpt_engine.py`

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
