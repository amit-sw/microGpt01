import csv
import datetime as dt
import json
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from microgpt_engine import TrainConfig, generate_samples, load_model, train_model


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
MODEL_DIR = BASE_DIR / "data" / "models"
RUN_DIR = BASE_DIR / "data" / "runs"
DETAIL_DIR = BASE_DIR / "data" / "run_details"

for d in [UPLOAD_DIR, MODEL_DIR, RUN_DIR, DETAIL_DIR]:
    d.mkdir(parents=True, exist_ok=True)


st.set_page_config(page_title="MicroGPT Studio", layout="wide")
st.title("MicroGPT Studio")
st.caption("Upload data, train a tiny GPT model, generate samples, and inspect past runs.")


# Section 1: Upload
st.header("1. Upload")
up_col, list_col = st.columns([1, 1])

with up_col:
    uploaded = st.file_uploader(
        "Upload training file (text; one training doc per line)",
        type=["txt", "csv", "md"],
        accept_multiple_files=False,
    )
    if uploaded is not None:
        destination = UPLOAD_DIR / uploaded.name
        destination.write_bytes(uploaded.getbuffer())
        st.success(f"Saved file to {destination}")

with list_col:
    files = sorted(UPLOAD_DIR.glob("*"))
    if files:
        st.write("Already uploaded files")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "file": p.name,
                        "size_kb": round(p.stat().st_size / 1024, 2),
                        "modified": dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    for p in files
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No files uploaded yet.")


# Section 2: Training
st.header("2. Training")
uploaded_names = [p.name for p in sorted(UPLOAD_DIR.glob("*"))]
if not uploaded_names:
    st.warning("Upload at least one training file to enable training.")
else:
    c1, c2, c3 = st.columns(3)
    with c1:
        selected_file = st.selectbox("Choose input file", uploaded_names)
    with c2:
        num_steps = st.number_input("Training steps", min_value=10, max_value=5000, value=400, step=10)
    with c3:
        block_size = st.number_input("Block size", min_value=4, max_value=256, value=16, step=1)

    model_name = st.text_input(
        "Model output name",
        value=f"model_{Path(selected_file).stem}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl",
    )

    if st.button("Training", type="primary"):
        source_path = UPLOAD_DIR / selected_file
        model_path = MODEL_DIR / model_name

        cfg = TrainConfig(num_steps=int(num_steps), block_size=int(block_size))
        with st.spinner("Training model... this can take a while."):
            try:
                meta = train_model(source_path, model_path, cfg)
                st.success(f"Training complete. Saved model to {model_path}")
                st.json(meta)
            except Exception as exc:
                st.error(f"Training failed: {exc}")


# Section 3: Inference
st.header("3. Inference")
model_files = [p.name for p in sorted(MODEL_DIR.glob("*.pkl"))]
if not model_files:
    st.warning("Train at least one model to enable inference.")
else:
    i1, i2, i3 = st.columns(3)
    with i1:
        selected_model = st.selectbox("Trained model", model_files)
    with i2:
        sample_count = st.number_input("Sample count", min_value=1, max_value=200, value=10, step=1)
    with i3:
        temperature = st.number_input("Temperature", min_value=0.05, max_value=2.0, value=0.5, step=0.05)

    if st.button("Generate Samples"):
        model_path = MODEL_DIR / selected_model
        with st.spinner("Generating samples..."):
            try:
                samples = generate_samples(model_path, int(sample_count), float(temperature))
                st.success("Generation complete")

                df = pd.DataFrame(
                    [{"sample_index": i + 1, "text": s} for i, s in enumerate(samples)]
                )
                st.dataframe(df, use_container_width=True, hide_index=True)

                run_id = str(uuid.uuid4())
                now = dt.datetime.now()
                day_csv = RUN_DIR / f"{now.strftime('%Y-%m-%d')}.csv"
                detail_path = DETAIL_DIR / f"{run_id}.json"

                detail_payload = {
                    "run_id": run_id,
                    "timestamp": now.isoformat(),
                    "model": selected_model,
                    "sample_count": int(sample_count),
                    "temperature": float(temperature),
                    "samples": samples,
                }
                detail_path.write_text(json.dumps(detail_payload, indent=2))

                is_new = not day_csv.exists()
                with day_csv.open("a", newline="") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=[
                            "run_id",
                            "timestamp",
                            "model",
                            "sample_count",
                            "temperature",
                            "detail_file",
                        ],
                    )
                    if is_new:
                        writer.writeheader()
                    writer.writerow(
                        {
                            "run_id": run_id,
                            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                            "model": selected_model,
                            "sample_count": int(sample_count),
                            "temperature": float(temperature),
                            "detail_file": str(detail_path),
                        }
                    )

                st.info(f"Saved run record to {day_csv}")
            except Exception as exc:
                st.error(f"Inference failed: {exc}")


# Section 4: View
st.header("4. View")
daily_files = sorted(RUN_DIR.glob("*.csv"), reverse=True)
if not daily_files:
    st.info("No generation runs logged yet.")
else:
    selected_day = st.selectbox("Select day", [p.name for p in daily_files])
    selected_path = RUN_DIR / selected_day
    hist = pd.read_csv(selected_path)

    if not hist.empty:
        hist_display = hist.copy()
        hist_display["view"] = hist_display["run_id"].apply(lambda rid: f"?run_id={rid}")
        st.dataframe(
            hist_display[["timestamp", "model", "sample_count", "temperature", "run_id", "view"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "view": st.column_config.LinkColumn("Detail Link"),
            },
        )
    else:
        st.info("No runs for this day.")

query_params = st.query_params
run_id = query_params.get("run_id")
if run_id:
    detail_file = DETAIL_DIR / f"{run_id}.json"
    if detail_file.exists():
        st.subheader(f"Run Detail: {run_id}")
        detail = json.loads(detail_file.read_text())
        st.json(
            {
                "timestamp": detail["timestamp"],
                "model": detail["model"],
                "sample_count": detail["sample_count"],
                "temperature": detail["temperature"],
            }
        )
        st.dataframe(
            pd.DataFrame(
                [{"sample_index": i + 1, "text": t} for i, t in enumerate(detail["samples"])]
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning(f"No detail found for run_id={run_id}")
