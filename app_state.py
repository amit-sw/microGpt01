import csv
import datetime as dt
import json
import uuid
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
MODEL_DIR = BASE_DIR / "data" / "models"
RUN_DIR = BASE_DIR / "data" / "runs"
DETAIL_DIR = BASE_DIR / "data" / "run_details"

RUN_FIELDNAMES = [
    "run_id",
    "timestamp",
    "model",
    "sample_count",
    "temperature",
    "detail_file",
]


def ensure_data_dirs() -> None:
    for d in [UPLOAD_DIR, MODEL_DIR, RUN_DIR, DETAIL_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def save_uploaded_file(name: str, content: bytes) -> Path:
    ensure_data_dirs()
    destination = UPLOAD_DIR / name
    destination.write_bytes(content)
    return destination


def append_run_record(model_name: str, sample_count: int, temperature: float, samples: list[str]) -> tuple[Path, str, Path]:
    ensure_data_dirs()
    run_id = str(uuid.uuid4())
    now = dt.datetime.now()
    day_csv = RUN_DIR / f"{now.strftime('%Y-%m-%d')}.csv"
    detail_path = DETAIL_DIR / f"{run_id}.json"

    detail_payload = {
        "run_id": run_id,
        "timestamp": now.isoformat(),
        "model": model_name,
        "sample_count": sample_count,
        "temperature": temperature,
        "samples": samples,
    }
    detail_path.write_text(json.dumps(detail_payload, indent=2))

    is_new = not day_csv.exists()
    with day_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(
            {
                "run_id": run_id,
                "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                "model": model_name,
                "sample_count": sample_count,
                "temperature": temperature,
                "detail_file": str(detail_path),
            }
        )

    return day_csv, run_id, detail_path


def render_nav() -> None:
    st.sidebar.markdown("### Navigate")
    st.sidebar.page_link("app.py", label="Home")
    st.sidebar.page_link("pages/1_Upload.py", label="Upload")
    st.sidebar.page_link("pages/2_Train.py", label="Train")
    st.sidebar.page_link("pages/3_Run.py", label="Run")
    st.sidebar.page_link("pages/4_View.py", label="View")
    st.sidebar.page_link("pages/5_Explanation.py", label="Explanation")
