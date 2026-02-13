import csv
import datetime as dt
import json
import threading
import time
import uuid
from dataclasses import dataclass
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


@dataclass
class TrainingJob:
    job_id: str
    dataset: str
    model_name: str
    status: str
    total_steps: int
    current_step: int
    current_loss: float
    elapsed_sec: float
    created_at: float
    updated_at: float
    metadata: dict | None = None
    error: str | None = None
    stop_requested: bool = False


_TRAIN_JOBS: dict[str, TrainingJob] = {}
_TRAIN_STOPS: dict[str, threading.Event] = {}
_TRAIN_LOCK = threading.Lock()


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


def start_training_job(dataset_path: Path, model_path: Path, config) -> str:
    from microgpt_engine import train_model

    ensure_data_dirs()
    job_id = str(uuid.uuid4())
    now = time.time()
    stop_event = threading.Event()
    with _TRAIN_LOCK:
        _TRAIN_JOBS[job_id] = TrainingJob(
            job_id=job_id,
            dataset=dataset_path.name,
            model_name=model_path.name,
            status="running",
            total_steps=config.num_steps,
            current_step=0,
            current_loss=0.0,
            elapsed_sec=0.0,
            created_at=now,
            updated_at=now,
        )
        _TRAIN_STOPS[job_id] = stop_event

    def _progress(step: int, total_steps: int, loss: float, elapsed_sec: float) -> None:
        with _TRAIN_LOCK:
            job = _TRAIN_JOBS.get(job_id)
            if job is None:
                return
            job.current_step = step
            job.total_steps = total_steps
            job.current_loss = loss
            job.elapsed_sec = elapsed_sec
            job.updated_at = time.time()

    def _worker() -> None:
        try:
            meta = train_model(
                dataset_path,
                model_path,
                config,
                progress_cb=_progress,
                stop_check=stop_event.is_set,
            )
            with _TRAIN_LOCK:
                job = _TRAIN_JOBS.get(job_id)
                if job is None:
                    return
                job.status = "completed"
                job.metadata = meta
                job.elapsed_sec = meta.get("duration_sec", job.elapsed_sec)
                job.updated_at = time.time()
        except Exception as exc:
            with _TRAIN_LOCK:
                job = _TRAIN_JOBS.get(job_id)
                if job is None:
                    return
                job.status = "failed"
                job.error = str(exc)
                job.updated_at = time.time()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return job_id


def get_training_job(job_id: str) -> TrainingJob | None:
    with _TRAIN_LOCK:
        job = _TRAIN_JOBS.get(job_id)
        if job is None:
            return None
        return TrainingJob(**job.__dict__)


def request_training_stop(job_id: str) -> bool:
    with _TRAIN_LOCK:
        stop_event = _TRAIN_STOPS.get(job_id)
        job = _TRAIN_JOBS.get(job_id)
        if stop_event is None or job is None:
            return False
        stop_event.set()
        job.stop_requested = True
        job.updated_at = time.time()
        return True


def clear_training_job(job_id: str) -> None:
    with _TRAIN_LOCK:
        _TRAIN_JOBS.pop(job_id, None)
        _TRAIN_STOPS.pop(job_id, None)
