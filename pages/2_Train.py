import datetime as dt
import time
from pathlib import Path

import streamlit as st

from app_state import (
    MODEL_DIR,
    UPLOAD_DIR,
    clear_training_job,
    ensure_data_dirs,
    get_training_job,
    render_nav,
    request_training_stop,
    start_training_job,
)
from microgpt_engine import TrainConfig


ensure_data_dirs()
render_nav()
st.title("Train")
st.caption("Choose an uploaded dataset and train a microGPT model.")

uploaded_names = [p.name for p in sorted(UPLOAD_DIR.glob("*"))]
if not uploaded_names:
    st.warning("Upload at least one training file in the Upload page first.")
    st.stop()

c1, c2, c3 = st.columns(3)
with c1:
    selected_file = st.selectbox("Choose input file", uploaded_names)
with c2:
    num_steps = st.number_input("Training steps", min_value=10, max_value=5000, value=400, step=10)
with c3:
    block_size = st.number_input("Block size", min_value=4, max_value=256, value=16, step=1)

default_model_name = f"model_{Path(selected_file).stem}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
selected_file_key = "train_selected_file"
model_name_key = "train_model_output_name"
active_job_key = "train_active_job_id"

if selected_file_key not in st.session_state:
    st.session_state[selected_file_key] = selected_file

if model_name_key not in st.session_state:
    st.session_state[model_name_key] = default_model_name

if st.session_state[selected_file_key] != selected_file:
    st.session_state[selected_file_key] = selected_file
    st.session_state[model_name_key] = default_model_name

model_name = st.text_input("Model output name", key=model_name_key)

if st.button("Training", type="primary"):
    source_path = UPLOAD_DIR / selected_file
    model_path = MODEL_DIR / model_name
    cfg = TrainConfig(num_steps=int(num_steps), block_size=int(block_size))
    job_id = start_training_job(source_path, model_path, cfg)
    st.session_state[active_job_key] = job_id
    st.rerun()


@st.dialog("Training Progress", width="large")
def show_training_dialog(job_id: str):
    job = get_training_job(job_id)
    if job is None:
        st.error("Training job not found.")
        if st.button("Close"):
            st.session_state.pop(active_job_key, None)
            st.rerun()
        return

    epoch_num = f"{job.current_step} / {job.total_steps}"
    c1, c2, c3 = st.columns(3)
    c1.metric("Epoch #", epoch_num)
    c2.metric("Loss", f"{job.current_loss:.6f}" if job.current_step > 0 else "-")
    c3.metric("Total Time (sec)", f"{job.elapsed_sec:.2f}")

    progress_val = 0.0 if job.total_steps == 0 else min(job.current_step / job.total_steps, 1.0)
    st.progress(progress_val)

    if job.status == "running":
        if job.stop_requested:
            st.warning("Early stop requested. Finishing current step and saving model...")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("End Training Early", type="secondary"):
                request_training_stop(job_id)
                st.rerun()
        with b2:
            if st.button("Refresh"):
                st.rerun()
        st.caption("Training is running in the background. Use Refresh to update progress.")
        time.sleep(1)
        st.rerun()
        return

    if job.status == "completed":
        st.success("Training finished and model saved.")
        if job.metadata is not None:
            st.json(job.metadata)
    else:
        st.error(f"Training failed: {job.error}")

    if st.button("Close"):
        clear_training_job(job_id)
        st.session_state.pop(active_job_key, None)
        st.rerun()


active_job_id = st.session_state.get(active_job_key)
if active_job_id:
    show_training_dialog(active_job_id)
