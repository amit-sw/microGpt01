import datetime as dt
from pathlib import Path

import streamlit as st

from app_state import MODEL_DIR, UPLOAD_DIR, ensure_data_dirs, render_nav
from microgpt_engine import TrainConfig, train_model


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
