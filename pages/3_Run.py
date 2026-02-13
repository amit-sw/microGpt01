import pandas as pd
import streamlit as st

from app_state import MODEL_DIR, append_run_record, ensure_data_dirs, render_nav
from microgpt_engine import generate_samples


ensure_data_dirs()
render_nav()
st.title("Run")
st.caption("Generate samples from a trained model and log each run.")

model_files = [p.name for p in sorted(MODEL_DIR.glob("*.pkl"))]
if not model_files:
    st.warning("Train at least one model in the Train page first.")
    st.stop()

c1, c2, c3 = st.columns(3)
with c1:
    selected_model = st.selectbox("Trained model", model_files)
with c2:
    sample_count = st.number_input("Sample count", min_value=1, max_value=200, value=10, step=1)
with c3:
    temperature = st.number_input("Temperature", min_value=0.05, max_value=2.0, value=0.5, step=0.05)

if st.button("Generate Samples", type="primary"):
    model_path = MODEL_DIR / selected_model
    with st.spinner("Generating samples..."):
        try:
            samples = generate_samples(model_path, int(sample_count), float(temperature))
            st.success("Generation complete")

            df = pd.DataFrame([{"sample_index": i + 1, "text": s} for i, s in enumerate(samples)])
            st.dataframe(df, use_container_width=True, hide_index=True)

            day_csv, run_id, detail_path = append_run_record(
                selected_model,
                int(sample_count),
                float(temperature),
                samples,
            )
            st.info(f"Saved run to {day_csv}")
            st.info(f"Detail record: {detail_path}")
            st.page_link(
                "pages/4_View.py",
                label=f"Open View page for run {run_id}",
            )
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
