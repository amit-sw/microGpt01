import streamlit as st

from app_state import ensure_data_dirs, render_nav


ensure_data_dirs()
st.set_page_config(page_title="MicroGPT Studio", layout="wide")
render_nav()

st.title("MicroGPT Studio")
st.subheader("A tiny GPT playground built on Karpathy's microGPT concept")

st.markdown(
    """
    **Acknowledgement**

    This app is inspired by Andrej Karpathy's microGPT write-up:
    [microgpt (Feb 12, 2026)](https://karpathy.github.io/2026/02/12/microgpt/).
    """
)

st.markdown(
    """
    **What this app does**

    - Upload and manage training text files.
    - Train compact character-level GPT models.
    - Run temperature-controlled sampling with multiple outputs.
    - Log inference runs daily and inspect detailed run records.
    - Explain the core engine implementation step by step.
    """
)

st.markdown(
    """
    **How to use**

    1. Go to **Upload** and add a training text file (one sample per line).
    2. Open **Train**, choose the dataset, tune steps/block size, and train a model.
    3. Open **Run**, choose a model, set sample count and temperature, then generate.
    4. Open **View** to inspect run history and click into run details.
    5. Open **Explanation** for a detailed code walkthrough of `microgpt_engine.py`.
    """
)

st.markdown("**Quick Navigation**")
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.page_link("pages/1_Upload.py", label="Upload")
with c2:
    st.page_link("pages/2_Train.py", label="Train")
with c3:
    st.page_link("pages/3_Run.py", label="Run")
with c4:
    st.page_link("pages/4_View.py", label="View")
with c5:
    st.page_link("pages/5_Explanation.py", label="Explanation")
