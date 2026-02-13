import datetime as dt

import pandas as pd
import streamlit as st

from app_state import UPLOAD_DIR, ensure_data_dirs, render_nav, save_uploaded_file


ensure_data_dirs()
render_nav()
st.title("Upload")
st.caption("Upload training files and review existing datasets.")

uploaded = st.file_uploader(
    "Upload training file (text; one training example per line)",
    type=["txt", "csv", "md"],
    accept_multiple_files=False,
)

if uploaded is not None:
    destination = save_uploaded_file(uploaded.name, uploaded.getbuffer())
    st.success(f"Saved file to {destination}")

files = sorted(UPLOAD_DIR.glob("*"))
if files:
    table = pd.DataFrame(
        [
            {
                "file": p.name,
                "size_kb": round(p.stat().st_size / 1024, 2),
                "modified": dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            }
            for p in files
        ]
    )
    st.subheader("Uploaded Files")
    st.dataframe(table, use_container_width=True, hide_index=True)
else:
    st.info("No files uploaded yet.")
