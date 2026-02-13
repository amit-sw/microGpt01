import json

import pandas as pd
import streamlit as st

from app_state import DETAIL_DIR, RUN_DIR, ensure_data_dirs, render_nav


ensure_data_dirs()
render_nav()
st.title("View")
st.caption("Browse prior generation runs and inspect detailed records.")

daily_files = sorted(RUN_DIR.glob("*.csv"), reverse=True)
if not daily_files:
    st.info("No generation runs logged yet.")
    st.stop()

selected_day = st.selectbox("Select day", [p.name for p in daily_files])
selected_path = RUN_DIR / selected_day
hist = pd.read_csv(selected_path)

if hist.empty:
    st.info("No runs for this day.")
    st.stop()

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

query_params = st.query_params
run_id = query_params.get("run_id")
if run_id:
    detail_file = DETAIL_DIR / f"{run_id}.json"
    if detail_file.exists():
        detail = json.loads(detail_file.read_text())
        st.subheader(f"Run Detail: {run_id}")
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
else:
    selected_run_id = st.selectbox("Or select a run id", hist["run_id"].tolist())
    detail_file = DETAIL_DIR / f"{selected_run_id}.json"
    if detail_file.exists():
        detail = json.loads(detail_file.read_text())
        st.subheader(f"Run Detail: {selected_run_id}")
        st.dataframe(
            pd.DataFrame(
                [{"sample_index": i + 1, "text": t} for i, t in enumerate(detail["samples"])]
            ),
            use_container_width=True,
            hide_index=True,
        )
