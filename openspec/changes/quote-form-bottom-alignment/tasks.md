## 1. Quote Form Alignment (`app.py`)

- [x] 1.1 Update the Market-Making Arena quote form in `quant-interview-lab/app.py` to pass `vertical_alignment="bottom"` to `st.columns([1.2, 1.2, 1.0, 1.0], vertical_alignment="bottom")` (with a `TypeError` fallback inserting `c_btn.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)` above the button for older Streamlit runtimes) and set `use_container_width=True` on `c_btn.form_submit_button("Submit Quote", use_container_width=True)`; verify `app.py` renders without exceptions.

## 2. Verification

- [x] 2.1 Run the full `pytest` suite including `quant-interview-lab/tests/test_app_ui.py` and verify 100% pass rate with quote validation, 10-round progression, and settlement form lock intact.
