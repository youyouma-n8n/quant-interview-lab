## 1. Streamlit UI Attribution (`app.py`)

- [x] 1.1 Render `st.caption("Created by **Josh Zhou @ UChicago**")` directly beneath the main application title in `quant-interview-lab/app.py` and add `st.sidebar.divider()` followed by `st.sidebar.caption("Built by Josh Zhou @ UChicago")` below the `AI Coach Settings (Optional)` expander; verify via headless `AppTest` assertions in `quant-interview-lab/tests/test_app_ui.py` across both `Market-Making Arena` and `Monte Carlo Probability Lab` views.

## 2. Documentation Attribution (`README.md`)

- [x] 2.1 Add `**Author:** Josh Zhou @ UChicago` immediately below the title/overview near the top of `README.md`; verify the line is present and properly formatted.

## 3. Verification

- [x] 3.1 Run the full `pytest` suite (`quant-interview-lab/tests`) and confirm 100% pass rate with zero changes to `engine/` or `coach/`.
