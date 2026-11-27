## Why

Club members and external visitors opening the Quant Market-Making & Probability Simulation Trainer should immediately see clean, institutional creator attribution (**Josh Zhou @ UChicago**) across both the Streamlit UI and repository documentation without cluttering the trading interface.

## What Changes

- Render `st.caption("Created by **Josh Zhou @ UChicago**")` directly beneath the main application title in `quant-interview-lab/app.py` so it appears cleanly on both `Market-Making Arena` and `Monte Carlo Probability Lab` views.
- Add `st.sidebar.divider()` followed by `Built by Josh Zhou @ UChicago` at the bottom of `st.sidebar` below the `AI Coach Settings (Optional)` expander in `quant-interview-lab/app.py`.
- Add `**Author:** Josh Zhou @ UChicago` near the top of `README.md` directly below the project title/overview.

## Capabilities

### New Capabilities
- `author-attribution`: Subtle institutional creator attribution (`Josh Zhou @ UChicago`) rendered in the Streamlit main header caption, sidebar footer, and `README.md`.

### Modified Capabilities
<!-- No archived base specs exist in openspec/specs/ yet. -->

## Impact

- **Modified Code**: `quant-interview-lab/app.py`, `README.md`, and headless UI assertions in `quant-interview-lab/tests/test_app_ui.py`.
- **Unchanged Systems**: Zero changes to `engine/`, `coach/`, challenge seed hashing, or cloud fallback behavior.
