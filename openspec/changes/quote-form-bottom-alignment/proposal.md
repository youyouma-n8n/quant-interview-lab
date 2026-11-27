## Why

In the Market-Making Arena quote entry form (`quant-interview-lab/app.py`), `st.columns([1.2, 1.2, 1.0, 1.0])` currently uses Streamlit's default top vertical alignment, causing the `Submit Quote` button to sit misaligned beside the `Bid`, `Ask`, and `Max Lot Size` input labels instead of flush with the bottom edge of the input controls. Aligning the quote row cleanly to the bottom improves visual polish and rapid round-by-round usability.

## What Changes

- Update the Market-Making Arena quote form `st.columns(...)` call in `quant-interview-lab/app.py` to set `vertical_alignment="bottom"` (with a spacer fallback only if an older Streamlit runtime lacks `vertical_alignment`).
- Pass `use_container_width=True` to `st.form_submit_button("Submit Quote", use_container_width=True)` so the button stretches cleanly across its column and aligns flush with the bottom edge of the `Bid`, `Ask`, and `Max Lot Size` inputs.

## Capabilities

### New Capabilities
- `quote-form-alignment`: Bottom-aligned layout for the Market-Making Arena quote submission row (`Bid`, `Ask`, `Max Lot Size`, and full-width `Submit Quote` button).

### Modified Capabilities
<!-- No archived base specs exist in openspec/specs/ yet. -->

## Impact

- **Modified Code**: `quant-interview-lab/app.py` (`_render_market_making_arena`, quote `st.form` column layout).
- **Tests**: Verify zero regressions in `quant-interview-lab/tests/test_app_ui.py` and confirm `vertical_alignment="bottom"` and `use_container_width=True` are present on the quote submission row.
- **Dependencies**: None (`streamlit>=1.36.0` already supports `st.columns(..., vertical_alignment="bottom")`).
