## Purpose

Aligns the Market-Making Arena quote submission button flush with the bottom edge of the Bid, Ask, and Max Lot Size numeric inputs across a single horizontal row.

## ADDED Requirements

### Requirement: Bottom-aligned quote submission row
The Market-Making Arena quote form SHALL render the `Bid`, `Ask`, `Max Lot Size`, and `Submit Quote` controls in a single horizontal row with bottom vertical alignment (`vertical_alignment="bottom"`, or a 28px top spacer fallback on older runtimes without `vertical_alignment`), and the `Submit Quote` button SHALL expand to fill its column (`use_container_width=True`).

#### Scenario: Active quote row aligns Submit Quote flush with input bottoms
- **WHEN** an active Market-Making Arena session renders the quote submission form
- **THEN** the column layout uses bottom vertical alignment so the `Submit Quote` button aligns flush with the bottom edge of the `Bid`, `Ask`, and `Max Lot Size` inputs
- **AND** the `Submit Quote` button fills the full width of its column without breaking quote submission or inline validation errors
