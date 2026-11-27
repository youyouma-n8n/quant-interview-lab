## Purpose

Displays clean institutional author attribution (`Josh Zhou @ UChicago`) in the Streamlit application header, sidebar footer, and repository README without altering quantitative engine or coaching behavior.

## ADDED Requirements

### Requirement: Main header author caption across all views
The Streamlit application SHALL render an understated caption `Created by **Josh Zhou @ UChicago**` directly beneath the main application title on both `Market-Making Arena` and `Monte Carlo Probability Lab` views.

#### Scenario: Attribution caption visible in Market-Making Arena and Monte Carlo Lab
- **WHEN** a user opens either `Market-Making Arena` or `Monte Carlo Probability Lab`
- **THEN** the caption `Created by **Josh Zhou @ UChicago**` appears directly beneath the main header title

### Requirement: Sidebar footer author attribution
The Streamlit sidebar SHALL render a horizontal divider below the `AI Coach Settings (Optional)` expander followed by `Built by Josh Zhou @ UChicago` without overlapping or disrupting existing sidebar controls.

#### Scenario: Sidebar footer displays attribution below AI Coach Settings
- **WHEN** the application renders the sidebar
- **THEN** a divider and `Built by Josh Zhou @ UChicago` appear cleanly at the bottom of the sidebar beneath `AI Coach Settings (Optional)`

### Requirement: Repository README author attribution
`README.md` SHALL include `**Author:** Josh Zhou @ UChicago` near the top of the document immediately below the project title/overview.

#### Scenario: README displays author line at the top
- **WHEN** a visitor views `README.md` on GitHub
- **THEN** `**Author:** Josh Zhou @ UChicago` appears prominently near the top beneath the title/overview
