## Purpose

Provides lightweight pinned root Python dependencies and an institutional dark-mode Streamlit configuration file so the repository deploys cleanly to Streamlit Community Cloud with zero manual server setup.

## ADDED Requirements

### Requirement: Lightweight pinned root requirements.txt
The repository root SHALL contain `requirements.txt` specifying `streamlit>=1.38.0`, `numpy>=1.26.0`, `pandas>=2.2.0`, `plotly>=5.24.0`, `pydantic>=2.8.0`, and `openai>=1.45.0` (omitting unused heavy dependencies such as `scipy`).

#### Scenario: Root requirements.txt contains exact lightweight package set
- **WHEN** Streamlit Community Cloud reads repository-root `requirements.txt`
- **THEN** it installs the 6 core runtime packages (`streamlit`, `numpy`, `pandas`, `plotly`, `pydantic`, `openai`) at or above the pinned minimum versions

### Requirement: Institutional dark-mode Streamlit configuration
The repository root SHALL contain `.streamlit/config.toml` configuring the dark theme (`base = "dark"`, `primaryColor = "#3B82F6"`, `backgroundColor = "#0E1117"`, `secondaryBackgroundColor = "#161B22"`, `textColor = "#F8FAFC"`) and `[server] headless = true`.

#### Scenario: Streamlit loads dark theme and headless server settings automatically
- **WHEN** the application is launched locally or on Streamlit Community Cloud
- **THEN** Streamlit reads `.streamlit/config.toml` and applies the institutional dark color palette and headless server configuration without errors
