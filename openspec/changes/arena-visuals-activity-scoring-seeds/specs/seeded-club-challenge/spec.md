## Purpose

Provides deterministic string-seeded club challenge sessions so multiple participants can compete on identical hidden true values, mid-game Bayesian clues, and counterparty order flow across devices.

## ADDED Requirements

### Requirement: Deterministic string challenge seed normalization and hashing
The market-making engine SHALL accept an optional string `challenge_seed` when creating a session, normalize non-blank seeds by stripping surrounding whitespace and converting to uppercase, auto-generate a shareable alphanumeric seed code (such as `MC-8421`) when blank or omitted, and convert the active seed string into a deterministic 32-bit integer RNG seed via SHA-256 (`int(hashlib.sha256(seed.encode()).hexdigest(), 16) % (2**32)`).

#### Scenario: Custom club challenge seed is normalized and hashed deterministically
- **WHEN** two sessions are initialized with the same `scenario_id` and `challenge_seed` differing only by casing or leading/trailing spaces (e.g. `" maroon-01 "` and `"MAROON-01"`)
- **THEN** both sessions record `challenge_seed == "MAROON-01"`
- **AND** both sessions derive the exact same 32-bit SHA-256 integer seed

#### Scenario: Blank challenge seed generates a shareable code
- **WHEN** a session is initialized with `challenge_seed=None` or an empty/whitespace string
- **THEN** the engine generates a non-empty uppercase seed code in `MC-XXXX` format (6 alphanumeric characters) and exposes it on the session state for display and sharing

### Requirement: End-to-end session reproducibility for identical scenario and seed
A session initialized with a given `(scenario_id, challenge_seed)` SHALL use a dedicated session RNG derived from that seed exclusively for sampling the hidden true value $V$, any mid-game Bayesian/Kalman clues, and all round-by-round counterparty order arrivals.

#### Scenario: Replaying identical quotes under the same seed produces identical markets and outcomes
- **WHEN** two independent sessions are created with the same `scenario_id` and `challenge_seed` (e.g., `"MAROON-01"`) and receive the same sequence of 10 quotes
- **THEN** both sessions sample the exact same hidden true value $V$, identical mid-game Bayesian clues, identical per-round order fills, and identical `final_pnl`

### Requirement: Sidebar challenge seed input and active seed badge
The `Market-Making Arena` sidebar SHALL provide an optional `Challenge Seed (Optional)` text input (with placeholder example `MAROON-01`) and display an `Active Seed: <SEED>` badge showing the active session's reproducible seed code.

#### Scenario: Starting a seeded challenge from the sidebar
- **WHEN** a user enters `"MAROON-01"` in `Challenge Seed (Optional)` and starts or resets a session
- **THEN** the new session initializes with `challenge_seed == "MAROON-01"` and the sidebar displays `Active Seed: MAROON-01`
