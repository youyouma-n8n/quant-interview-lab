## Purpose

Upgrades the Market-Making Arena with granular per-round execution records, instant toxic/normal round feedback banners, synchronized post-settlement KPIs with quote form locking, a dual-panel Plotly Quote Corridor + Inventory chart, and a live Round-by-Round Trade Tape table.

## ADDED Requirements

### Requirement: Granular per-round execution breakdown and human-readable summary
Each completed round record SHALL store `round_num`, `user_bid`, `user_ask`, `conditional_mean` ($E[V \mid \mathcal{F}_t]$), `noise_bought_lots`, `noise_sold_lots`, `informed_bought_lots`, `informed_sold_lots`, `end_inventory`, `mtm_pnl`, and a human-readable `round_summary_text` describing executed noise and informed fills (tagging toxic informed flow when present, or stating no fills occurred).

#### Scenario: Round with mixed noise and informed fills generates accurate lot breakdown and summary
- **WHEN** noise buyers lift 2 lots at `user_ask` and informed sellers hit 3 lots at `user_bid` in Round 4
- **THEN** the round record records `noise_sold_lots == 2`, `informed_bought_lots == 3`, `noise_bought_lots == 0`, `informed_sold_lots == 0`
- **AND** `round_summary_text` mentions Round 4, the noise ask lifts, and the informed bid hits as toxic flow

#### Scenario: Round with zero fills records empty execution cleanly
- **WHEN** no counterparty orders fill in a round
- **THEN** all four lot counters are `0` and `round_summary_text` clearly states that no fills occurred on the quoted spread

### Requirement: Instant round feedback banner above quote controls
Immediately after a round executes, the Market-Making Arena SHALL display the latest `round_summary_text` directly above the quote form using a warning banner (`st.warning`) when informed (toxic) flow filled on that round and an info banner (`st.info`) otherwise.

#### Scenario: Toxic informed fill triggers warning banner
- **WHEN** the most recent completed round has `informed_bought_lots + informed_sold_lots > 0`
- **THEN** the UI displays the round's `round_summary_text` in a warning banner above the quote form

#### Scenario: Non-toxic round triggers info banner
- **WHEN** the most recent completed round has zero informed fills
- **THEN** the UI displays the round's `round_summary_text` in an info banner above the quote form

### Requirement: Post-settlement KPI synchronization and quote form lock
The session state SHALL expose `is_complete` (True after Round 10 settles), and the Market-Making Arena SHALL immediately synchronize top KPI cards and lock quote submission upon settlement.

#### Scenario: Active mid-game KPI cards and quote form
- **WHEN** `session.is_complete` is `False`
- **THEN** the top 4 KPI cards display `Round (t / 10)`, `Net Inventory`, `Realized Spread Capture`, and `Current MTM PnL`
- **AND** the `Submit Quote` form is visible and interactive

#### Scenario: Settled post-Round-10 KPI cards and form replacement
- **WHEN** Round 10 completes and `session.is_complete` becomes `True`
- **THEN** the top 4 KPI cards immediately switch to `Status: Settled (10/10)`, `Final Net Inventory`, `Total Volume Traded`, and color-coded `Final Settled PnL` (green when `>= 0`, red when `< 0`)
- **AND** the `Submit Quote` form is no longer rendered and is replaced by a prominent `Start New Session / Next Challenge` button

### Requirement: Dual-panel Quote Corridor and Inventory Plotly chart
The Market-Making Arena SHALL render a 2-row shared-X Plotly subplot (`70%` / `30%` row heights) above the settlement/critique area that updates live after each round: Row 1 plots a shaded ribbon between `User Bid` and `User Ask` overlaid with a dashed gold `E[V|F_t]` line and, once settled, a solid horizontal `True Value V` line; Row 2 plots `Cumulative Net Inventory` bars (blue for positive, orange for negative).

#### Scenario: Quote corridor updates mid-game without leaking true value
- **WHEN** Rounds 1 through 9 are in progress (`session.is_complete == False`)
- **THEN** the dual-panel chart plots the Bid/Ask shaded ribbon, `E[V|F_t]` dashed gold line, and blue/orange inventory bars across completed rounds, without displaying the hidden `True Value V` line

#### Scenario: Quote corridor reveals true value line upon settlement
- **WHEN** Round 10 settles (`session.is_complete == True`)
- **THEN** Row 1 overlays the solid horizontal `True Value V` line (green when `final_pnl >= 0`, red when `final_pnl < 0`) across all 10 rounds

### Requirement: Visible Round-by-Round Trade Tape table
The Market-Making Arena SHALL render a compact `st.dataframe` trade tape displaying all completed rounds with columns `Round`, `Bid`, `Ask`, `E[V|F_t]`, `Noise Fills`, `Informed Fills`, `Net Inv`, and `MTM PnL`.

#### Scenario: Trade tape updates live with every completed round
- **WHEN** rounds complete in the Market-Making Arena
- **THEN** the trade tape table displays one row per completed round with exact bid, ask, conditional expectation, noise fill volume/direction, informed fill volume/direction, ending inventory, and MTM PnL
