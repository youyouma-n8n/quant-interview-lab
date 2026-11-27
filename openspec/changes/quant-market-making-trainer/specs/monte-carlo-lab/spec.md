## Purpose

Provides fast vectorized NumPy Monte Carlo simulation engines paired with exact closed-form analytical solutions, convergence curves, and LaTeX derivations for six classic quantitative finance interview probability problems.

## ADDED Requirements

### Requirement: Six built-in probability interview problem solvers
The system SHALL provide interactive vectorized Monte Carlo solvers with closed-form analytical solutions for `gamblers_ruin`, `consecutive_coin_flips`, `broken_stick_triangle`, `secretary_problem`, `penneys_game`, and `dice_max_reroll`.

#### Scenario: Gambler's Ruin asymmetric random walk
- **WHEN** `gamblers_ruin` is run with step-up probability $p$, starting bankroll $i$, and target $N$ ($0 < i < N$)
- **THEN** the solver computes exact ruin probability (handling both $p \ne 0.5$ and $p = 0.5$) alongside empirical ruin probability and expected duration metrics

#### Scenario: Consecutive coin flips expected waiting time
- **WHEN** `consecutive_coin_flips` is run for $k$ consecutive Heads with Heads probability $p$ (default $p = 0.5$)
- **THEN** the analytical value equals $\frac{p^{-k} - 1}{1 - p}$ (which equals $2^{k+1} - 2$ for a fair coin) and matches the simulated empirical mean

#### Scenario: Broken stick triangle probability
- **WHEN** `broken_stick_triangle` is run for two independent uniform break points along a stick
- **THEN** the analytical value equals $0.25$ and matches the simulated fraction of valid triangles

#### Scenario: Secretary problem optimal stopping
- **WHEN** `secretary_problem` is run for $N$ candidates with observation threshold $r$ (defaulting to optimal $r \approx N/e$)
- **THEN** the analytical value equals the exact finite-$N$ success probability $\frac{r}{N} \sum_{j=r+1}^{N} \frac{1}{j-1}$ (approaching $1/e \approx 36.79\%$ as $N$ grows) and matches the simulated empirical selection rate

#### Scenario: Penney's Game non-transitive 3-flip showdown
- **WHEN** `penneys_game` is run with two distinct 3-flip patterns over `{H, T}` (defaulting to Player A `HHT` vs. Player B `THH`)
- **THEN** the analytical value computes the exact win probability via Conway's leading-number algorithm ($75\%$ for `THH` over `HHT`) and matches the simulated win rate

#### Scenario: Dice max reroll optimal stopping
- **WHEN** `dice_max_reroll` is run for a 2-roll or 3-roll (or configurable $K$-roll) die game where the player may keep or reroll
- **THEN** the analytical value equals the exact dynamic programming expected payoff ($4.25$ for 2 rolls, $14/3 \approx 4.6667$ for 3 rolls on a 6-sided die) and matches the simulated optimal-threshold payoff

### Requirement: Standardized Monte Carlo result contract
Every problem solver SHALL return a standardized result dictionary containing `problem_id`, `analytical_value`, `empirical_mean`, `empirical_std`, `abs_error`, `rel_error_pct`, `sample_distribution`, `convergence_steps`, `convergence_means`, and `latex_derivation`.

#### Scenario: Result payload schema and error metrics
- **WHEN** any Monte Carlo solver completes `n_trials` simulations
- **THEN** the returned dictionary contains all 10 required keys with numeric consistency: `abs_error == abs(empirical_mean - analytical_value)` and `rel_error_pct == 100.0 * abs_error / abs(analytical_value)` (when `analytical_value != 0`)
- **AND** `convergence_steps` and `convergence_means` have equal length with strictly increasing trial counts ending at `n_trials`
- **AND** `latex_derivation` is a non-empty LaTeX string documenting the closed-form derivation

### Requirement: Performance and statistical accuracy at 50,000 trials
All six Monte Carlo solvers SHALL execute `n_trials = 50,000` in under 0.5 seconds (targeting under 0.3 seconds) using vectorized NumPy operations and converge within $\pm 1.0\%$ relative error of the closed-form analytical value under default parameters.

#### Scenario: Benchmark runtime and accuracy across all six problems
- **WHEN** each of the 6 problems is executed with default parameters and `n_trials = 50,000`
- **THEN** each problem finishes in under 0.5 seconds on local CPU
- **AND** each problem's `rel_error_pct` is within $1.0\%$ of its exact analytical benchmark
