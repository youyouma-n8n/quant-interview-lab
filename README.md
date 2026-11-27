# 🚨 Quant Market-Making & Probability Lab

**Author:** Josh Zhou @ UChicago

Hey everyone — ahead of recruiting and mock interview prep, I built an interactive **Quant Trading & Markets Trainer** you can run right in your browser (zero setup required) or locally on your machine.

**Live App:** `[Insert Your Streamlit App URL]`

---

## What’s Inside

- **Market-Making Arena:** Quote 2-way markets (`Bid` / `Ask` / `Max Lot Size`) over 10 rounds against both **noise traders** and **toxic informed flow**, track live **Bayesian / Kalman clue updates** mid-game, and inspect your inventory skew and adverse selection PnL on an interactive dual-panel **Quote Corridor & Net Inventory** chart with a live **Round-by-Round Trade Tape**.
  - **4 Built-In Interview Scenarios:** Combinatorial Dice Sum (`3d6`), Order Statistics (`max(U1..U4)`), Correlated Asset Pair Spread (`X - Y`, $\rho = 0.6$), and Hypergeometric Deck Draw (`10 × Red Cards`).
  - **Optional Local AI Interviewer Coach (Ollama):** Connects to `http://localhost:11434/v1` (`qwen3.8:27b-mlx` default, plus `qwen3.6:35b-mlx`, `gemma4:26b-mlx`, and `gpt-oss:20b`) for Pydantic-validated desk critiques grounded strictly in deterministic session JSON, with a zero-crash deterministic rule-based debrief fallback for cloud deployment or offline use.
- **Monte Carlo Probability Lab:** Run **50,000-trial vectorized NumPy simulations in under a second** across 6 classic quant brainteasers alongside exact closed-form analytical derivations and Law of Large Numbers convergence plots:
  - Gambler’s Ruin (Asymmetric Random Walk)
  - Consecutive Coin Flips (Expected Waiting Time)
  - Broken Stick Triangle Probability
  - Secretary Problem (Optimal Stopping)
  - Penney’s Game (Non-Transitive 3-Flip Showdown)
  - Dice Max Reroll (Optimal Stopping Value)

---

## 🏆 3-Step Weekly Club Challenge Ruleset

### This Week’s Seeded Challenge: `MAROON-01`

Want to see how your desk discipline stacks up against the club? Everyone plays the exact same hidden value $V$, mid-game Bayesian clues, and counterparty order flow:

1. **Load the Challenge Seed:** Open the **Market-Making Arena**, select **Correlated Asset Pair Spread** (or this week's featured scenario), type `MAROON-01` into the **Challenge Seed (Optional)** box in the sidebar, and click **Reset / New Session**.
2. **Provide Real Liquidity (10 Rounds):** Submit your **Bid**, **Ask**, and **Max Lot Size** across all 10 rounds — adjusting your spread and inventory skew as Bayesian signals drop. *(Note: Passive wide-spread dodging is penalized — you must trade at least **12 total lots** across at least **4 active rounds** to avoid liquidity score caps and qualify for the leaderboard.)*
3. **Post Your Settlement Card:** After Round 10 settles, drop a screenshot of your **Final Settled PnL**, **Total Volume Traded**, and **Spread / Inventory Scores** in `#mock-trading` before Friday at 5:00 PM!

---

## Quick Start (Local)

```bash
pip install -r quant-interview-lab/requirements.txt
streamlit run quant-interview-lab/app.py
```

### Deploying on Streamlit Community Cloud

1. Connect this GitHub repository in [Streamlit Community Cloud](https://share.streamlit.io/).
2. Set **Main file path** to `quant-interview-lab/app.py`.
3. Deploy — when Ollama is not running in the cloud environment, the app automatically falls back to the deterministic rule-based interviewer debrief with zero configuration required.

---

## Running Tests

```bash
PYTHONPATH=quant-interview-lab pytest quant-interview-lab/tests -v
```

---

## Project Structure

```text
.
├── README.md
├── quant-interview-lab/
│   ├── app.py                  # Streamlit UI (Market-Making Arena + Monte Carlo Lab)
│   ├── requirements.txt        # Python dependencies
│   ├── engine/
│   │   ├── scenarios.py        # 4 Bayesian/Kalman scenarios + SHA-256 club challenge seeds
│   │   ├── market_sim.py       # 10-round order-book simulator, trade tape & liquidity metrics
│   │   └── monte_carlo.py      # 6 vectorized NumPy Monte Carlo solvers + LaTeX derivations
│   ├── coach/
│   │   └── interviewer.py      # Local Ollama structured coach + deterministic fallback
│   └── tests/                  # Unit, benchmark, coach & headless Streamlit AppTest suite
└── openspec/                   # Spec-driven proposals, capability specs, designs & tasks
```
