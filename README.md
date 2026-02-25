# NCAA March Machine Learning Mania 2026 
**Target Metric:** Brier Score (MSE of Predicted Probabilities vs Actual Outcomes)

## Project Architecture
This repository contains a proprietary machine learning pipeline designed to predict the probability of hypothetical NCAA basketball matchups. It strictly enforces temporal data boundaries and symmetric target generation to prevent data leakage and positional bias.

### 1. Symmetric Data Loading (`src/data_loader.py`)
Raw Kaggle box scores inherently leak the target variable by explicitly separating columns into "Winner" and "Loser". This pipeline reshapes the wide-format game data into a long-format symmetric matrix. Every single game generates two independent rows from the perspective of both teams:
* `(Team, Opponent, Target=1)`
* `(Opponent, Team, Target=0)`
This guarantees the model learns a generic, position-agnostic function `f(Team, Opponent) -> P(Win)`.

### 2. Feature Engineering: The Four Factors (`src/features.py`)
Raw counting stats (total points, total rebounds) are discarded due to varying game paces. The pipeline engineers Dean Oliver's Four Factors as vectorized Pandas operations to capture fundamental possession efficiency:

1. **Effective Field Goal Percentage (eFG%)**: `(FGM + 0.5 * FGM3) / FGA`
2. **Turnover Rate (TO_Rate)**: `TO / Possessions`
   * *Estimated Possessions*: `FGA - OR + TO + (0.475 * FTA)`
3. **Offensive Rebounding Percentage (OR%)**: `Team_OR / (Team_OR + Opp_DR)`
4. **Free Throw Rate (FT_Rate)**: `FTM / FGA`

### 3. Temporal Leakage Prevention (Anti-Time-Travel)
In time-series forecasting, calculating a standard season-long average leaks future game outcomes into past training rows. This engine calculates historical rolling averages using a partitioned `.expanding().mean().shift(1)` operation.
* **Mechanism**: Grouped strictly by `Season` and `TeamID`, the pipeline aggregates metrics chronologically and shifts them down by one row using `.transform()`. 
* **Result**: A team's feature vector for Game `N` strictly contains the cumulative average of Games `1` through `N-1`. Future telemetry is permanently quarantined.

### 4. Target Matrix Generation (`src/train.py`)
*(To be implemented)*: Joins historical shifted features to the NCAA Tournament compact results using randomized `Team_1` and `Team_2` ordering to generate unbiased training targets.