# NCAA March Machine Learning Mania 2026 

**Target Metric:** Logarithmic Loss (Log Loss)

## Project Architecture
This repository contains a proprietary machine learning pipeline designed to predict the probability of hypothetical NCAA basketball matchups. It strictly enforces temporal data boundaries and symmetric target generation to prevent data leakage and positional bias.

### 1. Feature Engineering: The Four Factors (`src/features.py`)
Raw counting stats (total points, total rebounds) are discarded due to varying game paces. The pipeline engineers Dean Oliver's "Four Factors" as vectorized Pandas operations to capture fundamental possession efficiency:

1. **Effective Field Goal Percentage (eFG%)**: `(FGM + 0.5 * FGM3) / FGA`
2. **Turnover Rate (TO_Rate)**: `TO / Possessions`
   * *Estimated Possessions*: `FGA - OR + TO + (0.475 * FTA)`
3. **Offensive Rebounding Percentage (OR%)**: `Team_OR / (Team_OR + Opp_DR)`
4. **Free Throw Rate (FT_Rate)**: `FTM / FGA`

### 2. Temporal Leakage Prevention (Anti-Time-Travel)
In time-series forecasting, calculating a standard season-long average leaks future game outcomes into past training rows. This engine calculates historical rolling averages using a partitioned `.expanding().mean().shift(1)` operation.
* **Mechanism**: Grouped strictly by `Season` and `TeamID`, the pipeline aggregates metrics chronologically and shifts them down by one row using `.transform()`. 
* **Result**: A team's feature vector for Game `N` strictly contains the cumulative average of Games `1` through `N-1`. Future telemetry is permanently quarantined.

### 3. Symmetric Target Matrix Generation (`src/train.py`)
Raw Kaggle box scores inherently leak the target variable by explicitly separating columns into "Winner" and "Loser". If fed directly, the model memorizes positional bias. 
* **The Coin Flip Mask**: The pipeline uses a 50/50 randomized Numpy mask (`np.random.rand < 0.5`) to dynamically assign the winning and losing teams to generic `Team_1` and `Team_2` columns.
* **Pure Differentials**: Instead of feeding absolute stats, the pipeline calculates the statistical delta (`Team_1 Stat - Team_2 Stat`). The model learns a generic, position-agnostic function: `f(Delta_eFG%, Delta_TO_Rate...) -> P(Win)`.

### 4. GPU-Accelerated XGBoost Engine (`src/model.py`)
The predictive engine is an XGBoost Classifier optimized for tabular data and GPU execution.
* **Hyperparameters**: `n_estimators=1000`, `learning_rate=0.05`, `max_depth=5`.
* **Hardware Acceleration**: Utilizes `device='cuda'` and `tree_method='hist'` for highly optimized binning and rapid parallel processing.
* **Validation**: The model trains on deep historical seasons and uses the most recent completed season as a holdout validation set with `early_stopping_rounds=50` to prevent overfitting.

### 5. Tournament Inference & Prediction (`src/predict.py`)
To generate the final Kaggle submission, the script processes the Stage 2 hypothetical matchups (132,133 combinations). 
* It isolates the final regular-season cumulative stats for the 2026 teams.
* Computes the exact `Delta_` features expected by the model.
* Passes the inference matrix through the compiled `.pkl` engine using `.predict_proba()` to generate the final probabilistic forecasts.

---

## Execution Pipeline

To run this architecture end-to-end, ensure the Kaggle dataset is placed in `data/raw/` and execute the following sequence:

```bash
# 1. Process raw play-by-play telemetry into advanced metrics
python src/features.py

# 2. Build the symmetric, randomized training matrix
python src/train.py

# 3. Train the XGBoost classifier (Outputs to models/xgb_engine.pkl)
python src/model.py

# 4. Generate the final tournament probabilities
python src/predict.py
