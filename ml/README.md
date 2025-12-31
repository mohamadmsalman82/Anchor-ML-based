# Anchor ML Components

Quick setup for the Anchor Chrome extension ML stack.

## Setup
1. Create a virtual environment and install deps:
   ```
   pip install -r ml/requirements.txt
   ```
2. Generate synthetic data:
   ```
   python ml/data/synthetic_generator.py
   ```
3. Train models:
   ```
   python ml/training/train_classifier.py
   python ml/training/train_lstm.py
   python ml/training/train_anomaly.py
   ```
4. Run FastAPI server:
   ```
   python ml/inference/serve.py
   ```

## Key Paths
- Data: `ml/data/labeled_sessions.csv`
- Checkpoints: `ml/checkpoints/`
- Metrics: `ml/evaluation/`
- Plots: `ml/evaluation/plots/`

## Testing
```
pytest ml/tests
```

