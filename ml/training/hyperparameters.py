"""
Centralized hyperparameter configuration for Anchor ML models.
"""

CLASSIFIER_CONFIG = {
    "architecture": [128, 64, 32],
    "dropout_rates": [0.3, 0.3, 0.2],
    "learning_rate": 0.001,
    "batch_size": 32,
    "epochs": 50,
    "early_stopping_patience": 5,
}


LSTM_CONFIG = {
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.2,
    "sequence_length": 7,
    "learning_rate": 0.001,
    "batch_size": 64,
    "epochs": 100,
}


ANOMALY_CONFIG = {
    "encoder_dims": [6, 12, 8],
    "decoder_dims": [8, 12, 6],
    "dropout": 0.2,
    "learning_rate": 0.0005,
    "batch_size": 32,
    "epochs": 50,
    "threshold_percentile": 95,
}


FEATURE_CONFIG = {
    "domain_categories": [
        "coding",
        "social_media",
        "news",
        "learning",
        "entertainment",
        "productivity_tools",
        "other",
    ],
    "numerical_features": [
        "hour_of_day",
        "session_duration_minutes",
        "tab_switch_rate",
        "idle_rate",
        "domain_diversity",
    ],
    "normalization": "min-max",
}

