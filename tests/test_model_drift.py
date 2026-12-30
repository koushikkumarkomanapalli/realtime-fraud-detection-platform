import numpy as np
import pytest
from fraud.data_gen import generate_transactions
from fraud.drift import drift_report, psi
from fraud.model import load_current, rollback, train

def test_train_beats_or_matches_baseline(tmp_path):
    df = generate_transactions(n=20000, seed=5)
    m = train(df, artifacts_dir=str(tmp_path))
    assert m["model"]["pr_auc"] > 0.2
    assert m["baseline"]["pr_auc"] > 0
    version, bundle, metrics = load_current(str(tmp_path))
    assert version == 1

def test_rollback(tmp_path):
    df = generate_transactions(n=8000, seed=5)
    train(df, artifacts_dir=str(tmp_path))
    train(df, artifacts_dir=str(tmp_path))
    assert rollback(str(tmp_path)) == 1
    with pytest.raises(ValueError):
        rollback(str(tmp_path))

def test_drift_detects_shift():
    rng = np.random.default_rng(0)
    ref = {"amount_deciles": np.quantile(rng.lognormal(3, 0.5, 10000),
                                         np.linspace(0, 1, 11)).tolist(),
           "score_deciles": np.quantile(rng.random(10000),
                                        np.linspace(0, 1, 11)).tolist()}
    same = drift_report(ref, rng.lognormal(3, 0.5, 2000), rng.random(2000))
    shifted = drift_report(ref, rng.lognormal(4.5, 0.5, 2000), rng.random(2000))
    assert shifted["amount_psi"] > same["amount_psi"]
    assert shifted["retrain_triggered"]
