from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.explainability import compute_local_feature_contributions
from src.model_retrainer import retrain_candidate_classifier

def test_local_feature_contributions_and_retrainer(tmp_path: Path) -> None:
    base_df = pd.read_csv(next(Path('data/raw').glob('*.csv'))).head(300)
    cols = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    rf = RandomForestClassifier(n_estimators=20, random_state=42)
    rf.fit(base_df[cols], base_df['Machine failure'])
    high_stress = pd.DataFrame([{'Air temperature [K]': 304.0, 'Process temperature [K]': 312.5, 'Rotational speed [rpm]': 1250, 'Torque [Nm]': 68.0, 'Tool wear [min]': 230}])
    contribs = compute_local_feature_contributions(rf, high_stress, base_df, cols)
    assert len(contribs) == 5
    assert contribs[0]['abs_impact'] >= contribs[-1]['abs_impact']
    res = retrain_candidate_classifier(base_df, high_stress, artifact_dir=tmp_path, promote=True)
    assert res['promoted'] is True
    assert Path(res['promoted_artifact']).exists()
    assert 0.0 <= res['validation_roc_auc'] <= 1.0
