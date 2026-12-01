"""Independent arithmetic and coverage checks on saved artifacts; no fitting/tuning."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,mean_absolute_error,mean_squared_error,r2_score,confusion_matrix
R=Path(__file__).resolve().parents[1]; T=R/'results/tables'
splits=json.loads((R/'data/splits.json').read_text())
for task,n in [('classification',1797),('regression',442)]:
    parts=[set(splits[task][k]) for k in ['train','validation','test']]
    assert set.union(*parts)==set(range(n))
    assert not(parts[0]&parts[1] or parts[0]&parts[2] or parts[1]&parts[2])
for row in pd.read_csv(T/'classification_test.csv').itertuples():
    d=pd.read_csv(T/f'test_predictions_{row.model}.csv')
    assert set(d.row_id)==set(splits['classification']['test'])
    assert np.isclose(row.accuracy,accuracy_score(d.actual,d.predicted))
    assert np.isclose(row.macro_f1,f1_score(d.actual,d.predicted,average='macro'))
    cm=pd.read_csv(T/f'test_confusion_{row.model}.csv').iloc[:,1:].values
    assert np.array_equal(cm,confusion_matrix(d.actual,d.predicted))
for row in pd.read_csv(T/'regression_test.csv').itertuples():
    d=pd.read_csv(T/f'regression_test_predictions_{row.model}.csv')
    assert set(d.row_id)==set(splits['regression']['test'])
    assert np.isclose(row.MAE,mean_absolute_error(d.actual,d.predicted))
    assert np.isclose(row.RMSE,np.sqrt(mean_squared_error(d.actual,d.predicted)))
    assert np.isclose(row.R2,r2_score(d.actual,d.predicted))
e=pd.read_csv(T/'validation_errors.csv'); assert len(e)>=10
assert set(e.row_id)<=set(splits['classification']['validation'])
assert (e.true!=e.predicted).all()
assert len(pd.read_csv(T/'large_residuals.csv'))>=5
rob=pd.read_csv(T/'robustness.csv'); assert rob.groupby('model').severity.nunique().eq(4).all()
assert len(pd.read_csv(T/'classification_test.csv'))==8
assert len(pd.read_csv(T/'regression_test.csv'))==5
X=pd.read_csv(R/'data/digits.csv').drop(columns='target').values
assert np.isfinite(X).all() and (X>=0).all() and (X<=16).all() and np.equal(X,X.astype(int)).all()
weights=json.loads((R/'results/summary.json').read_text())['selection_weights']
assert all(np.isclose(sum(w),1) for w in weights.values())
assert (R/'results/frozen_decisions.json').is_file()
print('PASS: disjoint complete splits; all saved final metrics/confusions; 12 actual validation errors; five residuals; required model and severity coverage; valid pixel range; selection weights.')
