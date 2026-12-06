from pathlib import Path
import time, json, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score
import sklearn
DATA_DIR = Path('.')
if not (DATA_DIR/'mon_features.csv').exists() and '__file__' in globals():
    DATA_DIR = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent if '__file__' in globals() else Path('rf_results')
OUT.mkdir(exist_ok=True)
SEED = 42
mon = pd.read_csv(DATA_DIR/'mon_features.csv')
unmon = pd.read_csv(DATA_DIR/'unmon_features.csv')
assert mon.columns.equals(unmon.columns)
shared = pd.concat([mon, unmon], ignore_index=True).set_index('sample_id', verify_integrity=True)
features = [c for c in shared.columns if c != 'label']
assert len(features) == 190
train, test = [pd.read_csv(DATA_DIR/f'openworld_{part}.csv').set_index('sample_id', verify_integrity=True) for part in ['train','test']]
assert train.index.intersection(test.index).empty
assert set(train.index) | set(test.index) == set(shared.index)
for frame, part in [(train,'train'), (test,'test')]:
    assert frame.label.eq(shared.loc[frame.index,'label']).all()
    assert frame.split.eq(part).all()
    assert frame.binary_y.eq(frame.label.ne(-1).astype(int)).all()
X = shared[features].replace([np.inf,-np.inf],np.nan).fillna(0.0)
for mode,scenario,n_estimators in [('cw','Closed-world',200),('ow','Open-world multi-class',100)]:
    if len(sys.argv)>1 and sys.argv[1] in ['cw','ow'] and sys.argv[1]!=mode: continue
    closed = mode=='cw'
    a,b = (train[train.label.ne(-1)],test[test.label.ne(-1)]) if closed else (train,test)
    Xtr,Xte = X.loc[a.index],X.loc[b.index]
    ytr,yte = a.label,b.label
    start = time.perf_counter()
    # Feature selection on training rows only, matching original RF procedure.
    scaler = StandardScaler().fit(Xtr)
    selector = RandomForestClassifier(n_estimators=20,criterion='entropy',random_state=SEED,n_jobs=-1)
    selector.fit(scaler.transform(Xtr),ytr)
    importance = pd.Series(selector.feature_importances_,index=features).sort_values(ascending=False)
    cols = importance.head(20).index.tolist()
    importance.rename('importance').to_csv(OUT/f'rf_{mode}_feature_importance.csv')
    scaler_final = StandardScaler().fit(Xtr[cols])
    model = RandomForestClassifier(n_estimators=n_estimators,criterion='gini',random_state=SEED,n_jobs=-1)
    model.fit(scaler_final.transform(Xtr[cols]),ytr)
    fit_seconds = time.perf_counter()-start
    pred = model.predict(scaler_final.transform(Xte[cols]))
    row = dict(scenario=scenario,n_train=len(a),n_test=len(b),classes=len(model.classes_),features=20,n_estimators=n_estimators,criterion='gini',accuracy=accuracy_score(yte,pred),macro_f1=f1_score(yte,pred,average='macro'),fit_seconds=fit_seconds,selected_features=cols,sklearn=sklearn.__version__,seed=SEED)
    predictions = pd.DataFrame({'sample_id':b.index,'y_true':yte.to_numpy(),'y_pred':pred})
    if not closed:
        score = 1-model.predict_proba(scaler_final.transform(Xte[cols]))[:,list(model.classes_).index(-1)]
        yt,yp = yte.ne(-1).to_numpy(),pred!=-1
        tn,fp,fn,tp = confusion_matrix(yt,yp,labels=[False,True]).ravel()
        row.update(tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),tpr=tp/(tp+fn),fpr=fp/(fp+tn),precision=tp/(tp+fp),binary_f1=f1_score(yt,yp),roc_auc=roc_auc_score(yt,score))
        predictions['score_monitored']=score
    predictions.to_csv(OUT/f'rf_{mode}_predictions.csv',index=False)
    print(json.dumps(row,ensure_ascii=False),flush=True)
    (OUT/f'rf_{mode}_results.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
