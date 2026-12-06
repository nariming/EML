from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent # original SVM.ipynb, KNN zip, and split CSVs

def svm_result(i):
    c=json.loads((ROOT/'SVM.ipynb').read_text(encoding='utf-8'))['cells'][i]
    t='\n'.join(''.join(o.get('text',[])) for o in c['outputs'])
    return json.loads(t[t.index('{\n'):])
s1,s2=svm_result(7),svm_result(9)
r1,r2=[json.loads((OUT/f'rf_{mode}_results.json').read_text()) for mode in ['cw','ow']]
with zipfile.ZipFile(ROOT/'KNN_Results_and_Code.zip') as z:
    k=pd.read_csv(z.open('KNN_Results.csv'))
    test=pd.read_csv(ROOT/'openworld_test.csv').set_index('sample_id')
    for i,mode in enumerate(['ClosedWorld','OpenWorld']):
        p=pd.read_csv(z.open(f'KNN_{mode}_Predictions.csv')).set_index('sample_id',verify_integrity=True)
        expected=test[test.label.ne(-1)] if i==0 else test
        assert set(p.index)==set(expected.index)
        assert p.y_true.eq(expected.loc[p.index,'label']).all()
        assert np.isclose(accuracy_score(p.y_true,p.y_pred),k.iloc[i].accuracy)
        assert np.isclose(f1_score(p.y_true,p.y_pred,average='macro'),k.iloc[i].macro_f1)
        if i==1: assert tuple(confusion_matrix(p.y_true.ne(-1),p.y_pred.ne(-1),labels=[False,True]).ravel())==(1918,82,522,3278)
models=['SVM','k-NN','Random Forest']
rows=[]
for i,(scenario,s,r) in enumerate([('Closed-world',s1,r1),('Open-world multi-class',s2,r2)]):
    for j,(acc,f1) in enumerate([(s['test_acc' if i==0 else 'test_acc_96class'],s['test_macro_f1']),(k.iloc[i].accuracy,k.iloc[i].macro_f1),(r['accuracy'],r['macro_f1'])]):
        rows.append([scenario,models[j],190 if j<2 else 20,r['n_train'],r['n_test'],acc,f1])
cls=pd.DataFrame(rows,columns=['Scenario','Model','Features','N_train','N_test','Accuracy','Macro_F1'])
s=s2['mon_vs_unmon_from_multiclass']; ko=k.iloc[1]
det=[]
for model,tp,fp,fn,tn,auc in [('SVM',s['TP'],s['FP'],s['FN'],s['TN'],s['ROC_AUC']),('k-NN',int(ko.tp),int(ko.fp),int(ko.fn),int(ko.tn),np.nan),('Random Forest',r2['tp'],r2['fp'],r2['fn'],r2['tn'],r2['roc_auc'])]:
    det.append([model,tp,fp,fn,tn,tp/(tp+fn),fp/(fp+tn),tp/(tp+fp),2*tp/(2*tp+fp+fn),auc])
det=pd.DataFrame(det,columns=['Model','TP','FP','FN','TN','TPR','FPR','Precision','Binary_F1','ROC_AUC'])
ratios=[1,10,100,1000]
base=pd.DataFrame({'Unmonitored_per_monitored':ratios,**{r.Model:[r.TPR/(r.TPR+x*r.FPR) for x in ratios] for r in det.itertuples()}})
for name,df in [('classification_results',cls),('detection_results',det),('base_rate_results',base)]: df.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def bars(name,title,categories,values):
    fig,ax=plt.subplots(figsize=(10,5.2)); x=np.arange(len(categories)); width=.24
    for j,(model,v) in enumerate(zip(models,values)):
        b=ax.bar(x+(j-1)*width,v,width,label=model);ax.bar_label(b,labels=[f'{i:.2%}' for i in v],padding=4,fontsize=9)
    ax.set_xticks(x,categories);ax.set_ylim(0,1.10);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylabel('Score');ax.set_title(title,pad=16);ax.legend(loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.12));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(OUT/name,bbox_inches='tight',dpi=220);plt.close(fig)
bars('01_classification.png','Classification performance | Common test split',['Closed-world\nAccuracy','Closed-world\nMacro-F1','Open-world\nAccuracy','Open-world\nMacro-F1'],[cls[cls.Model.eq(m)][['Accuracy','Macro_F1']].to_numpy().ravel() for m in models])
bars('02_openworld_detection.png','Open-world detection | Common test split',['TPR','FPR (lower is better)','Precision'],det[['TPR','FPR','Precision']].to_numpy())
fig,ax=plt.subplots(figsize=(8.6,4.8))
for r in det.itertuples():
    x=np.logspace(0,3,201); y=r.TPR/(r.TPR+x*r.FPR); ax.plot(x,y,label=r.Model); ax.scatter(ratios,[r.TPR/(r.TPR+t*r.FPR) for t in ratios])
ax.set_xscale('log');ax.set_ylim(0,1.03);ax.set_xticks(ratios,['1:1','10:1','100:1','1000:1']);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('Unmonitored : monitored');ax.set_ylabel('Estimated precision');ax.set_title('Base-rate sensitivity | Fixed test TPR and FPR');ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'03_base_rate.png',dpi=220);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(10,3.7),layout='constrained')
for ax,r in zip(axes,det.itertuples()):
    a=np.array([[r.TN,r.FP],[r.FN,r.TP]]); ax.imshow(a,cmap='Blues',vmin=0,vmax=3800);ax.set_title(r.Model);ax.set_xticks([0,1],['Unmon.','Mon.']);ax.set_yticks([0,1],['Unmon.','Mon.']);ax.set_xlabel('Predicted')
    for i in range(2):
        for j in range(2):ax.text(j,i,str(a[i,j]),ha='center',va='center',color='white' if a[i,j]>2000 else 'black')
axes[0].set_ylabel('Actual');fig.suptitle('Open-world detection confusion matrices');fig.savefig(OUT/'04_confusion_matrices.png',dpi=220);plt.close(fig)
print(cls.to_string(index=False));print(det.to_string(index=False));print(base.to_string(index=False))
