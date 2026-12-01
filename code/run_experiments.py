"""CENG463 reproducible experiments. Test performance is computed only in final_evaluation(); labels also define fixed stratified partitions."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json, time, platform, sys, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn, scipy
from sklearn.base import clone
from sklearn.datasets import load_digits, load_diabetes
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
warnings.filterwarnings('ignore', category=FutureWarning)
ROOT=Path(__file__).resolve().parents[1]; T=ROOT/'results/tables'; F=ROOT/'results/figures'
for p in (T,F,ROOT/'data'): p.mkdir(parents=True,exist_ok=True)
SEED=463; rng=np.random.default_rng(SEED); CV=StratifiedKFold(3,shuffle=True,random_state=SEED)
plt.rcParams.update({'figure.dpi':140,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
S={}
def save(name,rows):
    d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    d.to_csv(T/(name+'.csv'),index=False); return d

def fig(name):
    plt.tight_layout(); plt.savefig(F/(name+'.png'),bbox_inches='tight'); plt.close()
def pipe(model,scale=False):
    steps=[('impute',SimpleImputer(strategy='median',keep_empty_features=True))]
    if scale: steps.append(('scale',MinMaxScaler()))
    return Pipeline(steps+[('model',model)])
def mixed_pipeline(numeric,categorical,model):
    """Reusable alternative for genuinely mixed inputs; not applied to pixel data."""
    prep=ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),categorical)])
    return Pipeline([('preprocess',prep),('model',model)])
def metrics(y,p,proba=None):
    r={'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,average='macro')}
    if proba is not None: r['roc_auc_ovr_macro']=roc_auc_score(y,proba,multi_class='ovr',average='macro')
    return r

def main():
    start=time.time(); digits=load_digits(); X=digits.data; y=digits.target
    reg=load_diabetes(scaled=False); R=reg.data; z=reg.target
    pd.DataFrame(X,columns=digits.feature_names).assign(target=y).to_csv(ROOT/'data/digits.csv',index=False)
    pd.DataFrame(R,columns=reg.feature_names).assign(target=z).to_csv(ROOT/'data/diabetes_raw.csv',index=False)
    idx=np.arange(len(y)); trv,te=train_test_split(idx,test_size=.2,stratify=y,random_state=SEED)
    tr,va=train_test_split(trv,test_size=.25,stratify=y[trv],random_state=SEED)
    rtrv,rte=train_test_split(np.arange(len(z)),test_size=.2,random_state=SEED)
    rtr,rva=train_test_split(rtrv,test_size=.25,random_state=SEED)
    splits={'classification':{'train':tr.tolist(),'validation':va.tolist(),'test':te.tolist()},'regression':{'train':rtr.tolist(),'validation':rva.tolist(),'test':rte.tolist()}}
    (ROOT/'data/splits.json').write_text(json.dumps(splits,indent=2))
    for a,b in ((tr,va),(tr,te),(va,te),(rtr,rva),(rtr,rte),(rva,rte)): assert not set(a)&set(b)
    audit=[]
    for name,A,b,train in [('digits',X,y,tr),('diabetes',R,z,rtr)]:
        audit.append({'dataset':name,'rows':len(A),'features':A.shape[1],'missing':int(np.isnan(A).sum()),'duplicate_predictor_rows':int(pd.DataFrame(A).duplicated().sum()),'constant_features_train':int(np.sum(np.ptp(A[train],axis=0)==0)),'min_target_train':b[train].min(),'max_target_train':b[train].max()})
    save('audit',audit); save('class_counts',[{'class':i,'full':int(sum(y==i)),'train':int(sum(y[tr]==i)),'validation':int(sum(y[va]==i)),'test':int(sum(y[te]==i))} for i in range(10)])
    sampling=[]
    for seed in range(100):
        for strat in (False,True):
            a,b=train_test_split(idx,test_size=.2,stratify=y if strat else None,random_state=seed)
            for part,ids in [('development',a),('test',b)]:
                dev=np.bincount(y[ids],minlength=10)/len(ids)-np.bincount(y,minlength=10)/len(y)
                sampling.append({'seed':seed,'stratified':strat,'partition':part,'max_abs_pp':100*abs(dev).max(),'mean_abs_pp':100*abs(dev).mean()})
    save('sampling_100_seeds',sampling)
    save('sampling_summary',pd.DataFrame(sampling).groupby(['stratified','partition'])[['max_abs_pp','mean_abs_pp']].agg(['mean','max']).reset_index().pipe(lambda d:d.set_axis(['stratified','partition','mean_max_pp','worst_max_pp','mean_mean_pp','worst_mean_pp'],axis=1)))
    # Training-only audits: no held-out target inspection informs design.
    corr=pd.DataFrame(R[rtr],columns=reg.feature_names).corr(); pairs=[]
    for i in range(10):
        for j in range(i+1,10):
            if abs(corr.iloc[i,j])>=.7: pairs.append({'feature1':reg.feature_names[i],'feature2':reg.feature_names[j],'correlation':corr.iloc[i,j]})
    save('high_correlations',pairs)
    q1,q3=np.percentile(R[rtr],[25,75],axis=0); flags=((R[rtr]<q1-1.5*(q3-q1))|(R[rtr]>q3+1.5*(q3-q1))).sum(axis=0)
    save('regression_outliers',[{'feature':n,'iqr_flag_count':int(v)} for n,v in zip(reg.feature_names,flags)])
    plt.hist(z[rtr],bins=20,color='#24577d'); plt.xlabel('Disease progression (dataset score)'); plt.ylabel('Training patients'); fig('target_distribution')
    plt.figure(figsize=(10,2)); ax=plt.gca(); ax.axis('off')
    ax.text(.5,.76,'Raw data → fixed 60 / 20 / 20 split → locked test',ha='center',fontsize=13)
    ax.text(.5,.43,'Training: 3-fold CV with fitted preprocessing inside each fold',ha='center',fontsize=11)
    ax.text(.5,.12,'Validation: errors + robustness + selection → freeze → one test evaluation',ha='center',fontsize=11); fig('protocol')
    specs={
      'Dummy':(pipe(DummyClassifier(strategy='most_frequent')),{}),
      'Logistic':(pipe(LogisticRegression(max_iter=2000,random_state=SEED),True),{'model__C':[.1,1,10],'model__class_weight':[None,'balanced']}),
      'NaiveBayes':(pipe(GaussianNB(),True),{'model__var_smoothing':[1e-9,1e-5,1e-2],'scale':[MinMaxScaler(),StandardScaler()]}),
      'KNN':(pipe(KNeighborsClassifier(),True),{'model__n_neighbors':[3,5,9],'model__weights':['uniform','distance']}),
      'Tree':(pipe(DecisionTreeClassifier(random_state=SEED)),{'model__criterion':['gini','entropy'],'model__max_depth':[5,None],'model__min_samples_leaf':[1,4],'model__ccp_alpha':[0,.003]}),
      'Forest':(pipe(RandomForestClassifier(random_state=SEED,n_jobs=1)),{'model__n_estimators':[50,100],'model__max_depth':[10,None],'model__max_features':['sqrt',.5]}),
      'AdaBoost':(pipe(AdaBoostClassifier(random_state=SEED)),{'model__n_estimators':[40,80],'model__learning_rate':[.1,1.]}),
      'GradientBoost':(pipe(GradientBoostingClassifier(max_depth=2,random_state=SEED)),{'model__n_estimators':[40,80],'model__learning_rate':[.05,.15]})}
    models={}; summaries=[]; configs={}; cv_scores={}; fit_times={}; pred_times={}
    for name,(p,grid) in specs.items():
        print('Classification',name,flush=True); t=time.perf_counter()
        gs=GridSearchCV(p,grid,cv=CV,scoring='f1_macro',n_jobs=1,return_train_score=True,error_score='raise').fit(X[tr],y[tr])
        search_elapsed=time.perf_counter()-t; fit_times[name]=gs.refit_time_; models[name]=gs.best_estimator_; configs[name]={k:str(v) for k,v in gs.best_params_.items()}
        tab=pd.DataFrame(gs.cv_results_); tab['params']=tab['params'].astype(str); save('grid_'+name,tab)
        cv_scores[name]=[float(tab.loc[gs.best_index_,f'split{i}_test_score']) for i in range(3)]
        t=time.perf_counter()
        for _ in range(10): pred=models[name].predict(X[va])
        pred_times[name]=(time.perf_counter()-t)/10/len(va)*1e6
        m=metrics(y[va],pred,models[name].predict_proba(X[va])); m.update(model=name,cv_mean=gs.best_score_,cv_sd=float(np.std(cv_scores[name],ddof=1)),train_macro_f1=f1_score(y[tr],models[name].predict(X[tr]),average='macro'),fit_seconds=gs.refit_time_,search_seconds=search_elapsed,inference_us_per_row=pred_times[name]); summaries.append(m)
        save('validation_per_class_'+name,pd.DataFrame(classification_report(y[va],pred,output_dict=True,zero_division=0)).T.reset_index(names='class'))
        save('validation_confusion_'+name,pd.DataFrame(confusion_matrix(y[va],pred)).reset_index(names='true_class'))
    summary=save('classification_validation',summaries)
    S['configs']=configs; S['cv_fold_scores']=cv_scores
    (ROOT/'results/search_spaces.json').write_text(json.dumps({n:{k:[str(a) for a in v] for k,v in g.items()} for n,(_,g) in specs.items()},indent=2))
    # Explicit target-derived INVALID feature, only training and validation; no test.
    valid=pipe(DecisionTreeClassifier(random_state=SEED)).fit(X[tr],y[tr]); invalid=clone(valid)
    invalid.fit(np.c_[X[tr],y[tr]],y[tr])
    S['leakage']={'valid_validation_macro_f1':f1_score(y[va],valid.predict(X[va]),average='macro'),'INVALID_target_feature_validation_macro_f1':f1_score(y[va],invalid.predict(np.c_[X[va],y[va]]),average='macro')}
    save('leakage',[S['leakage']])
    # Controlled minority scarcity: same reduced training rows, same validation; only weights vary.
    scarce=np.array([i for i in tr if y[i] not in (8,9) or rng.random()<.25]); imbal=[]
    for weight in (None,'balanced'):
        m=clone(models['Logistic']).set_params(model__class_weight=weight).fit(X[scarce],y[scarce]); p=m.predict(X[va]); cr=classification_report(y[va],p,output_dict=True,zero_division=0)
        imbal.append({'class_weight':str(weight),'train_rows':len(scarce),**metrics(y[va],p),'recall_8':cr['8']['recall'],'recall_9':cr['9']['recall'],'f1_8':cr['8']['f1-score'],'f1_9':cr['9']['f1-score']})
        save('imbalance_per_class_'+str(weight),pd.DataFrame(cr).T.reset_index(names='class'))
    save('imbalance_intervention',imbal); save('imbalance_training_counts',[{'class':c,'count':int(sum(y[scarce]==c))} for c in range(10)])
    # At least ten actual validation errors from a frozen Q2 candidate (NB).
    err_model='NaiveBayes'; p=models[err_model].predict(X[va]); probs=models[err_model].predict_proba(X[va]); errors=np.flatnonzero(p!=y[va]); assert len(errors)>=10
    error_rows=[]; plt.figure(figsize=(10,4))
    for j,k in enumerate(errors[:12]):
        sample=X[va[k]].reshape(8,8); plt.subplot(2,6,j+1); plt.imshow(sample,cmap='gray_r',vmin=0,vmax=16); plt.title(f'id {va[k]}: {y[va[k]]} → {p[k]}',fontsize=8); plt.axis('off')
        error_rows.append({'row_id':int(va[k]),'true':int(y[va[k]]),'predicted':int(p[k]),'confidence':float(probs[k].max()),'ink_sum':float(sample.sum()),'active_pixels':int((sample>0).sum()),'edge_ink':float(sample[:,[0,7]].sum())})
    fig('validation_errors'); save('validation_errors',error_rows); S['error_candidate']=err_model; S['validation_error_total']=len(errors)
    # Small interpretable tree and real observed decision paths.
    small=pipe(DecisionTreeClassifier(max_depth=3,min_samples_leaf=8,random_state=SEED)).fit(X[tr],y[tr]); tree=small['model']
    plt.figure(figsize=(16,6)); plot_tree(tree,feature_names=digits.feature_names,filled=True,rounded=True,fontsize=6); fig('small_tree')
    (ROOT/'results/small_tree_rules.txt').write_text(export_text(tree,feature_names=list(digits.feature_names)))
    leaves=tree.apply(X[tr]); paths=[]
    for leaf in np.unique(leaves)[:3]:
        k=np.flatnonzero(leaves==leaf)[0]; nodes=tree.decision_path(X[tr][k:k+1]).indices; rules=[]
        for n in nodes:
            f=tree.tree_.feature[n]
            if f>=0: rules.append(f'{digits.feature_names[f]} {"<=" if X[tr[k],f]<=tree.tree_.threshold[n] else ">"} {tree.tree_.threshold[n]:.2f}')
        paths.append({'train_row':int(tr[k]),'rules':' AND '.join(rules),'predicted':int(small.predict(X[tr][k:k+1])[0]),'true':int(y[tr[k]])})
    save('tree_paths',paths)
    for name,param in [('Forest','model__n_estimators'),('AdaBoost','model__n_estimators'),('GradientBoost','model__n_estimators')]:
        grid=pd.read_csv(T/('grid_'+name+'.csv')); paramcol='param_'+param
        plt.figure(figsize=(5,3))
        for value_col,label in [('mean_train_score','Training CV'),('mean_test_score','Validation CV')]:
            grouped=grid.groupby(paramcol)[value_col].mean(); plt.plot(grouped.index,grouped.values,'o-',label=label)
        plt.xlabel('Number of estimators (averaged across other grid settings)'); plt.ylabel('Macro-F1'); plt.legend(); fig('complexity_'+name)
    # Raw-pixel permutation on held-out validation. Same representation for built-in importances.
    for name in ['Tree','Forest','AdaBoost','GradientBoost']:
        pi=permutation_importance(models[name],X[va],y[va],scoring='f1_macro',n_repeats=3,random_state=SEED,n_jobs=1)
        save('importance_'+name,[{'pixel':digits.feature_names[i],'builtin':models[name]['model'].feature_importances_[i],'permutation_mean':pi.importances_mean[i],'permutation_sd':pi.importances_std[i]} for i in range(64)])
    imp=pd.read_csv(T/'importance_Forest.csv').nlargest(12,'permutation_mean'); plt.figure(figsize=(7,3)); plt.bar(imp.pixel,imp.permutation_mean,yerr=imp.permutation_sd,color='#24577d'); plt.xticks(rotation=60); plt.ylabel('Validation Macro-F1 decrease'); fig('forest_importance')
    # Q3 regression: fit transformations on raw predictors within each fold.
    rcv=KFold(3,shuffle=True,random_state=SEED); rmodels={}; rsum=[]; rconfigs={}
    rspecs={'Dummy':(pipe(DummyRegressor()),{}),'OLS':(pipe(LinearRegression(),True),{}),'Ridge':(pipe(Ridge(),True),{'model__alpha':[.001,.01,.1,1,10,100]}),'Lasso':(pipe(Lasso(max_iter=30000),True),{'model__alpha':[.001,.01,.1,1,10,30]}),'RegForest':(pipe(RandomForestRegressor(n_estimators=150,random_state=SEED,n_jobs=1)),{'model__max_depth':[3,6,None],'model__min_samples_leaf':[2,8]})}
    for name,(p,g) in rspecs.items():
        print('Regression',name,flush=True); gs=GridSearchCV(p,g,cv=rcv,scoring='neg_root_mean_squared_error',return_train_score=True,n_jobs=1).fit(R[rtr],z[rtr]); rmodels[name]=gs.best_estimator_; rconfigs[name]=gs.best_params_; pred=gs.predict(R[rva]); rsum.append({'model':name,'cv_rmse':-gs.best_score_,'MAE':mean_absolute_error(z[rva],pred),'RMSE':np.sqrt(mean_squared_error(z[rva],pred)),'R2':r2_score(z[rva],pred)})
        tab=pd.DataFrame(gs.cv_results_); tab['params']=tab['params'].astype(str); save('reg_grid_'+name,tab)
    save('regression_validation',rsum); S['regression_configs']=rconfigs
    save('coefficients',[{'feature':reg.feature_names[i],**{n:float(rmodels[n]['model'].coef_[i]) for n in ['OLS','Ridge','Lasso']}} for i in range(10)])
    curve=[]
    for depth in [1,2,3,4,6,10,None]:
        gs=GridSearchCV(pipe(DecisionTreeRegressor(random_state=SEED)),{'model__max_depth':[depth]},cv=rcv,scoring='neg_root_mean_squared_error',return_train_score=True).fit(R[rtr],z[rtr]); curve.append({'depth':str(depth),'train_rmse':-gs.cv_results_['mean_train_score'][0],'cv_rmse':-gs.best_score_})
    curve=save('regression_complexity',curve); plt.figure(figsize=(6,3)); plt.plot(curve.depth,curve.train_rmse,'o-',label='Train'); plt.plot(curve.depth,curve.cv_rmse,'o-',label='CV validation'); plt.ylabel('RMSE (progression score)'); plt.xlabel('Decision tree maximum depth'); plt.legend(); fig('regression_complexity')
    rb=min(rsum,key=lambda r:r['cv_rmse'])['model']; S['regression_selected']=rb; rp=rmodels[rb].predict(R[rva]); residual=z[rva]-rp
    plt.figure(figsize=(9,3)); plt.subplot(1,2,1); plt.scatter(z[rva],rp,s=12); plt.plot([0,350],[0,350],'k--'); plt.xlabel('Actual'); plt.ylabel('Predicted'); plt.subplot(1,2,2); plt.scatter(rp,residual,s=12); plt.axhline(0,color='k',ls='--'); plt.xlabel('Predicted'); plt.ylabel('Residual (actual - prediction)'); fig('regression_diagnostics')
    worst=np.argsort(abs(residual))[-5:][::-1]; save('large_residuals',[{'row_id':int(rva[k]),'actual':z[rva[k]],'predicted':rp[k],'residual':residual[k],**dict(zip(reg.feature_names,R[rva[k]]))} for k in worst])
    # Q5 frozen four candidates; identical noise matrix on identical validation rows.
    candidates=['Logistic','NaiveBayes','KNN','Forest']; noise=rng.normal(size=X[va].shape); robust=[]
    for severity in [0,1,2,4]:
        corrupted=np.clip(X[va]+severity*noise,0,16)
        for name in candidates: robust.append({'model':name,'severity':severity,'macro_f1':f1_score(y[va],models[name].predict(corrupted),average='macro')})
    robust=save('robustness',robust); plt.figure(figsize=(6,3))
    for name in candidates:
        d=robust[robust.model==name]; plt.plot(d.severity,d.macro_f1,'o-',label=name)
    plt.xlabel('Pixel noise standard deviation (0-16 intensity units)'); plt.ylabel('Validation Macro-F1'); plt.legend(); fig('robustness')
    # Paired, observation-level bootstrap; candidate pair fixed in advance.
    pa=models['KNN'].predict(X[va]); pb=models['Logistic'].predict(X[va]); delta=[]; brng=np.random.default_rng(SEED+1)
    for _ in range(2000):
        b=brng.integers(len(va),size=len(va)); delta.append(f1_score(y[va][b],pa[b],average='macro',labels=np.arange(10),zero_division=0)-f1_score(y[va][b],pb[b],average='macro',labels=np.arange(10),zero_division=0))
    S['bootstrap']={'pair':'KNN minus Logistic','resamples':2000,'estimate':f1_score(y[va],pa,average='macro')-f1_score(y[va],pb,average='macro'),'ci_low':float(np.percentile(delta,2.5)),'ci_high':float(np.percentile(delta,97.5))}; save('paired_bootstrap',[S['bootstrap']])
    plt.hist(delta,bins=35,color='#24577d'); plt.axvline(0,color='black'); plt.xlabel('Paired difference in validation Macro-F1: KNN - Logistic'); plt.ylabel('Bootstrap resamples'); fig('bootstrap')
    # Explicit utility rules specified in code before this run; frozen before test.
    subjective={'Logistic':(4,4),'NaiveBayes':(4,5),'KNN':(3,5),'Forest':(2,3)}
    decision=[]
    for name in candidates:
        d=summary[summary.model==name].iloc[0]; interp,impl=subjective[name]
        cost=(1/(1+d.fit_seconds)+1/(1+d.inference_us_per_row/10))/2
        decision.append({'model':name,'performance':float(d.macro_f1),'robustness':float(robust[robust.model==name].macro_f1.mean()),'interpretability':interp/5,'cost':cost,'simplicity':impl/5})
    decision=pd.DataFrame(decision); weights={'default':[.50,.25,.10,.10,.05],'performance_heavy':[.75,.15,.03,.04,.03],'explanation_heavy':[.25,.15,.35,.10,.15],'cost_heavy':[.25,.15,.10,.40,.10],'robustness_heavy':[.25,.55,.05,.10,.05]}; sensitivity=[]
    for scenario,w in weights.items():
        utility=decision.iloc[:,1:].values@np.array(w)
        for name,u in zip(decision.model,utility): sensitivity.append({'scenario':scenario,'model':name,'utility':u,'winner':name==decision.model.iloc[np.argmax(utility)]})
        if scenario=='default': S['selected']=decision.model.iloc[np.argmax(utility)]
    save('selection_criteria',decision); save('selection_sensitivity',sensitivity); S['selection_weights']=weights
    freeze={'seed':SEED,'classification_configs':configs,'regression_configs':rconfigs,'selected_classification':S['selected'],'selected_regression':rb,'selection_weights':weights,'test_policy':'One call per frozen model; train-only fits retained; no test-driven revisions.'}
    (ROOT/'results/frozen_decisions.json').write_text(json.dumps(freeze,indent=2)); print('Decisions frozen; final test evaluation now',flush=True)
    final_evaluation(models,rmodels,X,y,te,R,z,rte)
    # Consolidated confusion matrices for final candidates.
    plt.figure(figsize=(10,8))
    for j,name in enumerate(candidates):
        cm=pd.read_csv(T/('test_confusion_'+name+'.csv')).iloc[:,1:].values; plt.subplot(2,2,j+1); plt.imshow(cm,cmap='Blues'); plt.title(name); plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.xticks(range(10)); plt.yticks(range(10))
    fig('test_confusions')
    # Refresh the illustrative tree with compact, readable node labels.
    import subprocess
    subprocess.run([sys.executable,str(ROOT/'code/plot_small_tree.py')],check=True)
    subprocess.run([sys.executable,str(ROOT/'code/plot_validation_confusions.py')],check=True)
    S['elapsed_seconds']=time.time()-start; S['seed']=SEED; S['split_sizes']={'classification':[len(tr),len(va),len(te)],'regression':[len(rtr),len(rva),len(rte)]}
    S['environment']={'python':sys.version,'platform':platform.platform(),'machine':platform.machine(),'processor':platform.processor(),'logical_cpus':os.cpu_count(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,'threads':1}
    (ROOT/'results/summary.json').write_text(json.dumps(S,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v)))
    print(json.dumps(S,indent=2),flush=True)

def final_evaluation(models,rmodels,X,y,te,R,z,rte):
    rows=[]
    for name,m in models.items():
        p=m.predict(X[te]); proba=m.predict_proba(X[te]); rows.append({'model':name,**metrics(y[te],p,proba)})
        save('test_per_class_'+name,pd.DataFrame(classification_report(y[te],p,output_dict=True,zero_division=0)).T.reset_index(names='class'))
        save('test_confusion_'+name,pd.DataFrame(confusion_matrix(y[te],p)).reset_index(names='true_class'))
        save('test_predictions_'+name,{'row_id':te,'actual':y[te],'predicted':p})
    save('classification_test',rows)
    rows=[]
    for name,m in rmodels.items():
        p=m.predict(R[rte]); rows.append({'model':name,'MAE':mean_absolute_error(z[rte],p),'RMSE':np.sqrt(mean_squared_error(z[rte],p)),'R2':r2_score(z[rte],p)})
        save('regression_test_predictions_'+name,{'row_id':rte,'actual':z[rte],'predicted':p})
    save('regression_test',rows)

if __name__=='__main__':
    with threadpool_limits(limits=1): main()
