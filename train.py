"""Reproduce the training, validation and final test experiments."""
from pathlib import Path
import json, hashlib, time
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,brier_score_loss,roc_curve
from features import engineer, RAW, FEATURES, NUM, GRADES
from knn_scratch import ScratchKNN
ROOT=Path(__file__).resolve().parent; R=ROOT/'results'; R.mkdir(exist_ok=True); (ROOT/'models').mkdir(exist_ok=True)
SEED=42; SAMPLE=15000; PRICE_CUTOFF=5000; FN_COST=5; FP_COST=1

def pipeline(model,scale=True,k=None):
    steps=[('impute',SimpleImputer(strategy='median'))]
    if scale: steps.append(('scale',StandardScaler()))
    if k is not None: steps.append(('select',SelectKBest(f_classif,k=k)))
    return Pipeline(steps+[('model',model)])

def metrics(y,p,t=.5):
    pred=(p>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(threshold=float(t),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),roc_auc=roc_auc_score(y,p),brier=brier_score_loss(y,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),cost=int(FP_COST*fp+FN_COST*fn))
def saveplot(name):
    plt.tight_layout(); plt.savefig(R/(name+'.png'),dpi=150,bbox_inches='tight'); plt.close()

def main():
    start=time.time(); source=ROOT/'data/diamonds.csv'; raw=pd.read_csv(source)
    clean=raw.drop_duplicates().sample(n=min(SAMPLE,len(raw.drop_duplicates())),random_state=SEED).copy()
    X=engineer(clean); y=(clean.price>=PRICE_CUTOFF).astype(int); groups=pd.util.hash_pandas_object(X,index=False).to_numpy()
    dev,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(X,y,groups))
    a,b=next(StratifiedGroupKFold(4,shuffle=True,random_state=SEED+1).split(X.iloc[dev],y.iloc[dev],groups[dev])); tr,va=dev[a],dev[b]
    assert not (set(groups[tr])&set(groups[va]) or set(groups[tr])&set(groups[te]) or set(groups[va])&set(groups[te]))
    xt,xv,xs=[X.iloc[i] for i in [tr,va,te]]; yt,yv,ys=[y.iloc[i] for i in [tr,va,te]]
    cv=list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED+2).split(xt,yt,groups[tr]))
    pd.concat([pd.DataFrame({'original_row':X.iloc[i].index,'split':n}) for i,n in [(tr,'train'),(va,'validation'),(te,'test')]]).to_csv(R/'split_indices.csv',index=False)
    q1,q3=xt.quantile(.25),xt.quantile(.75); iqr=q3-q1
    pd.DataFrame({'missing_train':xt.isna().sum(),'min_train':xt.min(),'max_train':xt.max(),'iqr_outliers_train':((xt<q1-1.5*iqr)|(xt>q3+1.5*iqr)).sum()}).to_csv(R/'feature_audit.csv')
    summary={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'original_rows':len(raw),'original_missing':int(raw.isna().sum().sum()),'exact_duplicate_rows':int(raw.duplicated().sum()),'nonpositive_dimension_rows':int((raw[['x','y','z']]<=0).any(axis=1).sum()),'sample_rows':len(X),'identical_feature_rows_in_sample':int(X.duplicated().sum()),'train_missing_after_cleaning':int(xt.isna().sum().sum()),'splits':{n:{'rows':len(a),'positive':int(a.sum()),'negative':int((1-a).sum())} for n,a in [('train',yt),('validation',yv),('test',ys)]}}
    print('Split/audit',summary,flush=True)
    controls=[]
    for name,est in [('KNN raw',pipeline(KNeighborsClassifier(7),False)),('KNN scaled',pipeline(KNeighborsClassifier(7))),('KNN scaled top 6',pipeline(KNeighborsClassifier(7),k=6))]:
        s=cross_validate(est,xt,yt,cv=cv,scoring=['f1','roc_auc'],return_train_score=True,n_jobs=1)
        controls.append({'experiment':name,**{k:float(np.mean(v)) for k,v in s.items() if 'f1' in k or 'roc_auc' in k}})
    pd.DataFrame(controls).to_csv(R/'controlled.csv',index=False)
    selector=pipeline(KNeighborsClassifier(7),k=6).fit(xt,yt).named_steps['select']; summary['selected_features']=[f for f,b in zip(FEATURES,selector.get_support()) if b]
    pre=pipeline(KNeighborsClassifier(5))[:-1].fit(xt,yt); a=pre.transform(xt); b=pre.transform(xv.iloc[:300]); yy=yt.to_numpy()
    scratch=ScratchKNN(5).fit(a,yy); lib=KNeighborsClassifier(5,algorithm='brute').fit(a,yy)
    sp=scratch.predict_proba(b); lp=lib.predict_proba(b); d,idx=lib.kneighbors(b,n_neighbors=6); tie=np.isclose(d[:,4],d[:,5],rtol=1e-9,atol=1e-9)
    match=np.all(np.isclose(sp,lp),axis=1); summary['scratch']={'samples':len(b),'probability_matches':int(match.sum()),'prediction_matches':int((scratch.predict(b)==lib.predict(b)).sum()),'boundary_ties':int(tie.sum()),'non_tied_matches':int(match[~tie].sum()),'non_tied_samples':int((~tie).sum())}; assert match[~tie].all()
    pd.DataFrame({'actual':yv.iloc[:300].to_numpy(),'scratch_score':sp[:,1],'library_score':lp[:,1],'boundary_tie':tie}).to_csv(R/'scratch_verification.csv',index=False)
    configs={
      'Baseline':(DummyClassifier(strategy='most_frequent'),{},False),
      'KNN':(KNeighborsClassifier(),{'model__n_neighbors':[1,3,7,15,35,75]},True),
      'Naive Bayes':(GaussianNB(),{'model__var_smoothing':[1e-11,1e-9,1e-6,1e-3]},True),
      'Decision Tree':(DecisionTreeClassifier(random_state=SEED),{'model__max_depth':[1,3,5,8,12,None],'model__min_samples_leaf':[1,10]},False),
      'Random Forest':(RandomForestClassifier(n_estimators=60,random_state=SEED,n_jobs=2),{'model__max_depth':[6,12,None],'model__min_samples_leaf':[1,5]},False),
      'Logistic Regression':(LogisticRegression(max_iter=1500,random_state=SEED),{'model__C':[.01,.1,1,10]},True)}
    fitted={}; choices=[]; grids=[]; threshold_rows=[]; validation_rows=[]
    for name,(model,params,scale) in configs.items():
        est=pipeline(model,scale)
        if params:
            search=GridSearchCV(est,params,cv=cv,scoring={'f1':'f1','auc':'roc_auc'},refit='auc',return_train_score=True,n_jobs=1).fit(xt,yt)
            est=search.best_estimator_; best=search.best_params_
            g=pd.DataFrame(search.cv_results_); g.insert(0,'model_name',name); grids.append(g[['model_name','params','mean_train_f1','mean_test_f1','mean_train_auc','mean_test_auc','std_test_auc','rank_test_auc']])
            est=CalibratedClassifierCV(est,method='sigmoid',cv=cv,ensemble=False).fit(xt,yt)
        else: est.fit(xt,yt); best={}
        p=est.predict_proba(xv)[:,1]; fitted[name]=est
        ts=[.5] if name=='Baseline' else np.round(np.arange(.01,1,.01),2)
        trials=[{'model':name,**metrics(yv,p,t)} for t in ts]; threshold_rows.extend(trials)
        opt=min(trials,key=lambda z:(z['cost'],abs(z['threshold']-.5),-z['threshold']))
        validation_rows.append({'model':name,**metrics(yv,p,.5)})
        choices.append({'params':str(best),**opt})
        print(name,best,'validation cost',opt['cost'],'threshold',opt['threshold'],flush=True)
    pd.concat(grids,ignore_index=True).to_csv(R/'cv_trials.csv',index=False)
    pd.DataFrame(threshold_rows).to_csv(R/'threshold_trials.csv',index=False); pd.DataFrame(validation_rows).to_csv(R/'validation_default.csv',index=False); pd.DataFrame(choices).to_csv(R/'validation_selection.csv',index=False)
    winner=min([z for z in choices if z['model']!='Baseline'],key=lambda z:(z['cost'],-z['roc_auc'])); name=winner['model']; t=winner['threshold']; final=fitted[name]; summary.update({'winner':name,'threshold':t,'validation_cost':winner['cost']})
    # No test prediction before this point.
    rows=[]; plt.figure(figsize=(7,4))
    for n,est in fitted.items():
        p=est.predict_proba(xs)[:,1]; rows.append({'model':n,'policy':'default',**metrics(ys,p)}); fpr,tpr,_=roc_curve(ys,p); plt.plot(fpr,tpr,label=n)
    plt.plot([0,1],[0,1],'--',color='gray'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate'); plt.legend(fontsize=7,loc='lower right'); saveplot('roc')
    p=final.predict_proba(xs)[:,1]; chosen=metrics(ys,p,t); rows.append({'model':name,'policy':'selected',**chosen}); pd.DataFrame(rows).to_csv(R/'test_metrics.csv',index=False)
    cm=np.array([[chosen['tn'],chosen['fp']],[chosen['fn'],chosen['tp']]]); plt.figure(figsize=(4.5,3.6)); plt.imshow(cm,cmap='Blues'); plt.xticks([0,1],['Standard','High']); plt.yticks([0,1],['Standard','High']); plt.xlabel('Predicted'); plt.ylabel('Actual')
    for i in range(2):
        for j in range(2): plt.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    saveplot('confusion')
    rng=np.random.default_rng(SEED+3); rawtest=clean.iloc[te][RAW].copy(); robust=[]
    for scenario in ['clean','missing 10% cells','noise 0.2 train SD','shift carat +20%','shift grades -1']:
        z=rawtest.copy()
        if scenario.startswith('missing'): z=z.mask(rng.random(z.shape)<.1)
        elif scenario.startswith('noise'):
            for c in NUM: z[c]=(z[c]+rng.normal(0,.2*clean.iloc[tr][c].std(),len(z))).clip(lower=.001)
        elif scenario.startswith('shift carat'): z['carat']*=1.2
        elif scenario.startswith('shift grades'):
            for c,levels in GRADES.items(): z[c]=z[c].map({v:levels[max(i-1,0)] for i,v in enumerate(levels)})
        robust.append({'scenario':scenario,**metrics(ys,final.predict_proba(engineer(z))[:,1],t)})
    pd.DataFrame(robust).to_csv(R/'robustness.csv',index=False)
    pred=p>=t; err=clean.iloc[te][RAW+['price']].copy(); err['actual']=ys.to_numpy(); err['score']=p; err['prediction']=pred.astype(int); err['error']=np.where((pred==1)&(ys.to_numpy()==0),'FP',np.where((pred==0)&(ys.to_numpy()==1),'FN','correct')); err.to_csv(R/'test_predictions.csv',index_label='original_row')
    near=(err.price-PRICE_CUTOFF).abs()<=500; summary['error_analysis']={'near_cutoff_rows':int(near.sum()),'near_cutoff_errors':int((near&(err.error!='correct')).sum()),'other_rows':int((~near).sum()),'other_errors':int((~near&(err.error!='correct')).sum())}
    ct=pd.DataFrame(controls); plt.figure(figsize=(7,3)); plt.bar(ct.experiment,ct.test_f1); plt.ylim(0,1); plt.ylabel('Mean CV F1'); saveplot('scaling_selection')
    g=pd.concat(grids); dt=g[(g.model_name=='Decision Tree') & g.params.astype(str).str.contains("'model__min_samples_leaf': 1}",regex=False)]; plt.figure(figsize=(7,3.2)); plt.plot(range(len(dt)),dt.mean_train_f1,'o-',label='Train'); plt.plot(range(len(dt)),dt.mean_test_f1,'o-',label='CV validation'); plt.xticks(range(len(dt)),['1','3','5','8','12','None']); plt.xlabel('Maximum tree depth'); plt.ylabel('F1'); plt.legend(); saveplot('complexity')
    th=pd.DataFrame(threshold_rows); th=th[th.model==name]; plt.figure(figsize=(7,3)); plt.plot(th.threshold,th.cost); plt.axvline(t,linestyle='--',color='gray',label=f'Chosen {t:.2f}'); plt.xlabel('Threshold'); plt.ylabel('Validation cost'); plt.legend(); saveplot('threshold')
    ro=pd.DataFrame(robust); plt.figure(figsize=(7,3)); plt.barh(ro.scenario,ro.cost); plt.xlabel('Cost units'); saveplot('robustness')
    joblib.dump({'model':final,'name':name,'threshold':t,'features':FEATURES},ROOT/'models/model.joblib'); clean.iloc[va[:3]][RAW].to_csv(R/'example_inputs.csv',index=False)
    summary['runtime_seconds']=round(time.time()-start,2); (R/'summary.json').write_text(json.dumps(summary,indent=2)); print('FINAL',name,t,chosen,'seconds',summary['runtime_seconds'],flush=True)
if __name__=='__main__': main()
