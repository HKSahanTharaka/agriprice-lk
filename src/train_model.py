"""Chronological baseline comparison and CatBoost tuning for AgriPrice LK."""
from pathlib import Path
from itertools import product
import json, pickle, hashlib, platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import catboost
from catboost import CatBoostRegressor

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'processed'; RESULTS=ROOT/'results'; FIGURES=RESULTS/'figures'; MODELS=ROOT/'models'
FEATURES=['vegetable','current_price','lag_1','lag_2','lag_3','rolling_mean_4','rolling_std_4','price_change_pct','target_month_sin','target_month_cos','target_week_of_month']
TARGET='next_period_price'; SEED=42; THREADS=2
BASELINES=['Persistence','Linear Regression','Random Forest']; ADVANCED=['CatBoost Direct','CatBoost Change']

def load_data():
    df=pd.read_csv(DATA/'ml_dataset.csv').sort_values(['target_period_id','vegetable']).reset_index(drop=True)
    assert not df[FEATURES+[TARGET,'split','period_id','target_period_id']].isna().any().any()
    assert np.isfinite(df[[f for f in FEATURES if f!='vegetable']+[TARGET]].to_numpy()).all()
    assert df[TARGET].gt(0).all() and df.current_price.gt(0).all()
    assert not df.duplicated(['target_period_id','vegetable']).any()
    assert df.target_period_id.eq(df.period_id+1).all()
    assert df.groupby('target_period_id').size().eq(15).all()
    assert df.groupby('target_period_id').vegetable.nunique().eq(15).all()
    assert df.groupby('target_period_id').split.nunique().eq(1).all()
    train,val,test=(df[df.split.eq(s)].copy() for s in ('train','validation','test'))
    assert len(df)==2100 and [len(train),len(val),len(test)]==[1380,360,360]
    assert train.target_period_id.max()<val.target_period_id.min() and val.target_period_id.max()<test.target_period_id.min()
    assert np.array_equal(np.unique(df.target_period_id),np.arange(df.target_period_id.min(),df.target_period_id.max()+1))
    return train,val,test

def period_folds(train):
    """Expanding windows with complete target periods in each fold."""
    periods=np.sort(train.target_period_id.unique()); assert len(periods)==92
    for end in (44,60,76):
        yield train[train.target_period_id.isin(periods[:end])],train[train.target_period_id.isin(periods[end:end+16])]

def build_model(name,params):
    if name=='Persistence': return None
    if name in ('Linear Regression','Random Forest'):
        enc=ColumnTransformer([('veg',OneHotEncoder(handle_unknown='ignore',drop='first'),['vegetable'])],remainder='passthrough')
        reg=LinearRegression() if name=='Linear Regression' else RandomForestRegressor(n_estimators=200,random_state=SEED,n_jobs=THREADS,**params)
        return Pipeline([('encode',enc),('regressor',reg)])
    return CatBoostRegressor(loss_function='RMSE',random_seed=SEED,thread_count=THREADS,cat_features=['vegetable'],one_hot_max_size=15,verbose=False,allow_writing_files=False,**params)

def fit_model(name,params,frame):
    model=build_model(name,params)
    if model is not None:
        y=frame[TARGET]-frame.current_price if name=='CatBoost Change' else frame[TARGET]
        model.fit(frame[FEATURES],y)
    return model

def predict(name,model,frame):
    if name=='Persistence': return frame.current_price.to_numpy(dtype=float)
    p=np.asarray(model.predict(frame[FEATURES]),dtype=float)
    return frame.current_price.to_numpy(dtype=float)+p if name=='CatBoost Change' else p

def metrics(y,p):
    mse=mean_squared_error(y,p)
    return {'MAE':float(mean_absolute_error(y,p)),'MSE':float(mse),'RMSE':float(np.sqrt(mse)),'R2':float(r2_score(y,p)),'MAPE_pct':float(mean_absolute_percentage_error(y,p)*100)}

def candidates(name):
    if name=='Random Forest': return [dict(max_depth=d,min_samples_leaf=l) for d,l in product((5,10,None),(2,5))]
    if name in ADVANCED: return [dict(depth=d,learning_rate=lr,iterations=n,l2_leaf_reg=l2) for d,lr,n,l2 in product((3,5),(.03,.08),(150,350),(3,10))]
    return [{}]

def tune(name,train):
    rows=[]
    for params in candidates(name):
        scores=[]
        for fit,score in period_folds(train):
            model=fit_model(name,params,fit)
            scores.append(mean_absolute_error(score[TARGET],predict(name,model,score)))
        rows.append({'model':name,'params':json.dumps(params,sort_keys=True),**{f'fold_{i+1}_MAE':float(v) for i,v in enumerate(scores)},'mean_CV_MAE':float(np.mean(scores)),'std_CV_MAE':float(np.std(scores))})
    best=min(rows,key=lambda r:r['mean_CV_MAE'])
    print(f'{name}: {best["mean_CV_MAE"]:.3f} CV MAE; {best["params"]}',flush=True)
    return json.loads(best['params']),rows

def save_bundle(path,name,model,params,trained_through,role):
    bundle={'model_name':name,'model':model,'features':FEATURES,'target':TARGET,'prediction_mode':'change' if name=='CatBoost Change' else ('persistence' if name=='Persistence' else 'direct'),'params':params,'trained_through':trained_through,'role':role,'versions':{'python':platform.python_version(),'catboost':catboost.__version__,'scikit-learn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__}}
    with path.open('wb') as f: pickle.dump(bundle,f,protocol=4)
    with path.open('rb') as f: loaded=pickle.load(f)
    assert loaded['model_name']==name and loaded['features']==FEATURES
    return loaded

def draw_figures(comp,preds,perveg,selected,advanced):
    order=comp.sort_values('MAE'); fig,ax=plt.subplots(figsize=(9,4.5)); ax.barh(order.model,order.MAE); ax.invert_yaxis(); ax.set(xlabel='MAE (LKR/kg)',title='Held-out test: one-period-ahead forecasts'); fig.tight_layout(); fig.savefig(FIGURES/'test_model_comparison.png',dpi=160); plt.close(fig)
    for name,filename in [(selected,'selected_actual_vs_predicted'),(advanced,'catboost_actual_vs_predicted')]:
        q=preds[preds.model.eq(name)]; fig,ax=plt.subplots(figsize=(6.5,5.5)); ax.scatter(q.actual,q.prediction,alpha=.6,s=18); lo=min(q.actual.min(),q.prediction.min()); hi=max(q.actual.max(),q.prediction.max()); ax.plot([lo,hi],[lo,hi],'--',label='Perfect prediction'); ax.set(xlabel='Actual (LKR/kg)',ylabel='Predicted (LKR/kg)',title=f'{name}: held-out test'); ax.legend(); fig.tight_layout(); fig.savefig(FIGURES/f'{filename}.png',dpi=160); plt.close(fig)
    q=preds[preds.model.eq(advanced)]; fig,ax=plt.subplots(figsize=(7,4.5)); ax.scatter(q.prediction,q.actual-q.prediction,alpha=.6,s=18); ax.axhline(0,linestyle='--'); ax.set(xlabel='Predicted (LKR/kg)',ylabel='Actual minus predicted (LKR/kg)',title=f'{advanced}: test residuals'); fig.tight_layout(); fig.savefig(FIGURES/'catboost_residuals.png',dpi=160); plt.close(fig)
    q=perveg[perveg.model.isin(['Persistence',advanced])].pivot(index='vegetable',columns='model',values='MAE'); fig,ax=plt.subplots(figsize=(9,6)); q.sort_values(advanced).plot.barh(ax=ax); ax.set(xlabel='MAE (LKR/kg)',title='Test MAE by vegetable'); fig.tight_layout(); fig.savefig(FIGURES/'test_mae_by_vegetable.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for ax,veg in zip(axes,['Carrot','Green Chillies','Cucumber']):
        q=preds[(preds.model.eq(advanced))&(preds.vegetable.eq(veg))].sort_values('target_period_id'); ax.plot(q.target_period,q.actual,label='Actual'); ax.plot(q.target_period,q.prediction,label=advanced); ax.plot(q.target_period,q.current_price,'--',label='Persistence'); ax.set_ylabel('LKR/kg'); ax.set_title(veg); ax.legend(fontsize=8)
    for i,label in enumerate(axes[-1].get_xticklabels()): label.set_visible(i%4==0); label.set_rotation(25)
    fig.tight_layout(); fig.savefig(FIGURES/'test_forecast_trends.png',dpi=160); plt.close(fig)

def main():
    for path in (RESULTS,FIGURES,MODELS): path.mkdir(parents=True,exist_ok=True)
    train,val,test=load_data(); folds=[]
    for i,(fit,score) in enumerate(period_folds(train),1):
        folds.append({'fold':i,'train_start':fit.target_period.iloc[0],'train_end':fit.target_period.iloc[-1],'train_periods':fit.target_period_id.nunique(),'validation_start':score.target_period.iloc[0],'validation_end':score.target_period.iloc[-1],'validation_periods':score.target_period_id.nunique()})
    pd.DataFrame(folds).to_csv(RESULTS/'cv_folds.csv',index=False)
    configs={}; cvrows=[]; validation=[]
    for name in BASELINES+ADVANCED:
        params,rows=tune(name,train); configs[name]=params; cvrows.extend(rows)
        model=fit_model(name,params,train); validation.append({'model':name,**metrics(val[TARGET],predict(name,model,val))})
    pd.DataFrame(cvrows).to_csv(RESULTS/'cv_results.csv',index=False)
    vm=pd.DataFrame(validation).sort_values('MAE'); vm.to_csv(RESULTS/'validation_metrics.csv',index=False)
    selected=vm.iloc[0].model; advanced=vm[vm.model.isin(ADVANCED)].iloc[0].model
    print('Selected before test:',selected,'; advanced:',advanced,flush=True)
    # Freeze selection before evaluating held-out test.
    (RESULTS/'model_selection.json').write_text(json.dumps({'criterion':'validation MAE','selected_model':selected,'selected_catboost':advanced,'parameters':configs},indent=2)+'\n')
    dev=pd.concat([train,val],ignore_index=True); test_metrics=[]; predframes=[]; vegmetrics=[]; fitted={}
    for name in BASELINES+ADVANCED:
        model=fit_model(name,configs[name],dev); fitted[name]=model; p=predict(name,model,test)
        test_metrics.append({'model':name,**metrics(test[TARGET],p)})
        q=test[['target_period','target_period_id','vegetable','current_price']].copy(); q['model']=name; q['actual']=test[TARGET].to_numpy(); q['prediction']=p; q['residual']=q.actual-q.prediction; predframes.append(q)
        for veg,g in q.groupby('vegetable'): vegmetrics.append({'model':name,'vegetable':veg,'n':len(g),**metrics(g.actual,g.prediction)})
    tm=pd.DataFrame(test_metrics); tm.to_csv(RESULTS/'test_metrics.csv',index=False)
    predictions=pd.concat(predframes,ignore_index=True); predictions.to_csv(RESULTS/'test_predictions.csv',index=False)
    perveg=pd.DataFrame(vegmetrics); perveg.to_csv(RESULTS/'test_metrics_by_vegetable.csv',index=False)
    # Separate evaluation artifacts from deployment refits.
    for name,filename in [(selected,'selected_evaluation_model.pkl'),(advanced,'catboost_evaluation_model.pkl')]:
        loaded=save_bundle(MODELS/filename,name,fitted[name],configs[name],dev.target_period.iloc[-1],'evaluation')
        np.testing.assert_allclose(predict(name,loaded['model'],test),predict(name,fitted[name],test))
    all_history=pd.concat([dev,test],ignore_index=True)
    for name,filename in [(selected,'selected_model.pkl'),(advanced,'catboost_model.pkl')]:
        model=fit_model(name,configs[name],all_history)
        loaded=save_bundle(MODELS/filename,name,model,configs[name],all_history.target_period.iloc[-1],'deployment')
        np.testing.assert_allclose(predict(name,loaded['model'],test.head()),predict(name,model,test.head()))
    draw_figures(tm,predictions,perveg,selected,advanced)
    meta={'data_sha256':hashlib.sha256((DATA/'ml_dataset.csv').read_bytes()).hexdigest(),'selection_metric':'validation MAE','selected_model':selected,'selected_catboost':advanced,'cv_candidates':{n:len(candidates(n)) for n in BASELINES+ADVANCED},'validation':vm.to_dict('records'),'test':tm.to_dict('records'),'versions':loaded['versions'],'seed':SEED,'evaluation_training_through':dev.target_period.iloc[-1],'deployment_training_through':all_history.target_period.iloc[-1]}
    (RESULTS/'training_summary.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('\nValidation:\n',vm.to_string(index=False),'\n\nTest:\n',tm.to_string(index=False),flush=True)

if __name__=='__main__': main()
