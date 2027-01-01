"""AgriPrice LK — local Streamlit application. Run from the project root."""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.app_inference import load_bundle, build_features, history_window, infer, explain
from src.preprocess import period_label

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/processed'
RESULTS = ROOT / 'results'
GREEN, BLUE, ORANGE = '#16765E', '#4075B5', '#C66B37'
PAGES = ['Overview', 'Price forecasting', 'Historical analysis', 'Model performance', 'Explainability', 'About & dataset']

st.set_page_config(page_title='AgriPrice LK | Vegetable price intelligence', page_icon='🌱', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1300px; padding-top: 2.1rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid #d5e2d9;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #dce8e0; border-radius: 13px; padding: 16px;}
.agri-hero {background:#153d32;color:#fff;border-radius:18px;padding:25px 30px;margin:0 0 22px;}
.agri-hero h1 {color:#fff;font-size:2rem;margin:0;padding:0;}
.agri-hero p {color:#c9e3d5;margin:.5rem 0 0;}
</style>''', unsafe_allow_html=True)

@st.cache_data
def read_csv(path, modified):
    return pd.read_csv(path)

@st.cache_resource
def cached_model(path, modified):
    return load_bundle(path)


def csv(path):
    return read_csv(str(path), path.stat().st_mtime_ns)


def plot(fig):
    fig.update_layout(template='plotly_white', margin=dict(l=15,r=15,t=40,b=15),
        font=dict(color='#19372D'), paper_bgcolor='#FFFFFF', plot_bgcolor='#FFFFFF',
        legend_title_text='', hovermode='closest')
    st.plotly_chart(fig, use_container_width=True)


def table(frame):
    st.dataframe(frame.round(3), hide_index=True, use_container_width=True)


def money(value):
    return f'Rs. {value:,.2f}'


def show_local(bundle, X, target, title='Why this forecast?'):
    final, change, base, contributions = explain(bundle, X)
    p = float(X.current_price.iloc[0])
    f, delta, b = float(final[0]), float(change[0]), float(base[0])
    st.subheader(title)
    a,c,d = st.columns(3)
    a.metric('Current observed / entered price', money(p))
    c.metric('Predicted next-period price', money(f), f'{delta:+.2f} LKR/kg', delta_color='off')
    d.metric('Predicted change', f'{delta/p*100:+.2f}%')
    st.caption(f'Target: {target} • LKR/kg • Point forecast, not a guaranteed market price.')
    if f <= 0:
        st.warning('The unconstrained model produced a non-positive forecast. Do not use it as a realistic price.')
    row = contributions.iloc[0].sort_values(key=abs, ascending=False)
    fig = go.Figure(go.Bar(x=row.values, y=row.index, orientation='h',
        marker_color=[ORANGE if v>0 else BLUE for v in row.values],
        hovertemplate='%{y}: %{x:+.3f} LKR/kg<extra></extra>'))
    fig.update_yaxes(autorange='reversed'); fig.update_xaxes(title='SHAP contribution to price adjustment (LKR/kg)', zeroline=True)
    fig.update_layout(height=420, title='Individual feature contributions')
    plot(fig)
    st.write(f'**Forecast reconstruction:** {p:,.2f} (current price) + {b:+.4f} (expected adjustment) + {row.sum():+.4f} (SHAP contributions) = **{f:,.2f} LKR/kg**.')
    st.caption('Orange increases and blue decreases the model adjustment relative to its reference. SHAP explains model behaviour, not market causation or prediction uncertainty.')
    with st.expander('Inspect all 11 model inputs and SHAP values'):
        table(pd.DataFrame({'Feature': row.index, 'Value': [str(X.iloc[0][k]) for k in row.index], 'SHAP (LKR/kg)': row.values}))
    return f


def main():
    st.sidebar.title('🌱 AgriPrice LK')
    st.sidebar.caption('Colombo District • Retail prices')
    page = st.sidebar.radio('Navigation', PAGES, label_visibility='collapsed', key='nav')
    st.sidebar.divider()
    st.sidebar.caption('Classical machine learning · CatBoost Change · DCS reporting periods')
    st.markdown('<div class="agri-hero"><h1>AgriPrice LK</h1><p>Vegetable price intelligence for Sri Lanka &nbsp; / &nbsp; One reporting period ahead</p></div>', unsafe_allow_html=True)
    try:
        history = csv(DATA / 'vegetable_prices_clean.csv')
        model_path = ROOT / 'models/catboost_model.pkl'
        bundle = cached_model(str(model_path), model_path.stat().st_mtime_ns)
        latest = csv(DATA / 'latest_forecast_inputs.csv')
        metrics = csv(RESULTS / 'test_metrics.csv')
        vegetables = sorted(history.vegetable.unique())
        if set(latest.vegetable) != set(vegetables) or latest.vegetable.duplicated().any() or latest.period.nunique()!=1 or latest.target_period.nunique()!=1 or latest.period.iloc[0] != bundle['trained_through'] or history.period_id.max()!=latest.period_id.iloc[0]:
            raise ValueError('Historical data, latest forecast inputs and trained model are not aligned. Re-run Phases 2–3.')
        chosen = metrics.loc[metrics.model.eq(bundle['model_name'])].iloc[0]
    except (FileNotFoundError, ValueError, KeyError, IndexError) as exc:
        st.error(f'Project artifacts are missing or inconsistent: {exc}')
        st.info('Merge Phase 5 into the existing repository and run the Phase 2 and 3 scripts first.')
        st.stop()
    st.sidebar.caption(f"Model trained through {bundle['trained_through']}")
    st.sidebar.caption(f"Latest available forecast: {latest.target_period.iloc[0]}")
    if page == 'Overview':
        st.header('Market overview')
        st.caption('Historical snapshot, not a live market feed. Forecasts are generated by the saved model on each app run.')
        forecast, change = infer(bundle, latest)
        q = latest[['vegetable','current_price','target_period']].copy()
        q['Forecast (LKR/kg)'] = forecast; q['Change (LKR/kg)'] = change
        a,b,c,d = st.columns(4)
        a.metric('Vegetables', len(vegetables)); b.metric('Historical observations', f'{len(history):,}')
        c.metric('Test MAE', money(chosen.MAE)); d.metric('Test MAPE', f'{chosen.MAPE_pct:.2f}%')
        st.subheader(f'Forecast board · {latest.target_period.iloc[0]}')
        q = q.rename(columns={'vegetable':'Vegetable','current_price':'Current (LKR/kg)','target_period':'Target'})
        long = q.melt(id_vars='Vegetable',value_vars=['Current (LKR/kg)','Forecast (LKR/kg)'],var_name='Series',value_name='Price')
        fig = px.bar(long,x='Vegetable',y='Price',color='Series',barmode='group',color_discrete_sequence=[BLUE,GREEN],labels={'Price':'LKR/kg'})
        fig.update_layout(height=420); plot(fig); table(q)
        st.download_button('Download forecast board (CSV)',q.to_csv(index=False),'agriprice_forecasts.csv','text/csv')
    elif page == 'Price forecasting':
        st.header('Forecast a vegetable')
        vegetable = st.selectbox('Vegetable', vegetables, index=vegetables.index('Carrot') if 'Carrot' in vegetables else 0, key='forecast_veg')
        mode = st.radio('Input mode', ['Latest historical prices','Manual price inputs'], horizontal=True, key='mode')
        window = history_window(history,vegetable)
        p = window.price_lkr_per_kg.to_numpy(dtype=float)
        year,month,week = (int(window.iloc[0][k]) for k in ['year','month','week_of_month'])
        if mode == 'Manual price inputs':
            st.caption('Enter four consecutive DCS reporting-period average prices (not individual shop prices).')
            # Reset default prices on a vegetable change, not on every rerun.
            a,b,c = st.columns(3)
            year = int(a.number_input('Origin year',min_value=year,max_value=2100,value=year,step=1,key=f'year_{vegetable}'))
            month = b.selectbox('Origin month',range(1,13),index=month-1,key=f'month_{vegetable}')
            week = c.selectbox('Origin reporting week',range(1,5),index=week-1,key=f'week_{vegetable}')
            cols=st.columns(4)
            p = [col.number_input(label,min_value=0.01,value=float(val),step=10.,format='%.2f',key=f'price_{vegetable}_{i}') for i,(col,label,val) in enumerate(zip(cols,['Current price','Lag 1 price','Lag 2 price','Lag 3 price'],p))]
            from src.preprocess import period_id
            origin = period_id(year,month,week)
            if origin < history.period_id.max():
                st.warning('Origin precedes the deployment training cutoff; choose the cutoff or a later period for a genuine forward forecast. Historical test results are on the Model performance page.')
                st.stop()
            bounds = history.loc[history.vegetable.eq(vegetable),'price_lkr_per_kg']
            if min(p)<bounds.min() or max(p)>bounds.max():
                st.warning('At least one entered price is outside the observed historical range for this vegetable. The model may extrapolate poorly.')
            st.caption('Manual prices and dates are user-supplied scenarios, not verified market observations.')
        else:
            table(window[['period','price_lkr_per_kg']].rename(columns={'period':'Reporting period','price_lkr_per_kg':'Observed price (LKR/kg)'}))
        X,target=build_features(vegetable,year,month,week,p)
        # A widget rerun performs inference using current inputs; no static forecast lookup.
        show_local(bundle,X,target,'Live CatBoost forecast')
        if mode == 'Latest historical prices':
            st.caption('Uses the last four recorded DCS periods. No newer market data is fetched.')
        f,delta=infer(bundle,X)
        export = pd.DataFrame([{'vegetable':vegetable,'input_mode':mode,'target_period':target,'current_price':p[0],'forecast_lkr_per_kg':f[0],'predicted_change':delta[0]}])
        st.download_button('Download this forecast (CSV)',export.to_csv(index=False),'agriprice_forecast.csv','text/csv')
    elif page == 'Historical analysis':
        st.header('Historical price analysis')
        sel=st.multiselect('Vegetables',vegetables,default=[x for x in ['Carrot','Cucumber','Green Chillies'] if x in vegetables])
        years=sorted(history.year.unique()); interval=st.select_slider('Years',options=years,value=(years[0],years[-1]))
        q=history.loc[history.vegetable.isin(sel)&history.year.between(*interval)].sort_values('period_id')
        if q.empty:
            st.info('Select at least one vegetable.'); return
        st.caption('DCS reporting periods (four per month), not ISO calendar weeks. Descriptive view may include the held-out test period.')
        fig=px.line(q,x='period',y='price_lkr_per_kg',color='vegetable',labels={'period':'DCS reporting period','price_lkr_per_kg':'LKR/kg'},color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_xaxes(type='category',categoryorder='array',categoryarray=q.period.drop_duplicates().tolist(),nticks=12); fig.update_layout(height=420); plot(fig)
        stat=q.groupby('vegetable').price_lkr_per_kg.agg(['count','mean','min','max','std']).reset_index(); stat['CV (%)']=100*stat['std']/stat['mean']; table(stat)
        month=q.groupby(['month','vegetable'],as_index=False).price_lkr_per_kg.mean()
        fig=px.line(month,x='month',y='price_lkr_per_kg',color='vegetable',markers=True,labels={'month':'Month','price_lkr_per_kg':'Average LKR/kg'}); fig.update_xaxes(dtick=1); plot(fig)
        st.caption('Monthly averages are descriptive; they do not establish causal seasonality.')
    elif page == 'Model performance':
        st.header('Held-out model evaluation')
        st.caption('July–December 2026 · 360 test targets · evaluation model trained only through June 2026. Deployment model was subsequently refitted.')
        a,b,c,d=st.columns(4); a.metric('MAE',money(chosen.MAE)); b.metric('RMSE',money(chosen.RMSE)); c.metric('R²',f'{chosen.R2:.4f}'); d.metric('MAPE',f'{chosen.MAPE_pct:.2f}%')
        baseline=metrics.loc[metrics.model.eq('Persistence')].iloc[0]
        st.write(f'CatBoost Change reduced test MAE by **{100*(baseline.MAE-chosen.MAE)/baseline.MAE:.2f}%** versus persistence. Statistical significance was not established.')
        table(metrics.sort_values('MAE'))
        fig=px.bar(metrics.sort_values('MAE',ascending=False),x='MAE',y='model',orientation='h',color='model',color_discrete_map={'CatBoost Change':GREEN},labels={'MAE':'MAE (LKR/kg)','model':'Model'}); fig.update_layout(showlegend=False); plot(fig)
        q=csv(RESULTS/'test_predictions.csv'); veg=st.selectbox('Inspect test forecasts',vegetables,index=vegetables.index('Carrot'),key='test_veg')
        s=q.loc[q.vegetable.eq(veg)&q.model.eq('CatBoost Change')].sort_values('target_period_id')
        chart=s.rename(columns={'actual':'Actual','prediction':'CatBoost Change','current_price':'Persistence'}).melt(id_vars='target_period',value_vars=['Actual','CatBoost Change','Persistence'],var_name='Series',value_name='Price')
        fig=px.line(chart,x='target_period',y='Price',color='Series',markers=True,color_discrete_sequence=[GREEN,ORANGE,BLUE],labels={'target_period':'Target period','Price':'LKR/kg'}); plot(fig)
        st.subheader('Errors by vegetable'); v=csv(RESULTS/'test_metrics_by_vegetable.csv'); v=v.loc[v.model.isin(['CatBoost Change','Persistence'])]; fig=px.bar(v,x='MAE',y='vegetable',color='model',orientation='h',barmode='group',color_discrete_sequence=[BLUE,GREEN],labels={'MAE':'MAE (LKR/kg)'}); fig.update_layout(height=540); plot(fig)
        st.caption('R² measures variation relative to a constant benchmark; it is not classification accuracy.')
    elif page == 'Explainability':
        st.header('Understand the model')
        st.caption('Global results: held-out evaluation model. Local results: deployment model, using the latest forecast inputs.')
        glob=csv(RESULTS/'shap/global_shap_importance.csv').sort_values('mean_abs_shap')
        fig=px.bar(glob,x='mean_abs_shap',y='feature',orientation='h',labels={'mean_abs_shap':'Mean absolute SHAP (LKR/kg)','feature':'Feature'},color_discrete_sequence=[GREEN]); fig.update_layout(height=410); plot(fig)
        st.write('SHAP attributes the learned **price adjustment**, not the current price added directly to the model output.')
        if (RESULTS/'figures/shap_beeswarm.png').exists():
            with st.expander('Held-out SHAP beeswarm plot'):
                st.image(str(RESULTS/'figures/shap_beeswarm.png'))
                st.caption('Each dot represents a held-out observation. Horizontal position indicates signed attribution.')
        veg=st.selectbox('Explain a latest forecast',vegetables,index=vegetables.index('Carrot'),key='shap_veg')
        row=latest.loc[latest.vegetable.eq(veg)]; show_local(bundle,row,row.target_period.iloc[0])
    else:
        st.header('About the project')
        st.write('AgriPrice LK forecasts the next DCS reporting-period average vegetable retail price for the main markets in Colombo District using classical machine learning.')
        st.markdown('**Source:** [Department of Census and Statistics — Sri Lanka](https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices).')
        st.write(f'Historical coverage: {history.period.min()} to {history.period.max()}. {len(history):,} observations, {len(vegetables)} vegetable varieties.')
        st.write('One missing reporting period was recovered using verified figures from two consecutive source reports. Chronological train/validation/test splits and expanding-window tuning were used.')
        st.write('CatBoost predicts the next price minus the current price, then the current price is added back. Only historical prices and calendar information are used.')
        st.write('Limitations: Colombo District only, three historical years, no weather or supply features, modest improvement over persistence, no calibrated prediction intervals, and no real-time market feed.')
        st.json(bundle['params'])
        st.caption('Public redistribution of the dataset and data-derived artifacts should follow applicable DCS terms. The app is intended for local academic demonstration.')
    st.divider(); st.caption('AgriPrice LK · CM4371 Machine Learning & Pattern Recognition · Academic forecasting prototype')

if __name__ == '__main__':
    main()
