from pathlib import Path
import hashlib, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title='StudentIQ | Performance Intelligence', page_icon='✦', layout='wide', initial_sidebar_state='expanded')

# ----------------------------- Design system -----------------------------
st.markdown(r'''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#080b13;--panel:#111a2a;--line:rgba(174,190,220,.14);--muted:#91a0b8;--white:#f5f7fc;--violet:#b9a7ff;--mint:#79e2d1}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--white)}
.stApp{background:radial-gradient(ellipse at 78% -10%,rgba(118,83,219,.25),transparent 34%),radial-gradient(ellipse at 4% 48%,rgba(43,150,150,.10),transparent 28%),#080b13}
.block-container{max-width:1540px;padding-top:1.1rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#10182a,#090e18);border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{color:#e8edf8}
.hero{position:relative;overflow:hidden;border:1px solid rgba(185,167,255,.25);border-radius:30px;padding:clamp(28px,4vw,54px);background:linear-gradient(112deg,#121d31 0%,#302957 57%,#17414a 115%);box-shadow:0 25px 90px #0007;margin:8px 0 22px}
.hero:after{content:'✦';position:absolute;right:5%;top:-110px;font-size:330px;color:#fff08;pointer-events:none}
.eyebrow{font-size:10px;letter-spacing:3px;color:#d0c5ff;font-weight:800}.hero h1{font-family:Manrope,sans-serif;font-size:clamp(34px,4.6vw,58px);font-weight:800;line-height:1.04;letter-spacing:-2px;color:#fff;margin:15px 0}.hero p{color:#d0d9ec;font-size:14px;line-height:1.85;max-width:780px;margin:0}.chip{display:inline-block;margin-top:22px;border:1px solid #c4b5fd55;background:#ffffff0d;color:#eee9ff;border-radius:30px;padding:9px 14px;font-size:10px;letter-spacing:1.2px;font-weight:800}
.section-title{font-family:Manrope,sans-serif;font-size:22px;font-weight:800;letter-spacing:-.5px;color:#f5f6ff;margin:8px 0 5px}.section-sub{font-size:12px;color:#9aa8bf;line-height:1.75;margin:0 0 18px}
.kpi{background:linear-gradient(145deg,#17243a,#101827);border:1px solid var(--line);border-radius:19px;padding:19px 20px;min-height:116px;box-shadow:0 12px 35px #0002}.kpi-label{font-size:9px;letter-spacing:1.7px;color:#a7b4ca;font-weight:800}.kpi-value{font-family:Manrope,sans-serif;font-size:28px;font-weight:800;color:#fff;margin-top:10px;letter-spacing:-.7px}.kpi-note{font-size:10px;color:#8998b0;margin-top:3px}
.stTabs [data-baseweb="tab-list"]{gap:7px;background:#101827;padding:7px;border:1px solid var(--line);border-radius:16px}.stTabs [data-baseweb="tab"]{color:#aab7cc;border-radius:11px;padding:11px 17px;font-size:12px}.stTabs [aria-selected="true"]{background:linear-gradient(100deg,#594894,#31566a);color:white}
div[data-testid="stForm"]{background:linear-gradient(145deg,#121e30,#0d1624);border:1px solid rgba(185,167,255,.2);border-radius:23px;padding:24px 26px;box-shadow:0 18px 55px #0003}
.stSelectbox label,.stNumberInput label,.stSlider label{color:#d3dbea!important;font-size:12px!important;font-weight:650!important}.stNumberInput input,.stSelectbox div[data-baseweb="select"]>div{background:#0b1422!important;border-color:#2a3952!important;border-radius:11px!important;color:#f4f6fc!important}
.stButton>button,.stFormSubmitButton>button{background:linear-gradient(100deg,#7660d8,#9a7df3 55%,#419c9a);color:white;border:0;border-radius:12px;font-weight:800;padding:.82rem 1.2rem;box-shadow:0 9px 25px #765fd544}.stButton>button:hover,.stFormSubmitButton>button:hover{color:white;border:0;filter:brightness(1.1)}
.stDownloadButton>button{background:#17243a;color:#eaf0ff;border:1px solid var(--line);border-radius:11px}.stAlert{border-radius:13px}div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:13px}hr{border-color:var(--line)}
.group-head{font-family:Manrope,sans-serif;font-size:13px;font-weight:800;color:#ded6ff;letter-spacing:.5px;padding:11px 0 9px;border-bottom:1px solid #ffffff18;margin:7px 0 14px}.result-card{background:radial-gradient(circle at 90% 5%,#9279db35,transparent 42%),linear-gradient(145deg,#1a2942,#101827);border:1px solid #b9a7ff55;border-radius:25px;padding:29px 30px;min-height:190px}.result-number{font-family:Manrope,sans-serif;font-size:clamp(58px,7vw,82px);line-height:1;font-weight:800;letter-spacing:-4px;color:#d0c2ff}.soft-card{background:linear-gradient(145deg,#121d2e,#0e1725);border:1px solid var(--line);border-radius:19px;padding:20px 22px}.foot{color:#7f8da5;font-size:10px;line-height:1.8}
[data-testid="stMetric"]{background:#121d2e;border:1px solid var(--line);padding:14px 16px;border-radius:15px}
</style>''', unsafe_allow_html=True)

TARGET = 'Exam_Score'
FEATURES = ['Hours_Studied','Attendance','Parental_Involvement','Access_to_Resources','Extracurricular_Activities','Sleep_Hours','Previous_Scores','Motivation_Level','Internet_Access','Tutoring_Sessions','Family_Income','Teacher_Quality','School_Type','Peer_Influence','Physical_Activity','Learning_Disabilities','Parental_Education_Level','Distance_from_Home','Gender']
NUMERIC = ['Hours_Studied','Attendance','Sleep_Hours','Previous_Scores','Tutoring_Sessions','Physical_Activity']
CATEGORICAL = [c for c in FEATURES if c not in NUMERIC]
LABELS = {
 'Hours_Studied':'Hours studied per week','Attendance':'Attendance (%)','Sleep_Hours':'Sleep hours per day','Previous_Scores':'Previous exam score','Tutoring_Sessions':'Tutoring sessions','Physical_Activity':'Physical activity (hours/week)',
 'Parental_Involvement':'Parental involvement','Access_to_Resources':'Access to resources','Extracurricular_Activities':'Extracurricular activities','Motivation_Level':'Motivation level','Internet_Access':'Internet access','Family_Income':'Family income','Teacher_Quality':'Teacher quality','School_Type':'School type','Peer_Influence':'Peer influence','Learning_Disabilities':'Learning disabilities','Parental_Education_Level':'Parental education level','Distance_from_Home':'Distance from home','Gender':'Gender'}

# ----------------------------- Data and model -----------------------------
def load_data(uploaded):
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    else:
        candidates = [Path(__file__).with_name('StudentPerformanceFactors.csv'), Path.cwd()/'StudentPerformanceFactors.csv']
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            return None
        df = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError('Missing required columns: ' + ', '.join(missing))
    df = df[FEATURES + [TARGET]].copy()
    for c in NUMERIC + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    return df

def make_ohe():
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=False)

@st.cache_resource(show_spinner='Training and evaluating the three models…')
def train_models(frame, fingerprint):
    X = frame[FEATURES].copy()
    y = frame[TARGET].copy()
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    numeric_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    categorical_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', make_ohe())])
    preprocessor = ColumnTransformer([('numeric', numeric_pipe, NUMERIC), ('categorical', categorical_pipe, CATEGORICAL)], remainder='drop')
    estimators = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=260, min_samples_leaf=2, max_features=1.0, random_state=42, n_jobs=-1),
        'HistGradientBoosting': HistGradientBoostingRegressor(max_iter=220, learning_rate=.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=42)
    }
    fitted, rows = {}, []
    for name, estimator in estimators.items():
        pipe = Pipeline([('preprocess', preprocessor), ('model', estimator)])
        pipe.fit(x_train, y_train)
        prediction = pipe.predict(x_test)
        fitted[name] = pipe
        rows.append({'Model': name, 'R²': r2_score(y_test, prediction), 'MAE': mean_absolute_error(y_test, prediction), 'RMSE': mean_squared_error(y_test, prediction) ** .5})
    results = pd.DataFrame(rows).sort_values('R²', ascending=False).reset_index(drop=True)
    return fitted, results, len(x_train), len(x_test)

# ----------------------------- Sidebar -----------------------------
st.sidebar.markdown("<div style='font-family:Manrope;font-size:27px;font-weight:800'>✦ StudentIQ</div><div style='font-size:9px;letter-spacing:2px;color:#9aa8bf'>PERFORMANCE INTELLIGENCE</div>", unsafe_allow_html=True)
st.sidebar.markdown('---')
st.sidebar.markdown('**WORKSPACE**')
upload = st.sidebar.file_uploader('Training dataset (CSV)', type=['csv'], help='Historical dataset for analysis and model training. New student details are entered separately in Prediction Studio.')
st.sidebar.caption('The bundled StudentPerformanceFactors.csv loads automatically. Upload another compatible CSV only if you want to replace the training data.')
try:
    data = load_data(upload)
except Exception as exc:
    st.error(f'Dataset could not be loaded: {exc}')
    st.stop()
if data is None:
    st.markdown("<div class='hero'><div class='eyebrow'>STUDENTIQ / PERFORMANCE INTELLIGENCE</div><h1>Understand performance.<br><span style='color:#d0c2ff'>Predict what comes next.</span></h1><p>Place StudentPerformanceFactors.csv beside app.py, or upload it from the sidebar to start.</p></div>", unsafe_allow_html=True)
    st.stop()
if len(data) < 30:
    st.error('At least 30 valid student records are recommended before training the models.')
    st.stop()

fingerprint = hashlib.md5(pd.util.hash_pandas_object(data, index=True).values.tobytes()).hexdigest()
try:
    models, metrics, train_count, test_count = train_models(data, fingerprint)
except Exception as exc:
    st.error(f'Model training failed: {exc}')
    st.exception(exc)
    st.stop()
best_model = str(metrics.iloc[0]['Model'])

# ----------------------------- Header and KPIs -----------------------------
st.markdown("<div class='hero'><div class='eyebrow'>STUDENTIQ &nbsp; / &nbsp; ACADEMIC PERFORMANCE PLATFORM</div><h1>See the patterns.<br><span style='color:#d0c2ff'>Shape the prediction.</span></h1><p>Explore the historical student dataset, understand the factors linked to exam performance, compare three regression models, and create a fresh student profile to estimate an Exam Score.</p><span class='chip'>✦ &nbsp; DATA ANALYTICS &nbsp; · &nbsp; MACHINE LEARNING &nbsp; · &nbsp; STUDENT PREDICTION</span></div>", unsafe_allow_html=True)

kpis = [
 ('STUDENT RECORDS', f'{len(data):,}', 'historical training rows'),
 ('INPUT FEATURES', f'{len(FEATURES)}', 'student characteristics'),
 ('MODELS EVALUATED', '03', 'same 80 / 20 split'),
 ('TOP TEST MODEL', best_model, 'highest test-set R²')]
cols = st.columns(4)
for col, (label, value, note) in zip(cols, kpis):
    with col:
        st.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value' style='font-size:{18 if label=='TOP TEST MODEL' else 29}px'>{value}</div><div class='kpi-note'>{note}</div></div>", unsafe_allow_html=True)
st.write('')

# ----------------------------- Main workspaces -----------------------------
tab_prediction, tab_overview, tab_insights, tab_models, tab_data = st.tabs(['✦  Prediction Studio', '◈  Overview', '⌁  Insights', '◎  Model Lab', '▤  Data Explorer'])

with tab_prediction:
    st.markdown("<div class='section-title'>Build a student profile</div><div class='section-sub'>Enter the details for one student. These inputs are independent from the historical CSV. The Exam Score is generated by the model after you submit.</div>", unsafe_allow_html=True)
    with st.form('student_profile_form', clear_on_submit=False):
        values = {}
        st.markdown("<div class='group-head'>01 &nbsp; ACADEMIC PROFILE</div>", unsafe_allow_html=True)
        a,b,c = st.columns(3)
        with a: values['Hours_Studied'] = st.number_input(LABELS['Hours_Studied'], min_value=0, max_value=100, value=None, step=1, placeholder='Enter hours')
        with b: values['Attendance'] = st.number_input(LABELS['Attendance'], min_value=0, max_value=100, value=None, step=1, placeholder='0–100')
        with c: values['Previous_Scores'] = st.number_input(LABELS['Previous_Scores'], min_value=0, max_value=100, value=None, step=1, placeholder='0–100')
        a,b,c = st.columns(3)
        with a: values['Tutoring_Sessions'] = st.number_input(LABELS['Tutoring_Sessions'], min_value=0, max_value=50, value=None, step=1, placeholder='Number of sessions')
        with b: values['Sleep_Hours'] = st.number_input(LABELS['Sleep_Hours'], min_value=0, max_value=24, value=None, step=1, placeholder='0–24')
        with c: values['Physical_Activity'] = st.number_input(LABELS['Physical_Activity'], min_value=0, max_value=24, value=None, step=1, placeholder='Hours per week')
        st.markdown("<div class='group-head'>02 &nbsp; STUDENT INFORMATION</div>", unsafe_allow_html=True)
        a,b,c = st.columns(3)
        with a: values['Gender'] = st.selectbox(LABELS['Gender'], ['— Select —','Male','Female'])
        with b: values['School_Type'] = st.selectbox(LABELS['School_Type'], ['— Select —','Public','Private'])
        with c: values['Distance_from_Home'] = st.selectbox(LABELS['Distance_from_Home'], ['— Select —','Near','Moderate','Far'])
        st.markdown("<div class='group-head'>03 &nbsp; LEARNING ENVIRONMENT</div>", unsafe_allow_html=True)
        a,b,c = st.columns(3)
        with a: values['Parental_Involvement'] = st.selectbox(LABELS['Parental_Involvement'], ['— Select —','Low','Medium','High'])
        with b: values['Access_to_Resources'] = st.selectbox(LABELS['Access_to_Resources'], ['— Select —','Low','Medium','High'])
        with c: values['Teacher_Quality'] = st.selectbox(LABELS['Teacher_Quality'], ['— Select —','Low','Medium','High'])
        a,b,c = st.columns(3)
        with a: values['Parental_Education_Level'] = st.selectbox(LABELS['Parental_Education_Level'], ['— Select —','High School','College','Postgraduate'])
        with b: values['Family_Income'] = st.selectbox(LABELS['Family_Income'], ['— Select —','Low','Medium','High'])
        with c: values['Peer_Influence'] = st.selectbox(LABELS['Peer_Influence'], ['— Select —','Negative','Neutral','Positive'])
        st.markdown("<div class='group-head'>04 &nbsp; HABITS & SUPPORT</div>", unsafe_allow_html=True)
        a,b,c = st.columns(3)
        with a: values['Motivation_Level'] = st.selectbox(LABELS['Motivation_Level'], ['— Select —','Low','Medium','High'])
        with b: values['Extracurricular_Activities'] = st.selectbox(LABELS['Extracurricular_Activities'], ['— Select —','No','Yes'])
        with c: values['Internet_Access'] = st.selectbox(LABELS['Internet_Access'], ['— Select —','No','Yes'])
        a,b = st.columns(2)
        with a: values['Learning_Disabilities'] = st.selectbox(LABELS['Learning_Disabilities'], ['— Select —','No','Yes'])
        with b: chosen_model = st.selectbox('Prediction model', ['Best-performing model'] + list(models.keys()), help='Best-performing model is selected using the comparison shown in Model Lab.')
        st.write('')
        submitted = st.form_submit_button('✦  GENERATE EXAM SCORE PREDICTION', use_container_width=True)
    if submitted:
        missing = [LABELS[k] for k,v in values.items() if v is None or v == '— Select —']
        if missing:
            st.error('Please complete all student fields before predicting: ' + ', '.join(missing))
        else:
            selected = best_model if chosen_model == 'Best-performing model' else chosen_model
            profile = pd.DataFrame([{c: values[c] for c in FEATURES}], columns=FEATURES)
            predicted = float(models[selected].predict(profile)[0])
            predicted = float(np.clip(predicted, 0, 100))
            st.session_state['last_prediction'] = {'score': predicted, 'model': selected, 'profile': values.copy()}
    if 'last_prediction' in st.session_state:
        result = st.session_state['last_prediction']
        left,right = st.columns([1.05,1])
        with left:
            st.markdown(f"<div class='result-card'><div class='eyebrow'>PREDICTED EXAM SCORE</div><div class='result-number'>{result['score']:.1f}<span style='font-size:22px;color:#91a0b8;letter-spacing:0'> / 100</span></div><p style='color:#aab7cc;font-size:12px;margin:14px 0 0'>Estimated from the student information you entered.</p></div>", unsafe_allow_html=True)
        with right:
            avg = float(data[TARGET].mean())
            st.markdown("<div class='soft-card'>", unsafe_allow_html=True)
            st.markdown('**PREDICTION SUMMARY**')
            st.write(f"**Model used:** {result['model']}")
            st.write(f'**Dataset average:** {avg:.1f}')
            st.write(f"**Difference from average:** {result['score']-avg:+.1f} points")
            st.caption('A statistical estimate based on patterns in the training dataset. It is not a guaranteed exam result.')
            st.markdown('</div>', unsafe_allow_html=True)
        with st.expander('Review submitted student details'):
            st.dataframe(pd.DataFrame([result['profile']]).T.rename(columns={0:'Entered value'}), use_container_width=True)
        if st.button('Clear previous prediction'):
            del st.session_state['last_prediction']
            st.rerun()
    else:
        st.markdown("<div class='soft-card'><span style='color:#cbbfff;font-weight:800'>READY WHEN YOU ARE</span><p style='color:#9aa8bf;margin:7px 0 0;font-size:12px'>Complete the student profile above. No sample student values are pre-filled.</p></div>", unsafe_allow_html=True)

with tab_overview:
    st.markdown("<div class='section-title'>Dataset overview</div><div class='section-sub'>A high-level view of the historical student records used by StudentIQ.</div>", unsafe_allow_html=True)
    avg_score = data[TARGET].mean()
    median_score = data[TARGET].median()
    missing_cells = int(data.isna().sum().sum())
    dup_count = int(data.duplicated().sum())
    a,b,c,d = st.columns(4)
    for col, label, val, helptext in [(a,'AVERAGE EXAM SCORE',f'{avg_score:.1f}','mean target value'),(b,'MEDIAN EXAM SCORE',f'{median_score:.1f}','middle target value'),(c,'MISSING CELLS',f'{missing_cells:,}','after duplicate removal'),(d,'DUPLICATES REMOVED','0','cleaned records')]:
        with col: st.markdown(f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-value'>{val}</div><div class='kpi-note'>{helptext}</div></div>", unsafe_allow_html=True)
    x,y = st.columns(2)
    with x:
        fig = px.histogram(data, x=TARGET, nbins=30, color_discrete_sequence=['#ad98ff'], title='Exam score distribution')
        fig.update_layout(template='plotly_dark', height=350, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=10,r=10,t=50,b=10), xaxis_title='Exam score', yaxis_title='Students')
        st.plotly_chart(fig, use_container_width=True)
    with y:
        gender_summary = data.groupby('Gender', dropna=False)[TARGET].mean().reset_index(name='Average score')
        fig = px.bar(gender_summary, x='Gender', y='Average score', color='Gender', color_discrete_sequence=['#75e2d1','#b9a7ff'], title='Average exam score by gender')
        fig.update_layout(template='plotly_dark', height=350, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=10,r=10,t=50,b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

with tab_insights:
    st.markdown("<div class='section-title'>Explore performance factors</div><div class='section-sub'>Use the controls to investigate how student characteristics relate to historical Exam Scores.</div>", unsafe_allow_html=True)
    factor = st.selectbox('Choose a factor to compare', CATEGORICAL, format_func=lambda x: LABELS.get(x,x))
    grouped = data.groupby(factor, dropna=False)[TARGET].agg(['mean','count']).reset_index().rename(columns={'mean':'Average Exam Score','count':'Students'})
    grouped[factor] = grouped[factor].fillna('Not recorded').astype(str)
    fig = px.bar(grouped, x=factor, y='Average Exam Score', color='Average Exam Score', color_continuous_scale=['#34415f','#8f7bd8','#75e2d1'], hover_data=['Students'], title=f'Average exam score by {LABELS[factor].lower()}')
    fig.update_layout(template='plotly_dark', height=390, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=10,r=10,t=50,b=10), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    x,y = st.columns(2)
    with x:
        fig = px.scatter(data, x='Hours_Studied', y=TARGET, color='Gender', opacity=.65, color_discrete_sequence=['#75e2d1','#b9a7ff'], title='Study hours vs exam score')
        fig.update_layout(template='plotly_dark', height=350, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=10,r=10,t=50,b=10))
        st.plotly_chart(fig, use_container_width=True)
    with y:
        fig = px.scatter(data, x='Attendance', y=TARGET, color='School_Type', opacity=.65, color_discrete_sequence=['#e7c78f','#a995ff'], title='Attendance vs exam score')
        fig.update_layout(template='plotly_dark', height=350, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=10,r=10,t=50,b=10))
        st.plotly_chart(fig, use_container_width=True)

with tab_models:
    st.markdown("<div class='section-title'>Model lab</div><div class='section-sub'>Three regression algorithms trained and evaluated on the same 80/20 holdout split. The leading model is selected by test-set R².</div>", unsafe_allow_html=True)
    st.dataframe(metrics.style.format({'R²':'{:.4f}','MAE':'{:.3f}','RMSE':'{:.3f}'}), use_container_width=True, hide_index=True)
    a,b,c = st.columns(3)
    a.metric('Best model', best_model)
    a.metric('Best test R²', f"{metrics.iloc[0]['R²']:.4f}")
    a.metric('Best test MAE', f"{metrics.iloc[0]['MAE']:.3f}")
    chart = metrics.melt(id_vars='Model', value_vars=['R²','MAE','RMSE'], var_name='Metric', value_name='Value')
    fig = px.bar(chart, x='Model', y='Value', color='Metric', barmode='group', color_discrete_sequence=['#b9a7ff','#75e2d1','#e7c78f'], title='Model comparison')
    fig.update_layout(template='plotly_dark', height=390, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=10,r=10,t=50,b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.info('R² is the coefficient of determination, not classification accuracy. MAE and RMSE measure error in Exam Score points. Results can vary with a different dataset or split.')

with tab_data:
    st.markdown("<div class='section-title'>Dataset explorer</div><div class='section-sub'>Filter the historical records, inspect the available fields, and download the cleaned training data.</div>", unsafe_allow_html=True)
    filtered = data.copy()
    f1,f2,f3 = st.columns(3)
    with f1:
        genders = ['All'] + sorted(data['Gender'].dropna().astype(str).unique().tolist())
        gender_filter = st.selectbox('Gender filter', genders)
    with f2:
        school_values = ['All'] + sorted(data['School_Type'].dropna().astype(str).unique().tolist())
        school_filter = st.selectbox('School type filter', school_values)
    with f3:
        min_score, max_score = int(data[TARGET].min()), int(data[TARGET].max())
        score_range = st.slider('Exam score range', min_score, max_score, (min_score,max_score))
    if gender_filter != 'All': filtered = filtered[filtered['Gender'].astype(str) == gender_filter]
    if school_filter != 'All': filtered = filtered[filtered['School_Type'].astype(str) == school_filter]
    filtered = filtered[filtered[TARGET].between(score_range[0],score_range[1])]
    st.caption(f'Showing {len(filtered):,} of {len(data):,} records')
    st.dataframe(filtered.head(1000), use_container_width=True, hide_index=True)
    st.download_button('Download filtered CSV', filtered.to_csv(index=False).encode('utf-8'), 'StudentPerformanceFactors_filtered.csv', 'text/csv')

st.markdown('---')
st.markdown("<div class='foot'>STUDENTIQ · BIG DATA ANALYTICS PROJECT<br>Historical dataset = analysis and model training. New student profile = manually entered prediction input. Predictions are estimates, not guarantees.</div>", unsafe_allow_html=True)
