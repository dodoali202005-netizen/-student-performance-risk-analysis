import streamlit as st
import pandas as pd
import altair as alt
import json
from pathlib import Path
from integration import predict
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Student Performance Explorer',layout='wide')
st.markdown("""<style>
:root {--violet:#7541c8;--pink:#ec80b5;}
.stApp {background:radial-gradient(ellipse at 95% 5%,#f8d9f4 0%,transparent 42%),linear-gradient(135deg,#fff8fd,#eee5ff);color:#382451;}
[data-testid="stHeader"] {background:transparent;}
.block-container {padding-top:2.5rem;max-width:1400px;}
[data-testid="stSidebar"] {background:linear-gradient(160deg,#eee1ff,#fce5f3);border-right:1px solid #e2c8f6;}
[data-testid="stSidebar"] label {color:#4d286e;}
[data-testid="stMetric"] {background:linear-gradient(135deg,#fff,#f4e8ff);border:1px solid #e4c9fa;border-radius:22px;padding:20px;box-shadow:0 8px 24px #7541c818;transition:transform .22s,box-shadow .22s;}
[data-testid="stMetric"]:hover {transform:translateY(-4px);box-shadow:0 12px 28px #7541c833;}
[data-testid="stMetric"] * {color:#54268a !important;}
.stButton button,.stDownloadButton button,.stFormSubmitButton button {position:relative;overflow:hidden;border:0;border-radius:15px;font-weight:700;background:linear-gradient(110deg,#7541c8,#a65bd5,#d85a9c);color:white;box-shadow:0 5px 16px #9b54c83d;transition:transform .2s,box-shadow .2s;}
.stButton button:hover,.stDownloadButton button:hover,.stFormSubmitButton button:hover {transform:translateY(-3px) scale(1.025);box-shadow:0 9px 22px #9b54c866;color:white;}
.stButton button:active,.stDownloadButton button:active,.stFormSubmitButton button:active {transform:scale(.96);}
.stButton button::after,.stDownloadButton button::after,.stFormSubmitButton button::after {content:"";position:absolute;inset:0;pointer-events:none;background:linear-gradient(110deg,transparent 30%,#ffffff45 50%,transparent 70%);transform:translateX(-120%);animation:shine 3.8s infinite;}
@keyframes shine {0%,65% {transform:translateX(-120%)} 90%,100% {transform:translateX(120%)}}
@keyframes appear {from {opacity:0;transform:translateY(10px)} to {opacity:1;transform:translateY(0)}}
.hero {background:linear-gradient(115deg,#6633b3,#9854d0,#ce64a5);color:white;padding:32px;border-radius:26px;margin-bottom:22px;box-shadow:0 12px 32px #7541c840;animation:appear .5s ease-out;}
.hero h1 {color:white;margin:0;font-size:2.3rem;}.hero p {color:#fff1fb;margin:8px 0 0;}.hero small {letter-spacing:2px;}
[data-testid="stForm"],[data-testid="stFileUploader"] {background:#ffffffa8;border-radius:20px;border-color:#e2c8f6;}
[data-testid="stFileUploader"] {padding:12px 16px;}
[data-testid="stMain"] [data-testid="stWidgetLabel"],[data-testid="stMain"] [data-testid="stWidgetLabel"] *,[data-testid="stMain"] [data-testid="stForm"] label,[data-testid="stMain"] [data-testid="stForm"] label *,[data-testid="stMain"] [data-testid="stFileUploader"] > label,[data-testid="stMain"] [data-testid="stFileUploader"] > label *,[data-testid="stMain"] [data-testid="stRadio"] label *,[data-testid="stMain"] [data-testid="stCaptionContainer"],[data-testid="stMain"] [data-testid="stCaptionContainer"] *,[data-testid="stMain"] [data-testid="stImageCaption"],[data-testid="stMain"] [data-testid="stImageCaption"] * {color:#4a4a55 !important;}
[data-testid="stHeading"] h2,[data-testid="stHeading"] h3 {color:#65339e;}
@media(prefers-reduced-motion:reduce){*,*::after {animation:none!important;transition:none!important;}}
</style><div class="hero"><small>AIE323 · DATA MINING · RESEARCH PROTOTYPE</small><h1>✦ Student Performance Explorer</h1><p>Academic risk · Grade estimates · Behavioral insights</p></div>""",unsafe_allow_html=True)
st.warning('Not a definitive judgment or a basis for automated student decisions. Early predictions are particularly uncertain.')
schema=pd.read_csv(ROOT/'phase2/X_train.csv',index_col=0)
scenario=st.sidebar.radio('Prediction scenario',['main','early'],format_func=lambda s: 'With prior grades' if s=='main' else 'Without prior grades')
cols=[c for c in schema if scenario=='main' or c not in ('G1','G2')]
st.sidebar.title('Explore')
page=st.sidebar.radio('Navigation',['Overview','Individual prediction','Batch prediction','Model & group analytics','Smart assistant','What-if simulator'])
labels=dict(zip('school sex age address famsize Pstatus Medu Fedu Mjob Fjob reason guardian traveltime studytime failures schoolsup famsup paid activities nursery higher internet romantic famrel freetime goout Dalc Walc health absences G1 G2'.split(),['School','Sex','Age','Home location','Family size','Parents living status','Mother education (0–4)','Father education (0–4)','Mother occupation','Father occupation','Reason for school choice','Guardian','Travel time (1–4)','Weekly study time (1–4)','Previous failures','School support','Family support','Extra paid classes','Extracurricular activities','Nursery attendance','Higher education intention','Internet access','Romantic relationship','Family relationship (1–5)','Free time (1–5)','Going out (1–5)','Weekday alcohol (1–5)','Weekend alcohol (1–5)','Health (1–5)','Recorded absences','First period grade (G1)','Second period grade (G2)']))
# Keep form values available to the simulator even when its page is opened directly.
values=st.session_state.get('student_values',schema[cols].iloc[0].to_dict())
if page=='Overview':
 st.header('Project overview')
 raw=pd.read_csv(ROOT/'student-por.csv',sep=';')
 x,y,z=st.columns(3); x.metric('Students',len(raw)); y.metric('Dataset columns',len(raw.columns)); z.metric('Behavior groups',2)
 st.subheader('Observed final grade distribution'); st.bar_chart(raw.G3.value_counts().sort_index(),color='#a45bd2')
 st.caption('Portuguese subject dataset · observed grades, not model predictions.')
 st.info('Choose a section in the sidebar to explore predictions, model evaluation, or the two bonus features.')
if page=='Individual prediction':
 st.header('Individual prediction')
 st.caption('Enter student attributes using the dataset coding. Studytime: 1–4 (increasing weekly study time); failures: past class failures; absences: recorded absences.')
 with st.form('student'):
  values={}; panels=st.columns(3)
  for i,col in enumerate(cols):
   with panels[i%3]:
    if pd.api.types.is_numeric_dtype(schema[col]):
     lo,hi=(0,20) if col in ('G1','G2') else (0,1000) if col=='absences' else (int(schema[col].min()),int(schema[col].max()))
     values[col]=st.number_input(labels.get(col,col),min_value=lo,max_value=hi,value=int(schema[col].median()),step=1)
    else: values[col]=st.selectbox(labels.get(col,col),sorted(schema[col].unique()))
  submitted=st.form_submit_button('Predict')
 if submitted:
  st.session_state['student_values']=values.copy()
  try:
   r=predict([values],scenario).iloc[0]; x,y,z=st.columns(3); x.metric('Risk estimate',str(r.risk)); y.metric('Grade estimate',f'{r.grade_estimate:.2f}/20'); z.metric('Behavior group',str(r.cluster)); st.info('Group 0: higher study and lower absence profile. Group 1: higher social activity and absence profile. These are overlapping descriptive groups.')
  except Exception as e: st.error(str(e))
if page=='Batch prediction':
 st.header('Batch prediction')
 st.download_button('Download input template',schema[cols].head(1).to_csv(index=False),f'student_template_{scenario}.csv')
 f=st.file_uploader('Upload CSV with required raw columns',type='csv')
 if f and st.button('Run batch prediction'):
  try:
   data=pd.read_csv(f)
   if len(data.columns)==1 and ';' in str(data.columns[0]):
    f.seek(0); data=pd.read_csv(f,sep=';')
   data.columns=data.columns.astype(str).str.strip()
   assert 0<len(data)<=10000,'Upload 1–10,000 rows'
   effective_scenario=scenario
   if scenario=='main' and ('G1' not in data.columns or 'G2' not in data.columns or data['G1'].isna().all() or data['G2'].isna().all()):
    effective_scenario='early'
    st.info('Prior grades (G1, G2) were not found in the uploaded CSV; running predictions using the Without prior grades (early) mode.')
   result=predict(data,effective_scenario); st.dataframe(result); st.download_button('Download predictions',result.to_csv(index=False),'predictions.csv')
  except Exception as e: st.error(str(e))
if page=='Model & group analytics':
 st.header('Model & group analytics')
 cm=json.loads((ROOT/'phase3/metadata.json').read_text())[scenario]; rm=json.loads((ROOT/'phase4/metadata.json').read_text())[scenario]
 x,y,z=st.columns(3); x.metric('Holdout macro F1',f'{cm["test_macro_f1"]:.1%}'); y.metric('High-risk recall',f'{cm["high_recall"]:.1%}'); z.metric('Grade RMSE',f'{rm["RMSE"]:.2f}')
 left,right=st.columns(2); left.image(str(ROOT/f'phase3/{scenario}_confusion.png'),caption='Confusion matrix'); right.image(str(ROOT/f'quality/phase3_{scenario}_importance.png'),caption='Classification feature importance')
 groups=pd.read_csv(ROOT/'Phase5_Member5/results/assignments.csv'); st.subheader('Behavioral groups · PCA projection'); groups['Group']=groups.cluster.map({0:'Group 0',1:'Group 1'}); st.altair_chart(alt.Chart(groups).mark_circle(size=65,opacity=.75).encode(x='PC1:Q',y='PC2:Q',color=alt.Color('Group:N',scale=alt.Scale(domain=['Group 0','Group 1'],range=['#7541c8','#e56ca8'])),tooltip=['Group','PC1','PC2']),width='stretch',alt='PCA projection of behavioral student groups'); st.subheader('Observed mean final grade by group'); st.bar_chart(groups.groupby('Group').G3.mean(),color='#a45bd2'); st.dataframe(pd.read_csv(ROOT/'Phase5_Member5/results/profiles.csv')); st.dataframe(pd.read_csv(ROOT/'Phase5_Member5/results/integrated_audit.csv')); st.caption('Silhouette 0.196: weak separation. Historical holdout is not independent external validation.')
if page=='Smart assistant':
 st.header('Smart assistant')
 from bonus import answer, simulate
 st.subheader('Evidence-grounded smart assistant')
 st.caption('Local NLP retrieval using TF-IDF; answers are computed from project evidence. No external LLM or API key.')
 st.caption('Try: How many students are in the dataset? · Which cluster has higher risk? · What is the classification model accuracy?')
 question=st.text_input('Ask about the dataset, groups, correlations or model metrics',placeholder='Which cluster has higher risk?')
 if st.button('Ask assistant') and question.strip():
  response,source=answer(question); st.write(response)
  if source: st.caption('Evidence: '+source)
if page=='What-if simulator':
 from bonus import simulate
 st.header('What-if simulator')
 st.subheader('What-if analysis')
 st.caption('Select an anonymous training example or use the individual form values. Change inputs while keeping all other attributes fixed.')
 origin=st.radio('Baseline',['Training example','Individual form'])
 idx=st.selectbox('Training example',schema.index.tolist())
 original=schema.loc[idx,cols].to_dict() if origin=='Training example' else {**schema.loc[idx,cols].to_dict(),**values}
 st.caption('Individual form uses the last submitted values, or a training example if none were submitted.')
 study=st.slider('Modified study time index',1,4,int(original['studytime']))
 absence=st.number_input('Modified absences',0,max(100,int(original['absences'])),int(original['absences']))
 support=st.selectbox('Modified school support',['no','yes'],index=['no','yes'].index(original['schoolsup']))
 if st.button('Compare scenarios'):
  try:
   changes={'studytime':study,'absences':absence,'schoolsup':support}; result=simulate(original,changes,scenario)
   st.dataframe(pd.DataFrame({'Original':{k:original[k] for k in changes},'Modified':changes}).astype(str)); st.dataframe(result); st.altair_chart(alt.Chart(result['grade_estimate'].rename_axis('Scenario').reset_index()).mark_bar(cornerRadiusTopLeft=8,cornerRadiusTopRight=8).encode(x=alt.X('Scenario:N',sort=['Original','Modified'],axis=alt.Axis(labelAngle=0)),y=alt.Y('grade_estimate:Q',scale=alt.Scale(domain=[0,20]),title='Estimated grade / 20'),color=alt.Color('Scenario:N',scale=alt.Scale(domain=['Original','Modified'],range=['#a98adf','#e56ca8'])),tooltip=['Scenario','grade_estimate']),width='stretch',alt='Comparison of original and modified grade estimates'); st.metric('Grade estimate change',f'{result.grade_estimate.iloc[1]-result.grade_estimate.iloc[0]:+.2f}')
   st.warning('Hypothetical model sensitivity, not evidence that an intervention causes a grade or risk change. Absences may only be available later in the term.')
  except Exception as exc: st.error(str(exc))
