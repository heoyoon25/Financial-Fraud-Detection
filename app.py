from pathlib import Path
import io, json, os, time, traceback
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, precision_recall_curve
from threadpoolctl import threadpool_limits
import fds_core as core

BASE=Path(__file__).resolve().parent
st.set_page_config(page_title='금융 이상거래 탐지 시스템',page_icon='💳',layout='wide')
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1500px} h1,h2,h3{letter-spacing:-.035em} [data-testid="stMetric"]{border:1px solid #d9e3ef;border-radius:9px;padding:12px} </style>''',unsafe_allow_html=True)
S=st.session_state
MENUS=['시스템 개요','분석 목적 선택','데이터 탐색 및 시각화','데이터 전처리','데이터 나누기','변수 선택','샘플링','모델 학습','모델 평가','성능 평가 및 비교','분석 결과 저장']
KIND={'카드거래 이상탐지':'Card','전자금융거래 이상탐지':'Bank'}
DESC={'Card':'카드 결제 금액, 이용한도, 국내·해외 거래, 가맹점 업종 등 거래 당시의 정보를 이용하여 정상 카드거래와 이상 카드거래를 구분합니다.', 'Bank':'계좌이체 등 전자금융공동망 거래의 금액, 시간대, 금융회사, 자금 및 매체 구분을 이용하여 정상거래와 이상거래를 구분합니다.'}
STAGES=['data','prep_cfg','split','features','sample','models','thresholds','final']
if 'models' not in S:S.models={}
if 'thresholds' not in S:S.thresholds={}

def clear_after(stage):
    for k in STAGES[STAGES.index(stage)+1:]:
        S.pop(k,None)
    if 'models' not in S:S.models={}
    if 'thresholds' not in S:S.thresholds={}

def require(key, msg):
    if key not in S:st.info(msg); st.stop()

def err(e):
    st.error(f'실행하지 못했습니다: {e}')

def status():
    stages=[('data','데이터'),('prep_cfg','전처리 설정'),('split','분할'),('features','변수'),('sample','샘플링')]
    st.sidebar.caption('진행 상황')
    for key,label in stages:st.sidebar.write(('✓ ' if key in S else '○ ')+label)
    st.sidebar.write(f'학습 완료 모델: {len(S.models)} / 5')
    if 'data' in S:st.sidebar.caption(f"{S.kind} · {len(S.data):,}건 · 종속변수: {S.get('target',core.TARGET)}")

def counts(y):
    v=pd.Series(y).value_counts(); n=int(v.get(0,0)); p=int(v.get(1,0)); return {'전체':n+p,'클래스 0':n,'클래스 1':p,'클래스 1 비율(%)':100*p/(n+p) if n+p else 0.}

def split_table(split):return pd.DataFrame([{'데이터':k,**counts(y)} for k,(_,y) in split.items()])
def table(df): st.dataframe(df,hide_index=True,use_container_width=True)
def path_candidates():
    names=['FDS_Data.parquet','FDS_Data_part01.parquet','FDS_Data.csv','Financial_Transaction_All.csv','AI hub.zip']; paths=[]
    for base in [BASE,Path.cwd()]:
        for name in names:
            p=(base/name).resolve()
            if p.exists() and p not in paths:paths.append(p)
    return paths

def prepare_split(cfg,target=core.TARGET,positive=1):
    split=core.split_data(S.data,cfg,target,positive)
    prep=core.Preprocessor(S.prep_cfg,S.kind).fit(split['Train'][0]); transformed={k:(prep.transform(x),y) for k,(x,y) in split.items()}
    return {'raw':split,'data':transformed,'preprocessor':prep,'config':cfg,'target':target,'positive':positive}

def model_help(name):
    return dict(zip(core.MODELS,[
        '로지스틱 회귀: 선형 결합으로 클래스 1 확률을 추정합니다. C가 작으면 정규화가 강해지고, 너무 작으면 과소적합될 수 있습니다.',
        '의사결정나무: 변수의 분할 규칙을 이용합니다. 깊이가 커지면 복잡한 패턴을 학습하지만 과적합 위험이 커집니다.',
        '랜덤 포레스트: 여러 의사결정나무의 결과를 결합합니다. 나무 수가 많으면 예측이 안정될 수 있으나 연산량이 증가합니다.',
        'XGBoost: 이전 나무의 오류를 보완하며 순차 학습합니다. 학습률을 낮추면 보통 더 많은 나무가 필요합니다.',
        'MLP: 여러 은닉층을 가진 신경망입니다. 층·뉴런 수가 많으면 표현력이 높아지지만 과적합과 학습 비용이 증가합니다.']))[name]

def params(name):
    p={}; key='p'+str(core.MODELS.index(name)); st.caption(model_help(name)); a,b=st.columns(2)
    if name==core.MODELS[0]:
        p['C']=a.number_input('규제 역강도 (C)',.001,100.,1.,.1,format='%.3f',key=key+'c',help='작을수록 규제 강도가 높아집니다.')
        p['penalty']=b.selectbox('규제 방식',['l2','l1'],key=key+'pen',help='L1은 일부 계수를 0으로 만들 수 있고 L2는 계수 크기를 줄입니다.')
        p['max_iter']=a.number_input('최대 반복 횟수',100,5000,1000,100,key=key+'iter',help='작으면 수렴 전에 종료될 수 있습니다.')
        p['class_weight']=b.selectbox('클래스 가중치',[None,'balanced'],format_func=lambda x:'미적용' if x is None else '균형 가중치',key=key+'w')
    elif name in core.MODELS[1:3]:
        p['max_depth']=a.slider('최대 깊이',1,40,5 if name==core.MODELS[1] else 10,key=key+'depth',help='낮으면 단순한 규칙, 높으면 복잡한 규칙 및 과적합 가능성이 커집니다.')
        p['min_samples_split']=b.number_input('노드 분할 최소 표본',2,500,2,key=key+'split',help='크면 세분화가 줄어듭니다.')
        p['min_samples_leaf']=a.number_input('잎 노드 최소 표본',1,500,1,key=key+'leaf',help='크면 작은 그룹에 대한 과적합을 줄일 수 있습니다.')
        p['criterion']=b.selectbox('분할 기준',['gini','entropy','log_loss'],key=key+'crit')
        p['class_weight']=a.selectbox('클래스 가중치',[None,'balanced'],format_func=lambda x:'미적용' if x is None else '균형 가중치',key=key+'w')
        if name==core.MODELS[2]:
            p['n_estimators']=b.slider('나무 수',10,500,100,10,key=key+'n',help='증가하면 학습 시간과 메모리가 증가합니다.')
            p['max_features']=a.selectbox('분할 시 고려할 변수 수',['sqrt','log2',None],format_func=lambda x:'전체' if x is None else x,key=key+'mf')
    elif name==core.MODELS[3]:
        p['n_estimators']=a.slider('나무 수',10,500,100,10,key=key+'n')
        p['max_depth']=b.slider('최대 깊이',1,12,6,key=key+'depth')
        p['learning_rate']=a.number_input('학습률',.001,1.,.1,.01,format='%.3f',key=key+'lr',help='작으면 한 번의 업데이트 크기가 줄어듭니다.')
        p['subsample']=b.slider('행 샘플링 비율',.1,1.,1.,.05,key=key+'sub',help='낮으면 각 나무에 사용하는 학습 표본이 줄어듭니다.')
        p['colsample_bytree']=a.slider('열 샘플링 비율',.1,1.,1.,.05,key=key+'col')
        p['scale_pos_weight']=b.number_input('양성 클래스 가중치',1.,1000.,1.,1.,key=key+'w',help='1보다 크면 클래스 1 오류에 더 큰 가중치를 둡니다. 샘플링과 중복 적용에 주의합니다.')
    else:
        layers=a.text_input('은닉층 뉴런 수 (쉼표 구분)','128,64,32',key=key+'layers',help='예: 64,32는 은닉층 2개를 뜻합니다.')
        try:
            p['hidden_layer_sizes']=tuple(int(v.strip()) for v in layers.split(',')); assert 1<=len(p['hidden_layer_sizes'])<=5 and all(1<=v<=512 for v in p['hidden_layer_sizes'])
        except Exception:st.warning('은닉층은 1~5개, 각 뉴런 수 1~512로 설정하세요.'); return None
        p['activation']=b.selectbox('활성화 함수',['relu','tanh','logistic'],key=key+'act')
        p['learning_rate_init']=a.number_input('초기 학습률',.00001,.1,.001,.0001,format='%.5f',key=key+'lr')
        p['batch_size']=b.selectbox('배치 크기',[32,64,128,256,512,1024,2048],index=5,key=key+'bs',help='작으면 업데이트가 자주 발생하며 큰 배치는 메모리 사용량이 늘어납니다.')
        p['max_iter']=a.slider('최대 에포크',10,300,100,10,key=key+'epochs')
        p['early_stopping']=b.checkbox('조기 종료',True,key=key+'early',help='학습용 내부 검증 데이터에서 개선이 없으면 종료합니다. 외부 Validation/Test는 사용하지 않습니다.')
        p['alpha']=a.number_input('L2 규제 강도',0.,1.,.0001,.0001,format='%.4f',key=key+'alpha')
        p['solver']='adam'; p['n_iter_no_change']=10
    return p

def show_metrics(m):
    cs=st.columns(4)
    for c,k in zip(cs,['Accuracy','Precision','Recall','F1-score']):c.metric(k,f'{m[k]:.4f}')
    cs=st.columns(4)
    for c,k in zip(cs,['ROC-AUC','PR-AUC','FPR','Specificity']):c.metric(k,f'{m[k]:.4f}')
    c1,c2=st.columns(2)
    cm=pd.DataFrame([[m['TN'],m['FP']],[m['FN'],m['TP']]],index=['실제 0','실제 1'],columns=['예측 0','예측 1']); c1.plotly_chart(px.imshow(cm,text_auto=True,color_continuous_scale='Blues',aspect='auto',title='분류행렬표'),use_container_width=True)
    c2.dataframe(pd.DataFrame([m]).T.rename(columns={0:'값'}),use_container_width=True)

def curves(results,ykey='val'):
    a=go.Figure(); b=go.Figure(); y=S.split['data']['Validation' if ykey=='val' else 'Test'][1]
    for name,r in results.items():
        prob=r[ykey]; fpr,tpr,_=roc_curve(y,prob); pr,re,_=precision_recall_curve(y,prob)
        a.add_trace(go.Scatter(x=fpr,y=tpr,mode='lines',name=name)); b.add_trace(go.Scatter(x=re,y=pr,mode='lines',name=name))
    a.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='무작위 기준',line=dict(dash='dash')))
    b.add_trace(go.Scatter(x=[0,1],y=[float(y.mean())]*2,mode='lines',name='양성 비율 기준',line=dict(dash='dash')))
    a.update_layout(title='ROC 곡선',xaxis_title='FPR',yaxis_title='Recall (TPR)'); b.update_layout(title='PR 곡선',xaxis_title='Recall',yaxis_title='Precision')
    c,d=st.columns(2); c.plotly_chart(a,use_container_width=True); d.plotly_chart(b,use_container_width=True)

def compare_table(final=False):
    data=[]; y=S.split['data']['Test' if final else 'Validation'][1]
    for name,r in S.models.items():
        if final and name not in S.get('final',{}):continue
        threshold=S.final[name]['Cut-off'] if final else S.thresholds.get(name,.5)
        m=S.final[name] if final else core.metrics(y,r['val'],threshold)
        data.append({'모델':name,'샘플링':r['sampling'],'학습행 수':r['n'],**m})
    return pd.DataFrame(data)

st.sidebar.title('금융 이상거래 탐지 시스템')
page=st.sidebar.radio('분석 메뉴',MENUS,format_func=lambda x:f'{MENUS.index(x)+1:02d}. {x}')
status()
if st.sidebar.button('분석 상태 초기화',help='현재 분석 결과와 설정 상태를 모두 지웁니다.'):
    S.clear(); st.rerun()
st.title(f'{MENUS.index(page)+1:02d}. {page}')

if page==MENUS[0]:
    st.header('금융 이상거래 탐지 시스템')
    st.write('금융 이상거래 탐지(FDS)는 금융거래의 특성과 패턴을 분석하여 정상거래와 이상거래를 구분하는 기술입니다. 본 시스템은 AI Hub의 카드거래 및 전자금융거래 합성데이터를 활용하여 데이터 탐색, 전처리, 분할, 변수 선택, 불균형 처리, 머신러닝 학습 및 평가까지 사용자가 직접 수행할 수 있는 분석 도구입니다.')
    if (BASE/'workflow.png').exists():st.image(str(BASE/'workflow.png'),use_container_width=True)
    st.caption('워크플로우는 메뉴 순서를 보여줍니다. 실제 전처리 기준·변수 선택·샘플링은 분할 이후 학습 데이터에서만 결정됩니다.')
    st.info('초보자는 기본값으로 분석할 수 있으며, 각 설정의 도움말(?)에서 설정 의미와 변경 효과를 확인할 수 있습니다. 분석 결과는 교육·연구용이며 실제 금융사기 여부를 확정하지 않습니다.')
    cols=st.columns(3); cols[0].metric('거래 유형','2개'); cols[1].metric('예측 알고리즘','5개'); cols[2].metric('분석 목적','이진 분류')

elif page==MENUS[1]:
    choice=st.radio('분석 목적',['카드거래 이상탐지','전자금융거래 이상탐지'],horizontal=True); kind=KIND[choice]
    st.info(DESC[kind]+' 기본 종속변수는 이상거래여부(정상=0, 이상=1)입니다.')
    paths=path_candidates()
    if not paths:st.warning('앱 폴더에 FDS_Data.parquet 또는 분할 Parquet 7개(또는 CSV/ZIP)를 넣고 앱을 다시 실행하세요.');st.stop()
    path=st.selectbox('데이터 파일',paths,format_func=lambda x:'FDS_Data.parquet (분할 파일 7개)' if x.name=='FDS_Data_part01.parquet' else x.name)
    size=st.selectbox('분석 데이터 규모',['10,000건','50,000건','100,000건','300,000건','500,000건','1,000,000건','직접 입력','전체 데이터'],index=2,help='기본값은 원래 클래스 비율을 유지한 10만 건 표본입니다. 전체 분석은 메모리와 연산 부담이 큽니다.')
    n=int(st.number_input('표본 수',1000,6400000,100000,1000)) if size=='직접 입력' else None if size=='전체 데이터' else int(size.replace(',','').replace('건',''))
    seed=st.number_input('표본 추출 난수 시드',0,2147483647,42,help='같은 값으로 실행하면 동일 표본을 선택합니다.')
    consent=True
    if n is None or n>500000:consent=st.checkbox('대용량 데이터의 메모리·학습 시간 위험을 이해했습니다.')
    if st.button('분석 데이터 불러오기',type='primary',disabled=not consent):
        try:
            with st.spinner('데이터 집계 및 표본 추출 중...'):
                bar=st.progress(0.); d,ct=core.load_data(path,kind,n,int(seed),bar.progress); bar.empty()
            clear_after('data'); S.data=d; S.kind=kind; S.source=str(path.name); S.source_counts=ct; S.load_seed=int(seed); S.target=core.TARGET; S.positive=1
            st.success('데이터 준비 완료')
        except Exception as e:err(e)
    if 'data' in S:
        st.caption(f'현재 적용된 목적: {S.kind} / 파일: {S.source}'); st.write(DESC[S.kind]); table(pd.DataFrame([{'구분':'원본 전체','전체':sum(S.source_counts.values()),'클래스 0':S.source_counts[0],'클래스 1':S.source_counts[1],'클래스 1 비율(%)':100*S.source_counts[1]/sum(S.source_counts.values())},{'구분':'현재 표본',**counts(S.data[core.TARGET])}]))

elif page==MENUS[2]:
    require('data','분석 목적 선택에서 데이터를 먼저 불러오세요.'); d=S.data
    c1,c2,c3=st.columns(3); c1.metric('분석 행 수',f'{len(d):,}'); c2.metric('변수 수',len(d.columns)); c3.metric('이상거래 비율',f'{d[core.TARGET].mean()*100:.3f}%')
    tab1,tab2,tab3=st.tabs(['데이터 요약','변수 목록 및 기술통계','시각화'])
    with tab1:
        table(d.head(20)); table(pd.DataFrame([counts(d[core.TARGET])]))
    with tab2:
        info=pd.DataFrame({'변수':d.columns,'기본 유형':['수치형' if c in core.NUMERIC[S.kind] or c==core.TARGET else '날짜' if c in core.DATES[S.kind] else '범주형' for c in d], '결측 개수':d.isna().sum().values,'결측 비율(%)':(d.isna().mean()*100).values,'고유값 수':d.nunique().values});table(info)
        num=d[[c for c in core.NUMERIC[S.kind] if c in d]].apply(core.numeric_value); st.dataframe(num.describe().T,use_container_width=True)
    with tab3:
        typ=st.selectbox('그래프 종류',['막대그래프','히스토그램','박스플롯','산점도','선그래프','상관관계 히트맵'])
        nplot=st.slider('시각화 표본 수',100,min(20000,max(100,len(d))),min(5000,max(100,len(d))),100); sample=d.sample(min(nplot,len(d)),random_state=42).copy()
        numeric=st.multiselect('수치형으로 표시할 변수',[c for c in d if c!=core.TARGET],default=[c for c in core.NUMERIC[S.kind] if c in d],help='코드형 변수는 숫자처럼 보이더라도 범주형으로 두는 것이 일반적입니다.')
        for c in numeric:sample[c]=core.numeric_value(sample[c])
        ns=[core.TARGET]+numeric; allc=list(d.columns); c1,c2,c3=st.columns(3)
        hue=c3.selectbox('색상 구분',[None]+allc,format_func=lambda x:'없음' if x is None else x,index=1 if allc[0]==core.TARGET else 0)
        # limit categorical legend sizes
        if hue and sample[hue].nunique()>20:st.caption('색상 구분 고유값이 많아 상위 20개 범주로 제한합니다.'); top=sample[hue].value_counts().head(20).index; sample=sample.loc[sample[hue].isin(top)].copy()
        if hue:
            sample['_색상 구분']=sample[hue].astype(str); hue='_색상 구분'
        try:
            if typ=='상관관계 히트맵':
                chosen=st.multiselect('상관계수 변수',ns,default=ns); method=st.selectbox('상관계수',['pearson','spearman']);
                if len(chosen)>=2:st.plotly_chart(px.imshow(sample[chosen].apply(core.numeric_value).corr(method=method),text_auto='.2f',color_continuous_scale='RdBu_r',zmin=-1,zmax=1),use_container_width=True)
            elif typ=='막대그래프':
                x=c1.selectbox('X축',allc); y=c2.selectbox('Y축',['빈도']+ns); agg=st.selectbox('집계',['평균','합계','중앙값']) if y!='빈도' else None
                top=sample[x].value_counts().head(30).index; plot=sample.loc[sample[x].isin(top)].copy(); plot[x]=plot[x].astype(str)
                group=list(dict.fromkeys([x]+([hue] if hue else [])))
                if y=='빈도':g=plot.groupby(group,dropna=False).size().reset_index(name='빈도')
                else:
                    plot['_value']=core.numeric_value(plot[y]); g=plot.groupby(group,dropna=False)['_value'].agg({'평균':'mean','합계':'sum','중앙값':'median'}[agg]).reset_index(name='집계값')
                st.plotly_chart(px.bar(g,x=x,y='빈도' if y=='빈도' else '집계값',color=hue,barmode='group'),use_container_width=True)
            elif typ=='히스토그램':
                x=c1.selectbox('X축',ns); y=c2.selectbox('Y축',['빈도','비율','확률 밀도']); bins=st.slider('구간 수',5,100,30); st.plotly_chart(px.histogram(sample,x=x,color=hue,nbins=bins,histnorm={'빈도':None,'비율':'probability','확률 밀도':'probability density'}[y],barmode='overlay',opacity=.65),use_container_width=True)
            elif typ=='박스플롯':
                x=c1.selectbox('X축 (그룹)',[None]+allc,format_func=lambda x:'전체' if x is None else x,index=1); y=c2.selectbox('Y축',ns,index=min(1,len(ns)-1));
                if x and sample[x].nunique()>30:sample=sample.loc[sample[x].isin(sample[x].value_counts().head(30).index)].copy()
                if x:sample[x]=sample[x].astype(str)
                st.plotly_chart(px.box(sample,x=x,y=y,color=hue),use_container_width=True)
            elif typ=='산점도':
                x=c1.selectbox('X축',ns,index=min(1,len(ns)-1));y=c2.selectbox('Y축',ns,index=min(2,len(ns)-1));st.plotly_chart(px.scatter(sample,x=x,y=y,color=hue,opacity=.5),use_container_width=True)
            else:
                x=c1.selectbox('X축',allc,index=allc.index(core.DATE_MAIN[S.kind])); y=c2.selectbox('Y축',ns,index=min(1,len(ns)-1));
                if x in core.DATES[S.kind]:sample[x]=pd.to_datetime(sample[x],format='%Y%m' if x=='기준년월' else '%Y%m%d',errors='coerce')
                sample['_value']=core.numeric_value(sample[y]); group=list(dict.fromkeys([x]+([hue] if hue else []))); g=sample.groupby(group,dropna=True)['_value'].mean().reset_index().sort_values(x);st.plotly_chart(px.line(g,x=x,y='_value',color=hue,labels={'_value':f'{y} 평균'}),use_container_width=True)
        except Exception as e:err(e)
        st.caption('그래프는 선택한 시각화 표본에 기반합니다. 범주가 많은 경우 표시 범위를 제한합니다.')

elif page==MENUS[3]:
    require('data','분석 데이터를 먼저 선택하세요.'); d=S.data; kind=S.kind
    st.info('이 메뉴에서는 전처리 방법을 설정합니다. 실제 결측치 대체값, 이상치 경계, 스케일링 기준, 범주 사전은 데이터 나누기 이후 Train에서만 학습합니다.')
    with st.form('prep_form'):
        numeric=st.multiselect('수치형 독립변수',[c for c in d if c!=core.TARGET and c not in core.DATES[kind]],default=core.NUMERIC[kind],help='범주 코드(예: 업종 코드)는 수치형으로 지정하지 않는 것이 좋습니다. 나머지는 범주형으로 처리합니다.')
        a,b=st.columns(2); nm=a.selectbox('수치형 결측치 처리',['중앙값','평균값','상수값'],help='중앙값은 극단값에 덜 민감합니다. 평균은 극단값 영향을 받습니다.'); constant=b.number_input('상수 대체값',value=0.,help='상수값 방식을 선택한 경우에만 사용합니다.')
        cm=a.selectbox('범주형 결측치 처리',['별도 결측 범주','최빈값'],help='별도 범주는 결측 자체의 정보를 보존하고, 최빈값은 가장 자주 나타난 범주로 채웁니다.')
        cap=b.checkbox('수치형 이상치 Capping',False,help='극단값을 제거하지 않고 하한·상한으로 제한합니다. 이상거래 탐지에 유용한 극단값이 손실될 수 있어 기본은 미적용입니다.')
        q=a.slider('양쪽 꼬리 제한 비율(%)',0.1,10.,1.,.1,help='1%이면 1·99 분위수로 제한합니다. 비율이 커질수록 더 많은 극단값이 제한됩니다.')
        scale=b.selectbox('스케일링',['표준화','최소-최대 정규화','미적용'],help='표준화는 평균 0, 표준편차 1로 바꾸고, 최소-최대 정규화는 학습값을 일반적으로 0~1로 변환합니다. Logit, MLP, SMOTE에 유용합니다.')
        calendar=st.checkbox('거래일자에서 월·요일·일 파생변수 생성',True,help='원본 날짜는 시간순 분할에 보존하고 학습에서는 달력 특성을 이용합니다.')
        st.caption('범주형 변수는 샘플링 단계까지 코드화한 뒤 모델 학습 시 원-핫 인코딩을 적용합니다. 학습에 없던 범주는 무시되도록 처리합니다.')
        if st.form_submit_button('전처리 설정 적용',type='primary'):
            clear_after('prep_cfg'); S.prep_cfg=dict(numeric=numeric,num_missing=nm,constant=constant,cat_missing=cm,cap=cap,quantile=q,scale=scale,calendar=calendar); S.target=core.TARGET; S.positive=1;st.success('전처리 설정 저장 완료. 데이터 나누기에서 적용하세요.')
    if 'prep_cfg' in S:st.json(S.prep_cfg,expanded=False)

elif page==MENUS[4]:
    require('prep_cfg','데이터 전처리 설정을 먼저 적용하세요.')
    st.write('학습용(Train)은 모델 학습, 검증용(Validation)은 모델·파라미터·Cut-off 선택, 평가용(Test)은 최종 평가에 사용합니다. AI Hub의 기존 Training/Validation은 통합되어 있습니다.')
    with st.form('partition_form'):
        a,b,c=st.columns(3); tr=a.number_input('Train 비율(%)',1,98,60); va=b.number_input('Validation 비율(%)',1,98,20);te=c.number_input('Test 비율(%)',1,98,20)
        method=st.selectbox('분할 방식',['층화 무작위 분할','일반 무작위 분할','시간순 분할'],help='층화: 클래스 비율 유지, 일반: 무작위 분할, 시간순: 같은 날짜가 두 셋에 걸치지 않도록 날짜 기준 분리. 실제 비율이 조금 달라질 수 있습니다.')
        seed=st.number_input('Random State',0,2147483647,42)
        if st.form_submit_button('데이터 나누기 및 전처리 적용',type='primary'):
            cfg=dict(train=int(tr),val=int(va),test=int(te),method=method,seed=int(seed),date=core.DATE_MAIN[S.kind])
            try:
                with st.spinner('분할 및 학습 기준 전처리 중...'):sp=prepare_split(cfg)
                clear_after('split'); S.split=sp;S.target=core.TARGET;S.positive=1; st.success('분할 및 전처리 완료')
            except Exception as e:err(e)
    if 'split' in S:
        table(split_table(S.split['data'])); st.caption(f"적용 종속변수: {S.target}, 분할 방식: {S.split['config']['method']}")
        with st.expander('학습 데이터에서 산출한 전처리 기준'):table(S.split['preprocessor'].describe())
        if S.split['preprocessor'].dropped:st.warning('학습용에 수치값이 없는 변수 제외: '+', '.join(S.split['preprocessor'].dropped))
    st.caption('무작위 분할은 동일 고객·유사 거래가 양쪽에 포함될 수 있습니다. 식별변수가 삭제된 분석용 데이터에서는 고객 단위 분할을 지원하지 않습니다.')

elif page==MENUS[5]:
    require('split','데이터 나누기를 먼저 실행하세요.')
    st.write('변수 선택은 Train 데이터에만 적용합니다. 검증 및 평가 데이터에는 선택된 동일한 독립변수를 사용합니다.')
    targets=core.binary_targets(S.data); target=st.selectbox('종속변수 (이진 분류만)',list(targets),index=list(targets).index(S.target) if S.target in targets else 0,help='기본값은 이상거래여부입니다. 결측이 없고 고유값이 2개인 다른 변수만 선택할 수 있습니다.')
    positive=1 if target==core.TARGET else st.selectbox('클래스 1로 지정할 값',targets[target],index=targets[target].index(S.positive) if target==S.target and S.positive in targets[target] else 1)
    if target!=core.TARGET:st.warning('다른 종속변수를 선택하면 이상거래 예측이 아닌 해당 속성의 이진 분류가 됩니다. 기존 이상거래여부도 독립변수에서 제외됩니다.')
    if (target,positive)!=(S.target,S.positive):
        if st.button('종속변수 변경 및 데이터 재분할',type='primary'):
            try:
                sp=prepare_split(S.split['config'],target,positive);clear_after('split');S.split=sp;S.target=target;S.positive=positive;st.rerun()
            except Exception as e:err(e)
        st.stop()
    X,y=S.split['data']['Train'];cat=S.split['preprocessor'].cat
    method=st.selectbox('변수 선택 방법',['전체 변수 사용','직접 선택','t-test','카이제곱 검정','t-test + 카이제곱 검정','Logit 전진 선택','Logit 후진 제거','Logit 단계적 선택'])
    if method=='직접 선택':manual=st.multiselect('독립변수',list(X),default=list(X))
    elif 'Logit' in method:
        st.info('로지스틱 회귀의 우도비 검정으로 변수 단위의 추가·제거를 수행합니다. 범주형 변수는 더미변수를 하나의 그룹으로 평가합니다. 계산량을 줄이기 위해 Train 내부 층화 표본과 희소 범주 통합을 사용합니다.')
        a,b=st.columns(2); enter=a.number_input('진입 유의수준',.001,.2,.05,.005,format='%.3f');leave=b.number_input('제거 유의수준',.001,.5,.10,.005,format='%.3f'); max_rows=a.number_input('변수 선택용 최대 표본 수',1000,20000,5000,1000); max_levels=b.slider('변수당 최대 범주 수',3,20,8); max_steps=a.slider('최대 반복',1,30,20)
    elif method not in ['전체 변수 사용','직접 선택']:
        alpha=st.number_input('유의수준',.001,.2,.05,.005,format='%.3f',help='작을수록 선택 기준이 엄격해집니다. 대규모 데이터에서는 작은 차이도 유의할 수 있습니다.')
        st.caption('Welch t-test는 수치형 평균 차이, 카이제곱 검정은 범주형 분포 차이를 검정합니다. 검정 대상이 아닌 유형의 변수는 유지합니다. 다중검정 보정은 적용하지 않습니다.')
    if st.button('변수 선택 실행',type='primary'):
        try:
            with st.spinner('학습 데이터에서 변수 선택 중...'),threadpool_limits(limits=2):
                report=None; info=None
                if method=='전체 변수 사용':selected=list(X)
                elif method=='직접 선택':selected=manual
                elif 'Logit' in method:
                    if enter>=leave:raise ValueError('진입 유의수준은 제거 유의수준보다 작게 설정하세요.')
                    selected,report,info=core.stepwise(X,y,cat,method.replace('Logit ',''),enter,leave,int(max_rows),max_levels,max_steps,S.split['config']['seed'])
                else:selected,report=core.univariate(X,y,cat,{'t-test':'t-test','카이제곱 검정':'카이제곱','t-test + 카이제곱 검정':'혼합'}[method],alpha)
                if not selected:raise ValueError('선택된 변수가 없습니다. 기준을 완화하거나 직접 선택하세요.')
            clear_after('features');S.features={'columns':selected,'method':method,'report':report,'info':info,'config':({'진입 유의수준':enter,'제거 유의수준':leave,'최대 표본 수':int(max_rows),'최대 범주 수':max_levels,'최대 반복':max_steps} if 'Logit' in method else {'유의수준':alpha} if method not in ['전체 변수 사용','직접 선택'] else {})};st.success(f'{len(selected)}개 변수 선택 완료')
        except Exception as e:err(e)
    if 'features' in S:
        st.write(f"적용 방법: {S.features['method']}");table(pd.DataFrame({'선택된 독립변수':S.features['columns']}));
        if S.features['report'] is not None:table(S.features['report'])
        if S.features['info']:st.json(S.features['info'])

elif page==MENUS[6]:
    require('features','변수 선택을 먼저 실행하세요.'); X,y=S.split['data']['Train'];X=X[S.features['columns']];cat=S.split['preprocessor'].cat
    st.info('샘플링은 Train에만 적용합니다. Validation과 Test의 원래 클래스 비율은 유지합니다. 오버샘플링 배수는 소수 클래스의 최종 건수 기준이며 다수 클래스 건수(1:1)를 초과하지 않습니다.')
    table(pd.DataFrame([{'구분':'원래 Train',**counts(y)}]))
    experimental=st.checkbox('GPT API 실험 기능 표시 (선택 사항)',False,help='API 비용·응답 지연·합성 품질 문제를 고려하여 기본 비활성화합니다. 불안정하면 이 기능 없이 사용하세요.')
    options=['미적용','무작위 언더샘플링','무작위 오버샘플링','SMOTE (데이터 유형 자동 적용)']+(['GPT 기반 오버샘플링','K-means 페르소나 기반 GPT 오버샘플링'] if experimental else [])
    method=st.selectbox('샘플링 기법',options); mult=2.; k=5; ratio=4.; limit=200; clusters=None; api=''; model='gpt-4o-mini'; consent=True
    if method=='무작위 언더샘플링':
        ratio=st.selectbox('목표 다수:소수 클래스 비율',[1,2,4,8,16],index=2,format_func=lambda x:f'{x}:1',help='낮을수록 다수 클래스 데이터를 많이 제거합니다. 기존 비율보다 큰 목표는 원본을 유지합니다.')
    elif method!='미적용':
        mult=st.selectbox('소수 클래스 최종 배수',[1.5,2.,4.,8.,16.],index=1,format_func=lambda v:f'{v:g}배',help='예: 소수 클래스 100건에서 2배는 최종 200건(100건 추가)입니다. 최대 1:1입니다.')
        minor,maj,goal,mc=core.sampling_target(y,mult);st.caption(f'소수 클래스 {minor} · 목표 {goal:,}건 · 신규 {max(0,goal-int(y.eq(minor).sum())):,}건 · 다수 {mc:,}건')
    if method.startswith('SMOTE'):
        k=st.slider('K-neighbors',1,20,5,help='작으면 매우 가까운 소수 클래스 주변에서 생성하고, 크면 더 넓은 범위에서 생성합니다. 범주 혼합형은 SMOTENC, 범주형만 있으면 SMOTEN을 적용합니다.')
    if 'GPT' in method:
        st.warning('실험 기능: 학습용 소수 클래스의 집계 통계만 API에 전송합니다. 원본 거래 행은 전송하지 않습니다. 한 번에 최대 500건으로 제한하며 요청 배수를 완전히 달성하지 못할 수 있습니다. 생성 행은 범위·범주만 검증하므로 금융적 타당성은 보장되지 않습니다.')
        api=st.text_input('OpenAI API 키 (환경변수 OPENAI_API_KEY 대체 가능)',type='password',key='api_input');model=st.text_input('API 모델명','gpt-4o-mini');limit=st.slider('최대 생성 행 수',25,500,200,25)
        if 'K-means' in method:clusters=st.slider('군집 수(K)',2,10,3,help='소수 클래스의 학습 표본에서 K-means 군집을 만들고 GPT가 요약한 페르소나를 생성에 활용합니다.')
        consent=st.checkbox('집계 통계의 외부 API 전송 및 비용 발생에 동의합니다.')
    st.caption('전체 표본이나 높은 배수에서 메모리 부족이 발생할 수 있습니다. 문제 발생 시 표본 수·배수를 줄이거나 미적용/SMOTE를 이용하세요.')
    if st.button('샘플링 실행',type='primary',disabled=not consent):
        try:
            if len(X)>1_000_000 and method.startswith('SMOTE'):raise ValueError('안전 제한: SMOTE는 Train 100만 건 이하에서 실행하세요.')
            with st.spinner('학습 데이터 샘플링 중...'),threadpool_limits(limits=2):
                report=None
                if method.startswith('SMOTE'):a,b,label=core.smote(X,y,cat,mult,k,S.split['config']['seed'])
                elif 'GPT' in method:
                    api=api or os.getenv('OPENAI_API_KEY','')
                    if not api:raise ValueError('API 키를 입력하세요.')
                    a,b,label,report=core.gpt_sample(X,y,cat,mult,api,model,limit,clusters,S.split['config']['seed'])
                else:a,b,label=core.resample(X,y,method,mult,k,ratio,S.split['config']['seed'])
                encoder=core.make_encoder(X,cat); trainmat=encoder.transform(a)
                others={n:encoder.transform(S.split['data'][n][0][S.features['columns']]) for n in ['Validation','Test']}
            clear_after('sample');S.sample={'X':trainmat,'y':b,'encoder':encoder,'others':others,'label':label,'method':method,'report':report,'config':{'배수':mult,'K-neighbors':k,'다수:소수':ratio,'GPT 모델':model if 'GPT' in method else None,'GPT 생성 제한':limit if 'GPT' in method else None,'군집 수':clusters}};st.success('샘플링 및 모델용 인코딩 완료')
        except Exception as e:err(e)
    if 'sample' in S:
        st.write(S.sample['label']);table(pd.DataFrame([{'구분':'적용 후 Train',**counts(S.sample['y'])}]));st.caption(f"모델 입력 차원: {S.sample['X'].shape[1]:,}")
        if S.sample['report'] is not None:table(S.sample['report'])

elif page==MENUS[7]:
    require('sample','샘플링 메뉴에서 미적용 또는 원하는 기법을 적용하세요.')
    st.write('각 모델의 파라미터를 직접 설정하고 학습할 수 있습니다. 모델별 설정과 검증 예측값을 저장합니다.')
    st.caption('동일한 데이터·분할·변수·샘플링 설정 내에서 모델을 비교합니다. 상위 단계 설정을 다시 적용하면 이전 모델 결과가 초기화됩니다.')
    name=st.selectbox('예측 모델',core.MODELS); p=params(name)
    if 'final' in S:st.warning('최종 Test 결과를 확인한 뒤 추가 학습하면 평가 데이터에 맞춘 선택 편향이 발생할 수 있습니다. 공식 평가를 다시 하려면 새로운 독립 평가 데이터가 필요합니다.')
    if st.button('선택 모델 학습',type='primary',disabled=p is None or 'final' in S):
        try:
            if S.sample['X'].shape[0]>1_000_000 and name in [core.MODELS[2],core.MODELS[4]]:raise ValueError('안전 제한: RF/MLP 학습 행 수 100만 이하로 조정하세요.')
            with st.spinner(f'{name} 학습 중...'),threadpool_limits(limits=2):
                m=core.model_factory(name,p,S.split['config']['seed']);t=time.perf_counter();m.fit(S.sample['X'],S.sample['y']); elapsed=time.perf_counter()-t
                val=m.predict_proba(S.sample['others']['Validation'])[:,list(m.classes_).index(1)]
            S.models[name]={'model':m,'params':p,'val':val,'seconds':elapsed,'n':len(S.sample['y']),'sampling':S.sample['label']};S.thresholds[name]=.5;S.pop('final',None);st.success(f'학습 완료 ({elapsed:.2f}초)')
        except Exception as e:err(e)
    if S.models:
        table(pd.DataFrame([{'모델':n,'학습 시간(초)':round(r['seconds'],2),'학습 행 수':r['n'],'설정':json.dumps(r['params'],ensure_ascii=False,default=str)} for n,r in S.models.items()]))

elif page==MENUS[8]:
    if not S.models:st.info('모델 학습을 먼저 실행하세요.');st.stop()
    name=st.selectbox('평가할 모델',list(S.models));r=S.models[name]; y=S.split['data']['Validation'][1]
    st.info('검증용 데이터에서 Cut-off를 조정합니다. 낮추면 일반적으로 Recall과 오탐이 증가하고, 높이면 오탐과 Recall이 감소할 수 있습니다. ROC/PR 곡선은 확률 전체 순위에 기반하므로 Cut-off와 무관합니다.')
    threshold=st.slider('Cut-off value',.1,.9,float(S.thresholds.get(name,.5)),.01,key='threshold_'+name,disabled='final' in S)
    if 'final' in S:threshold=S.final[name]['Cut-off']
    m=core.metrics(y,r['val'],threshold);show_metrics(m);curves({name:r})
    if st.button('검증 Cut-off 저장',type='primary',disabled='final' in S):S.thresholds[name]=threshold;st.success(f'{threshold:.2f} 저장 완료')
    st.caption(f'현재 저장된 Cut-off: {S.thresholds.get(name,.5):.2f} · PR-AUC는 PR 곡선 사다리꼴 면적, AP는 Average Precision입니다.')
    with st.expander('모델 설정 및 학습 정보'):st.json(r['params']);st.write(f"학습 시간: {r['seconds']:.2f}초 · 샘플링: {r['sampling']}")

elif page==MENUS[9]:
    if not S.models:st.info('모델 학습을 먼저 실행하세요.');st.stop()
    st.subheader('검증 데이터 성능 비교'); v=compare_table();table(v.round(5));curves(S.models)
    metric=st.selectbox('비교할 성능지표',['F1-score','Recall','Precision','ROC-AUC','PR-AUC','Accuracy','FPR']);st.plotly_chart(px.bar(v,x='모델',y=metric,text_auto='.4f'),use_container_width=True)
    st.subheader('최종 평가 데이터 성능')
    st.caption('저장된 검증 Cut-off와 모델 설정을 사용합니다. 최종 평가 후에는 모델 추가 학습과 Cut-off 변경이 잠깁니다. 상위 설정을 바꿔 다시 분석하는 경우 새로운 독립 평가 자료 없이 반복 비교하면 평가 편향이 발생할 수 있습니다.')
    confirm=st.checkbox('검증용 성능을 기준으로 모델 설정과 Cut-off를 결정했습니다.',key='final_confirm')
    if st.button('최종 Test 평가 실행',type='primary',disabled=not confirm or 'final' in S):
        try:
            final={}; predictions={}; y=S.split['data']['Test'][1]
            with st.spinner('최종 평가 중...'),threadpool_limits(limits=2):
                for n,r in S.models.items():
                    prob=r['model'].predict_proba(S.sample['others']['Test'])[:,list(r['model'].classes_).index(1)];predictions[n]=prob; final[n]=core.metrics(y,prob,S.thresholds.get(n,.5))
            for n,prob in predictions.items():S.models[n]['test']=prob
            S.final=final;st.success('최종 평가 완료')
        except Exception as e:err(e)
    if 'final' in S:
        table(compare_table(True).round(5));curves(S.models,'test')

elif page==MENUS[10]:
    if not S.models:st.info('저장할 모델 결과가 없습니다.');st.stop()
    v=compare_table(); f=compare_table(True) if 'final' in S else pd.DataFrame(); settings=pd.DataFrame([{'항목':'데이터 출처','값':S.source},{'항목':'거래 종류','값':S.kind},{'항목':'종속변수','값':S.target},{'항목':'클래스 1 값','값':str(S.positive)},{'항목':'표본 행 수','값':str(len(S.data))},{'항목':'표본 난수 시드','값':str(S.load_seed)},{'항목':'분할','값':json.dumps(S.split['config'],ensure_ascii=False)},{'항목':'전처리','값':json.dumps(S.prep_cfg,ensure_ascii=False)},{'항목':'변수 선택','값':S.features['method']},{'항목':'변수 선택 설정','값':json.dumps(S.features['config'],ensure_ascii=False)},{'항목':'샘플링','값':S.sample['label']},{'항목':'샘플링 설정','값':json.dumps(S.sample['config'],ensure_ascii=False)}]); hyper=pd.DataFrame([{'모델':n,'파라미터':json.dumps(r['params'],ensure_ascii=False,default=str),'학습 시간(초)':r['seconds'],'Cut-off':S.thresholds.get(n,.5)} for n,r in S.models.items()]);features=pd.DataFrame({'선택된 변수':S.features['columns']})
    st.subheader('분석 요약 저장');table(v.round(5)); a,b,c=st.columns(3)
    a.download_button('검증 성능 CSV',v.to_csv(index=False).encode('utf-8-sig'),'FDS_Validation.csv','text/csv')
    if len(f):b.download_button('최종 평가 CSV',f.to_csv(index=False).encode('utf-8-sig'),'FDS_Test.csv','text/csv')
    bio=io.BytesIO()
    with pd.ExcelWriter(bio,engine='openpyxl') as w:
        for sheet,df in [('검증 성능',v),('최종 평가',f),('분석 설정',settings),('모델 파라미터',hyper),('변수 목록',features),('데이터 분할',split_table(S.split['data']))]:df.to_excel(w,sheet_name=sheet,index=False)
        if S.features['report'] is not None:S.features['report'].to_excel(w,sheet_name='변수 선택 결과',index=False)
        if S.sample['report'] is not None:S.sample['report'].to_excel(w,sheet_name='GPT 생성 결과',index=False)
    c.download_button('전체 분석 요약 Excel',bio.getvalue(),'FDS_Analysis.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    st.subheader('개별 거래 예측 결과'); name=st.selectbox('모델',list(S.models)); data_kind=st.selectbox('대상 데이터',['Validation','Test'] if 'final' in S else ['Validation']); key='val' if data_kind=='Validation' else 'test'; y=S.split['data'][data_kind][1];r=S.models[name];th=S.thresholds.get(name,.5) if key=='val' else S.final[name]['Cut-off']
    if st.button('개별 예측 결과 준비'):
        prob=r[key]; pred=(prob>=th).astype(int); result=pd.DataFrame({'거래행번호':y.index,'실제값':y.to_numpy(),'클래스1 예측확률':prob,'예측값':pred,'Cut-off':th,'정오분류':np.where(y.to_numpy()==pred,'정분류','오분류')});table(result.head(20));st.download_button('개별 예측 CSV 다운로드',result.to_csv(index=False).encode('utf-8-sig'),f'FDS_Model{core.MODELS.index(name)+1}_{data_kind}.csv','text/csv')
        if len(result)<=100000:
            buf=io.BytesIO();result.to_excel(buf,index=False,engine='openpyxl');st.download_button('개별 예측 Excel 다운로드',buf.getvalue(),f'FDS_Model{core.MODELS.index(name)+1}_{data_kind}.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        else:st.caption('100,000건 초과는 메모리 보호를 위해 CSV만 제공됩니다.')

