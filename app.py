from pathlib import Path
import io, json, os, time, traceback, gc, hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.metrics import roc_curve, precision_recall_curve
from threadpoolctl import threadpool_limits
import fds_core as core

pio.templates['fds']=go.layout.Template(layout=dict(colorway=['#2563EB','#059669','#D97706','#7C3AED','#DC2626','#0E7490'],font=dict(color='#172554'),paper_bgcolor='#FFFFFF',plot_bgcolor='#FFFFFF',xaxis=dict(gridcolor='#E2E8F0'),yaxis=dict(gridcolor='#E2E8F0')))
pio.templates.default='plotly_white+fds'
BASE=Path(__file__).resolve().parent
st.set_page_config(page_title='금융 이상거래 탐지 시스템',page_icon='💳',layout='wide')
st.markdown('''<style>
.block-container{padding-top:2rem;max-width:1500px} h1,h2,h3{letter-spacing:-.035em;color:#172554}
[data-testid="stAppViewContainer"]{background:#F8FAFC}
[data-testid="stSidebar"]{background:#172554}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3{color:#F8FAFC!important}
[data-testid="stSidebar"] [data-testid="stButton"] button{background:#243b70;color:white;border:1px solid #5874ae}
[data-testid="stMetric"]{background:white;border:1px solid #e2e8f0;border-left:4px solid #059669;border-radius:12px;padding:15px;box-shadow:0 2px 10px #17255408}
[data-testid="stForm"], [data-testid="stExpander"]{background:white;border-radius:12px;border-color:#e2e8f0}
[data-testid="stDataFrame"]{border-radius:10px;overflow:hidden}
.fds-header{background:linear-gradient(100deg,#172554,#234a85);color:#fff;border-radius:14px;padding:19px 23px;margin-bottom:18px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
.fds-header strong{font-size:1.2rem}.fds-header small{color:#cbd5e1}.fds-badge{background:#059669;color:white;border-radius:20px;padding:5px 12px;font-size:.85rem}
</style>''',unsafe_allow_html=True)

S=st.session_state
MENUS=['시스템 개요','분석 목적 선택','데이터 탐색 및 시각화','데이터 전처리','데이터 나누기','변수 선택','샘플링','모델 학습','모델 평가','성능 평가 및 비교','분석 결과 저장']
KIND={'카드거래 이상탐지':'Card','전자금융거래 이상탐지':'Bank'}
DESC={'Card':'카드 결제 금액, 이용한도, 국내·해외 거래, 가맹점 업종 등 거래 당시의 정보를 이용하여 정상 카드거래와 이상 카드거래를 구분합니다.', 'Bank':'계좌이체 등 전자금융공동망 거래의 금액, 시간대, 금융회사, 자금 및 매체 구분을 이용하여 정상거래와 이상거래를 구분합니다.'}
STAGES=['data','prep_cfg','split','features','sample','models','thresholds','final']
if 'models' not in S:S.models={}
if 'thresholds' not in S:S.thresholds={}
if 'exp_seq' not in S:S.exp_seq=0
# Preserve applied model controls while users navigate to sampling and back.
for _key in list(S):
    if isinstance(_key,str) and len(_key)>2 and _key[0]=='p' and _key[1] in '01234':S[_key]=S[_key]


def clear_after(stage):
    keys=STAGES[STAGES.index(stage)+1:]
    if stage in ('features','sample'):keys=[k for k in keys if k not in ('models','thresholds','final')]
    for k in keys:S.pop(k,None)
    if 'models' not in S:S.models={}
    if 'thresholds' not in S:S.thresholds={}
    if stage in ('data','prep_cfg','split'):
        S.pop('comparison_ids',None);S.pop('final_confirm',None)
    gc.collect()

def locked():
    if 'final' in S:
        st.warning('최종 Test 평가 완료: 같은 평가 데이터의 반복 튜닝을 방지하기 위해 설정·추가 학습을 잠급니다. 새로운 분석은 초기화 후 시작하세요.')
        return True
    return False

def require(key, msg):
    if key not in S:st.info(msg); st.stop()

def err(e):
    st.error(f'실행하지 못했습니다: {e}')

def status():
    stages=[('data','데이터'),('prep_cfg','전처리 설정'),('split','분할'),('features','변수'),('sample','샘플링')]
    st.sidebar.caption('진행 상황')
    for key,label in stages:st.sidebar.write(('✓ ' if key in S else '○ ')+label)
    st.sidebar.write(f'누적 실험: {len(S.models)}개')
    st.sidebar.progress((sum(k in S for k,_ in stages)+bool(S.models)+('final' in S))/7)
    if 'sample' in S:st.sidebar.caption(f"현재 샘플링: {S.sample['label']}")
    if 'data' in S:st.sidebar.caption(f"{S.kind} · {len(S.data):,}건 · 종속변수: {S.get('target',core.TARGET)}")
    if 'features' in S:st.sidebar.caption(f"선택 변수: {len(S.features['columns'])}개")

def counts(y):
    v=pd.Series(y).value_counts(); n=int(v.get(0,0)); p=int(v.get(1,0)); return {'전체':n+p,'클래스 0':n,'클래스 1':p,'클래스 1 비율(%)':100*p/(n+p) if n+p else 0.}

def split_table(split):return pd.DataFrame([{'데이터':k,**counts(y)} for k,(_,y) in split.items()])
def table(df): st.dataframe(df,hide_index=True,use_container_width=True)
def prepare_split(cfg,target=core.TARGET,positive=1):
    split=core.split_data(S.data,cfg,target,positive)
    prep=core.Preprocessor(S.prep_cfg,S.kind).fit(split['Train'][0]); transformed={k:(prep.transform(x),y) for k,(x,y) in split.items()}
    return {'data':transformed,'preprocessor':prep,'config':cfg,'target':target,'positive':positive}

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
            p['max_samples']=b.slider('개별 나무의 학습 표본 비율',.1,1.,.5,.05,key=key+'ms',help='작으면 나무별 표본이 줄어 계산량이 감소하지만 탐지 성능이 달라질 수 있습니다.')
            p['max_features']=a.selectbox('분할 시 고려할 변수 수',['sqrt','log2',None],format_func=lambda x:'전체' if x is None else x,key=key+'mf')
    elif name==core.MODELS[3]:
        p['n_estimators']=a.slider('나무 수',10,500,100,10,key=key+'n')
        p['max_depth']=b.slider('최대 깊이',1,12,6,key=key+'depth')
        p['learning_rate']=a.number_input('학습률',.001,1.,.1,.01,format='%.3f',key=key+'lr',help='작으면 한 번의 업데이트 크기가 줄어듭니다.')
        p['subsample']=b.slider('행 샘플링 비율',.1,1.,1.,.05,key=key+'sub',help='낮으면 각 나무에 사용하는 학습 표본이 줄어듭니다.')
        p['colsample_bytree']=a.slider('열 샘플링 비율',.1,1.,1.,.05,key=key+'col')
        p['scale_pos_weight']=b.number_input('양성 클래스 가중치',1.,1000.,1.,1.,key=key+'w',help='1보다 크면 클래스 1 오류에 더 큰 가중치를 둡니다. 샘플링과 중복 적용에 주의합니다.')
    else:
        layers=a.text_input('은닉층 뉴런 수 (쉼표 구분)','64,32',key=key+'layers',help='예: 64,32는 은닉층 2개를 뜻합니다.')
        try:
            p['hidden_layer_sizes']=tuple(int(v.strip()) for v in layers.split(',')); assert 1<=len(p['hidden_layer_sizes'])<=5 and all(1<=v<=512 for v in p['hidden_layer_sizes'])
        except Exception:st.warning('은닉층은 1~5개, 각 뉴런 수 1~512로 설정하세요.'); return None
        p['activation']=b.selectbox('활성화 함수',['relu','tanh','logistic'],key=key+'act')
        p['learning_rate_init']=a.number_input('초기 학습률',.00001,.1,.001,.0001,format='%.5f',key=key+'lr')
        p['batch_size']=b.selectbox('배치 크기',[32,64,128,256,512,1024,2048],index=5,key=key+'bs',help='작으면 업데이트가 자주 발생하며 큰 배치는 메모리 사용량이 늘어납니다.')
        p['max_iter']=a.slider('최대 에포크',10,300,50,10,key=key+'epochs')
        p['early_stopping']=b.checkbox('조기 종료',True,key=key+'early',help='학습용 내부 검증 데이터에서 개선이 없으면 종료합니다. 외부 Validation/Test는 사용하지 않습니다.')
        p['alpha']=a.number_input('L2 규제 강도',0.,1.,.0001,.0001,format='%.4f',key=key+'alpha')
        p['incremental']=b.checkbox('미니배치 점진 학습',True,key=key+'incremental',help='배치 단위 partial_fit으로 학습합니다. 조기 종료는 외부 Validation 손실을 사용하며 Test는 사용하지 않습니다.')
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

def experiment_name(eid):
    r=S.models[eid];return f"{eid} | {r['sampling']} · {r['name']}"

def curves(results,ykey='val'):
    a=go.Figure(); b=go.Figure(); y=S.split['data']['Validation' if ykey=='val' else 'Test'][1]
    for eid,r in results.items():
        prob=r[ykey]; fpr,tpr,_=roc_curve(y,prob); pr,re,_=precision_recall_curve(y,prob)
        # limit plotted vertices, not metric calculation
        ix=np.linspace(0,len(fpr)-1,min(len(fpr),4000),dtype=int); jx=np.linspace(0,len(pr)-1,min(len(pr),4000),dtype=int)
        a.add_trace(go.Scatter(x=fpr[ix],y=tpr[ix],mode='lines',name=experiment_name(eid))); b.add_trace(go.Scatter(x=re[jx],y=pr[jx],mode='lines',name=experiment_name(eid)))
    a.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='무작위 기준',line=dict(dash='dash')))
    b.add_trace(go.Scatter(x=[0,1],y=[float(y.mean())]*2,mode='lines',name='양성 비율 기준',line=dict(dash='dash')))
    a.update_layout(title='ROC 곡선',xaxis_title='FPR',yaxis_title='Recall (TPR)'); b.update_layout(title='PR 곡선',xaxis_title='Recall',yaxis_title='Precision')
    c,d=st.columns(2); c.plotly_chart(a,use_container_width=True,key='roc_'+ykey); d.plotly_chart(b,use_container_width=True,key='pr_'+ykey)

def compare_table(final=False, ids=None):
    data=[]; y=S.split['data']['Test' if final else 'Validation'][1]
    for eid in (list(S.models) if ids is None else ids):
        r=S.models[eid]
        if final and eid not in S.get('final',{}):continue
        m=S.final[eid] if final else core.metrics(y,r['val'],S.thresholds.get(eid,.5))
        data.append({'실험 ID':eid,'모델':r['name'],'샘플링':r['sampling'],'학습행 수':r['n'],'학습 클래스 0':r['counts']['클래스 0'],'학습 클래스 1':r['counts']['클래스 1'],**m,'학습 시간(초)':r['seconds'],'클래스 가중치':str(r['params'].get('class_weight') or r['params'].get('scale_pos_weight', '미적용'))})
    return pd.DataFrame(data)

def highlighted(v):
    if v.empty:return
    hi=['Accuracy','Precision','Recall','F1-score','ROC-AUC','PR-AUC','AP','Specificity']; lo=['FPR','FNR']
    style=v.style.highlight_max(subset=hi,color='#d1fae5').highlight_min(subset=lo,color='#d1fae5').format({c:'{:.4f}' for c in hi+lo+['Cut-off']}).format({'학습 시간(초)':'{:.2f}'})
    st.dataframe(style,hide_index=True,use_container_width=True)

def predict_batches(m,x,step=50000):
    out=np.empty(x.shape[0],np.float32)
    for i in range(0,len(out),step):out[i:i+step]=core.positive_prob(m,x[i:i+step])
    return out

st.sidebar.title('금융 이상거래 탐지 시스템')
page=st.sidebar.radio('분석 메뉴',MENUS,format_func=lambda x:f'{MENUS.index(x)+1:02d}. {x}')
status()
if st.sidebar.button('분석 상태 초기화',help='현재 분석 결과와 설정 상태를 모두 지웁니다.'):
    S.clear(); st.rerun()
st.markdown(f'<div class="fds-header"><div><strong>금융 이상거래 탐지 시스템</strong><br><small>Financial Fraud Detection · Analysis Studio</small></div><span class="fds-badge">{ "카드거래" if S.get("kind")=="Card" else "전자금융거래" if S.get("kind")=="Bank" else "분석 대기"}</span></div>',unsafe_allow_html=True)
st.title(f'{MENUS.index(page)+1:02d}. {page}')

if page==MENUS[0]:
    st.header('금융 이상거래 탐지 시스템')
    st.write('금융 이상거래 탐지(FDS)는 금융거래의 특성과 패턴을 분석하여 정상거래와 이상거래를 구분하는 기술입니다. 본 시스템은 AI Hub의 카드거래 및 전자금융거래 합성데이터를 활용하여 데이터 탐색, 전처리, 분할, 변수 선택, 불균형 처리, 머신러닝 학습 및 평가까지 사용자가 직접 수행할 수 있는 분석 도구입니다.')
    if (BASE/'workflow.png').exists():st.image(str(BASE/'workflow.png'),use_container_width=True)
    st.caption('워크플로우는 메뉴 순서를 보여줍니다. 실제 전처리 기준·변수 선택·샘플링은 분할 이후 학습 데이터에서만 결정됩니다.')
    st.info('초보자는 기본값으로 분석할 수 있으며, 각 설정의 도움말(?)에서 설정 의미와 변경 효과를 확인할 수 있습니다. 분석 결과는 교육·연구용이며 실제 금융사기 여부를 확정하지 않습니다.')
    cols=st.columns(3); cols[0].metric('거래 유형','2개'); cols[1].metric('예측 알고리즘','5개'); cols[2].metric('분석 목적','이진 분류')
    st.subheader('AI Hub 데이터 구성')
    cols=st.columns(4);cols[0].metric('전체 거래','6,386,977');cols[1].metric('카드거래','1,952,871');cols[2].metric('전자금융거래','4,434,106');cols[3].metric('전체 이상거래','89,183')
    st.caption('AI Hub 합성데이터 · 전체 이상거래 비율 약 1.396% · 실제 거래 환경의 일반화 성능을 보장하지 않습니다.')

elif page==MENUS[1]:
    choice=st.radio('분석 목적',['카드거래 이상탐지','전자금융거래 이상탐지'],horizontal=True); kind=KIND[choice]
    st.info(DESC[kind]+' 기본 종속변수는 이상거래여부(정상=0, 이상=1)입니다.')
    try:
        path=core.resolve_data_source(BASE,kind)
        expected=core.EXPECTED_COUNTS[kind]
        total=sum(expected.values())
        source_label=choice+' 전체 데이터'
        if path.suffix.lower()=='.parquet':
            files, manifest=core.parquet_manifest(path,kind)
            source_label+=f' (파일 {len(files)}개 자동 통합)'
            st.success(source_label+' · 파일 및 전체 행 수 검증 완료')
            with st.expander('자동으로 불러오는 데이터 파일 확인'):
                table(pd.DataFrame(manifest))
                st.caption('분할 파일은 저장·업로드용입니다. 분석 표본은 모든 파일을 대상으로 추출합니다. 통합 원본을 사용하는 경우 표의 행 수는 두 거래 유형의 합계입니다.')
        else:
            st.info(source_label+' · 원본 파일 자동 선택')
        c1,c2,c3,c4=st.columns(4)
        c1.metric('원본 전체 거래 (기준)',f'{total:,}')
        c2.metric('정상거래 (기준)',f'{expected[0]:,}')
        c3.metric('이상거래 (기준)',f'{expected[1]:,}')
        c4.metric('이상거래 비율 (기준)',f'{100*expected[1]/total:.3f}%')
        st.caption('클래스별 실제 건수는 데이터 불러오기 실행 시 검증합니다.')
    except Exception as e:
        st.error(str(e));st.stop()
    size=st.selectbox('분석 데이터 규모',['10,000건','50,000건','100,000건','300,000건','500,000건','1,000,000건','직접 입력','전체 데이터'],index=2,help='기본값은 원래 클래스 비율을 유지한 10만 건 표본입니다. 전체 분석은 메모리와 연산 부담이 큽니다.')
    n=int(st.number_input('표본 수',1000,6400000,100000,1000)) if size=='직접 입력' else None if size=='전체 데이터' else int(size.replace(',','').replace('건',''))
    seed=st.number_input('표본 추출 난수 시드',0,2147483647,42,help='같은 값으로 실행하면 동일 표본을 선택합니다.')
    consent=True
    if n is None or n>500000:consent=st.checkbox('대용량 데이터의 메모리·학습 시간 위험을 이해했습니다.')
    if st.button('분석 데이터 불러오기',type='primary',disabled=not consent or locked()):
        try:
            with st.spinner('데이터 집계 및 표본 추출 중...'):
                core.memory_guard((n or (1952871 if kind=='Card' else 4434106))*(450 if kind=='Card' else 220),'데이터 로딩'); bar=st.progress(0.); d,ct=core.load_data(path,kind,n,int(seed),bar.progress); bar.empty()
            clear_after('data'); S.data=d; S.kind=kind; S.source=source_label; S.source_counts=ct; S.load_seed=int(seed); S.target=core.TARGET; S.positive=1
            st.success('데이터 준비 완료')
        except Exception as e:err(e)
    if 'data' in S and S.kind != kind:
        st.warning('아직 이전 분석 목적의 데이터가 적용되어 있습니다. 분석 데이터 불러오기를 눌러 전환하세요.')
    if 'data' in S:
        st.caption(f'현재 적용된 목적: {S.kind} / 파일: {S.source}'); st.write(DESC[S.kind]); table(pd.DataFrame([{'구분':'원본 전체','전체':sum(S.source_counts.values()),'클래스 0':S.source_counts[0],'클래스 1':S.source_counts[1],'클래스 1 비율(%)':100*S.source_counts[1]/sum(S.source_counts.values())},{'구분':'현재 표본',**counts(S.data[core.TARGET])}]))

elif page==MENUS[2]:
    require('data','분석 목적 선택에서 데이터를 먼저 불러오세요.'); d=S.data
    c1,c2,c3=st.columns(3); c1.metric('분석 행 수',f'{len(d):,}'); c2.metric('변수 수',len(d.columns)); c3.metric('이상거래 비율',f'{d[core.TARGET].mean()*100:.3f}%')
    tab1,tab2,tab3=st.tabs(['데이터 요약','변수 목록 및 기술통계','시각화'])
    with tab1:
        table(d.head(20)); table(pd.DataFrame([counts(d[core.TARGET])]))
        if d[core.TARGET].sum()<100:st.warning('이상거래 표본이 100건 미만입니다. 분할별 평가가 불안정할 수 있으므로 표본 확대를 권장합니다.')
        if st.button('입력 특성 중복 검사'):table(core.duplicate_report(d))
        st.caption('식별번호가 삭제된 데이터이므로 같은 특성 조합은 동일 거래라는 증거가 아닙니다.')
        with st.expander('변수별 정상·이상거래 분포 및 이상거래 비율'):
            c=st.selectbox('확인할 변수',[c for c in d if c!=core.TARGET])
            if st.button('변수별 이상거래 분포 계산'):
                ss=d[[c,core.TARGET]].copy()
                if c in core.NUMERIC[S.kind]:
                    vv=core.numeric_value(ss[c]); ss['_그룹']=pd.qcut(vv,10,duplicates='drop').astype(str)
                else:ss['_그룹']=ss[c].astype('string').fillna('결측')
                g=ss.groupby('_그룹',observed=True)[core.TARGET].agg(거래건수='size',이상거래건수='sum').sort_values('거래건수',ascending=False);g['이상거래비율(%)']=g['이상거래건수']/g['거래건수']*100
                table(g.reset_index().head(50));st.plotly_chart(px.bar(g.head(30).reset_index(),x='_그룹',y='이상거래비율(%)',hover_data=['거래건수']),use_container_width=True)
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
    frozen=locked()
    if S.models:st.caption('전처리 또는 분할을 다시 적용하면 이전 실험이 초기화됩니다. 먼저 결과를 저장하세요.')
    if st.button('전처리 기본값 복원',disabled=frozen):
        for k in list(S):
            if str(k).startswith('prep_'):S.pop(k,None)
        clear_after('data');st.rerun()
    with st.form('prep_form'):
        numeric=st.multiselect('수치형 독립변수',[c for c in d if c!=core.TARGET and c not in core.DATES[kind]],default=core.NUMERIC[kind],key='prep_numeric',help='범주 코드(예: 업종 코드)는 수치형으로 지정하지 않는 것이 좋습니다. 나머지는 범주형으로 처리합니다.')
        a,b=st.columns(2); nm=a.selectbox('수치형 결측치 처리',['중앙값','평균값','상수값'],key='prep_nm',help='중앙값은 극단값에 덜 민감합니다. 평균은 극단값 영향을 받습니다.'); constant=b.number_input('상수 대체값',value=0.,key='prep_constant',help='상수값 방식을 선택한 경우에만 사용합니다.')
        cm=a.selectbox('범주형 결측치 처리',['별도 결측 범주','최빈값'],key='prep_cm',help='별도 범주는 결측 자체의 정보를 보존하고, 최빈값은 가장 자주 나타난 범주로 채웁니다.')
        cap=b.checkbox('수치형 이상치 Capping',False,key='prep_cap',help='극단값을 제거하지 않고 하한·상한으로 제한합니다. 이상거래 탐지에 유용한 극단값이 손실될 수 있어 기본은 미적용입니다.')
        q=a.slider('양쪽 꼬리 제한 비율(%)',0.1,10.,1.,.1,key='prep_q',help='1%이면 1·99 분위수로 제한합니다. 비율이 커질수록 더 많은 극단값이 제한됩니다.')
        scale=b.selectbox('스케일링',['표준화','최소-최대 정규화','미적용'],key='prep_scale',help='표준화는 평균 0, 표준편차 1로 바꾸고, 최소-최대 정규화는 학습값을 일반적으로 0~1로 변환합니다. Logit, MLP, SMOTE에 유용합니다.')
        calendar=st.checkbox('거래일자에서 월·요일·일 파생변수 생성',True,key='prep_calendar',help='원본 날짜는 시간순 분할에 보존하고 학습에서는 달력 특성을 이용합니다.')
        encoding=st.selectbox('범주형 인코딩',['원-핫 인코딩','레이블 인코딩','순서형 인코딩','빈도 인코딩','타깃 인코딩'],key='prep_encoding',help='원-핫: 범주별 열, 레이블: 정수 코드, 순서형: 지정 순서, 빈도: 학습 빈도, 타깃: 학습 클래스1 평균(교차 적합).')
        order_text=st.text_area('순서형 인코딩 전용: 순서 지정 (한 줄에 변수명:값1,값2,값3)',key='prep_order',help='낮은 순서부터 입력. 지정하지 않은 범주는 뒤에 추가되며 순서가 없는 범주는 정수 코드로 처리됩니다. 다른 인코딩에서는 무시합니다.')
        st.caption('범주형 변수는 샘플링까지 정수 코드로 보존합니다. 모델 인코딩은 샘플링 후 적용하되 사전은 원래 Train에서만 산출합니다. 타깃 인코딩은 원래 Train에서 교차 적합합니다.')
        if st.form_submit_button('전처리 설정 적용',type='primary',disabled=frozen):
            clear_after('prep_cfg'); S.prep_cfg=dict(numeric=numeric,num_missing=nm,constant=constant,cat_missing=cm,cap=cap,quantile=q,scale=scale,calendar=calendar,encoding=encoding,order_text=order_text); S.target=core.TARGET; S.positive=1;st.success('전처리 설정 저장 완료. 데이터 나누기에서 적용하세요.')
    if 'prep_cfg' in S:st.json(S.prep_cfg,expanded=False)

elif page==MENUS[4]:
    require('prep_cfg','데이터 전처리 설정을 먼저 적용하세요.')
    st.write('학습용(Train)은 모델 학습, 검증용(Validation)은 모델·파라미터·Cut-off 선택, 평가용(Test)은 최종 평가에 사용합니다. AI Hub의 기존 Training/Validation은 통합되어 있습니다.')
    frozen=locked()
    if S.models:st.caption('다시 분할하면 이전 실험이 초기화됩니다. 동일 분할에서 샘플링만 변경하면 결과가 유지됩니다.')
    with st.form('partition_form'):
        a,b,c=st.columns(3); tr=a.number_input('Train 비율(%)',1,98,60); va=b.number_input('Validation 비율(%)',1,98,20);te=c.number_input('Test 비율(%)',1,98,20)
        method=st.selectbox('분할 방식',['층화 무작위 분할','일반 무작위 분할','시간순 분할','동일 특성 그룹 분할'],help='층화: 클래스 비율 유지, 일반: 무작위 분할, 시간순: 날짜 단위 분리, 동일 특성 그룹: 동일 입력 조합을 한 분할에만 배정. 시간/그룹 분할은 실제 행·클래스 비율이 달라질 수 있습니다.')
        seed=st.number_input('Random State',0,2147483647,42)
        if st.form_submit_button('데이터 나누기 및 전처리 적용',type='primary',disabled=frozen):
            cfg=dict(train=int(tr),val=int(va),test=int(te),method=method,seed=int(seed),date=core.DATE_MAIN[S.kind])
            try:
                with st.spinner('분할 및 학습 기준 전처리 중...'):
                    core.memory_guard(int(S.data.memory_usage(deep=True).sum()*2+len(S.data)*len(S.data.columns)*12),'데이터 분할 및 전처리');sp=prepare_split(cfg)
                clear_after('split'); S.split=sp;S.target=core.TARGET;S.positive=1; st.success('분할 및 전처리 완료')
            except Exception as e:err(e)
    if 'split' in S:
        table(split_table(S.split['data'])); st.caption(f"적용 종속변수: {S.target}, 분할 방식: {S.split['config']['method']}")
        with st.expander('학습 데이터에서 산출한 전처리 기준'):table(S.split['preprocessor'].describe())
        if S.split['preprocessor'].dropped:st.warning('학습용에 수치값이 없는 변수 제외: '+', '.join(S.split['preprocessor'].dropped))
        if st.button('분할 데이터 간 동일 입력 특성 검사'):table(core.duplicate_report(S.data,S.split['data'],S.target))
    st.caption('무작위 분할은 동일 고객·유사 거래가 양쪽에 포함될 수 있습니다. 식별변수가 삭제된 분석용 데이터에서는 고객 단위 분할을 지원하지 않습니다.')

elif page==MENUS[5]:
    require('split','데이터 나누기를 먼저 실행하세요.')
    st.write('변수 선택은 Train 데이터에만 적용합니다. 검증 및 평가 데이터에는 선택된 동일한 독립변수를 사용합니다.')
    frozen=locked()
    targets=core.binary_targets(S.data); target=st.selectbox('종속변수 (이진 분류만)',list(targets),index=list(targets).index(S.target) if S.target in targets else 0,help='기본값은 이상거래여부입니다. 결측이 없고 고유값이 2개인 다른 변수만 선택할 수 있습니다.')
    positive=1 if target==core.TARGET else st.selectbox('클래스 1로 지정할 값',targets[target],index=targets[target].index(S.positive) if target==S.target and S.positive in targets[target] else 1)
    if target!=core.TARGET:st.warning('다른 종속변수를 선택하면 이상거래 예측이 아닌 해당 속성의 이진 분류가 됩니다. 기존 이상거래여부도 독립변수에서 제외됩니다.')
    if (target,positive)!=(S.target,S.positive):
        if st.button('종속변수 변경 및 데이터 재분할',type='primary',disabled=frozen):
            try:
                core.memory_guard(int(S.data.memory_usage(deep=True).sum()*2+len(S.data)*len(S.data.columns)*12),'종속변수 변경');sp=prepare_split(S.split['config'],target,positive);clear_after('split');S.split=sp;S.target=target;S.positive=positive;st.rerun()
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
    with st.expander('데이터 누수 점검: 단일 변수 분류력'):
        st.caption('Train 최대 2만 건에서 깊이 3의 단일 변수 DT를 학습하고 Validation 최대 1만 건에서 ROC-AUC/AP를 계산합니다. 높은 수치는 누수의 증거가 아니라 점검 신호입니다.')
        if st.button('단일 변수 분류력 계산',disabled=frozen):
            try:
                V,z=S.split['data']['Validation']; table(core.diagnostic_scores(X,y,V,z,cat,S.split['config']['seed']))
            except Exception as e:err(e)
    if st.button('변수 선택 실행',type='primary',disabled=frozen):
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
    require('features','변수 선택을 먼저 실행하세요.'); frozen=locked()
    X,y=S.split['data']['Train'];X=X[S.features['columns']];cat=S.split['preprocessor'].cat
    st.info('샘플링은 Train만 변경합니다. 미적용은 원본 비율 유지, 나머지는 1:1로 통일합니다. 검증·평가용 데이터는 그대로 유지됩니다.')
    ct=counts(y); minor=int(y.value_counts().idxmin()); lo=int(y.value_counts().min()); hi=int(y.value_counts().max())
    table(pd.DataFrame([{'구분':'원래 Train',**ct}]))
    method=st.selectbox('샘플링 방법',['미적용','무작위 언더샘플링','무작위 오버샘플링','SMOTE (데이터 유형 자동 적용)'],help='언더샘플링은 다수 클래스 제거, 무작위 오버샘플링은 소수 클래스 복제, SMOTE는 소수 클래스 합성입니다.')
    goal=len(y) if method=='미적용' else 2*lo if method=='무작위 언더샘플링' else 2*hi
    a,b,c=st.columns(3);a.metric('현재 학습행 수',f'{len(y):,}');b.metric('목표 학습행 수',f'{goal:,}');c.metric('추가/제거 행 수',f'{goal-len(y):+,}')
    st.caption(f'소수 클래스: {minor} · 목표 비율: '+('원래 비율' if method=='미적용' else '1:1')+' · 이전 실험은 유지됩니다.')
    k=5
    if method.startswith('SMOTE'):
        k=st.slider('K-neighbors',1,20,5,help='작으면 가까운 소수 클래스 주변에서, 크면 더 넓은 범위에서 합성합니다. 수치형은 SMOTE, 혼합형은 SMOTENC, 범주형만 있으면 SMOTEN을 자동 적용합니다.')
    st.caption('GPT API 기반 샘플링은 1:1에 필요한 생성량과 비용, 서버 안정성 문제로 이 배포 버전에서는 비활성화했습니다.')
    if 'sample' in S and st.button('현재 학습용 행렬 해제 (실험 결과 유지)',help='샘플링 및 인코딩 행렬을 해제하여 메모리를 회수합니다. 다시 학습하려면 샘플링을 실행하세요.'):
        S.pop('sample',None);gc.collect();st.rerun()
    if st.button('샘플링 실행',type='primary',disabled=frozen):
        try:
            # guard BEFORE allocation; conservative estimate includes encoded sparse buffers and SMOTE work.
            mult=float("inf"); multiplier=8 if method.startswith('SMOTE') else 4
            encoded_width=sum(X[c].nunique() if c in cat else 1 for c in X) if S.prep_cfg.get('encoding','원-핫 인코딩')=='원-핫 인코딩' else X.shape[1]
            # actual one-hot nonzeros <= input features, but dense temporary possible for low cardinality.
            estimated=goal*X.shape[1]*8*multiplier + (len(S.data)-len(y))*X.shape[1]*16
            if method.startswith('SMOTE'):
                estimated+=lo*max(1,encoded_width)*8
                if all(c in cat for c in X):estimated+=lo*lo*8  # SMOTEN may use dense pairwise distances
            S.pop('sample',None);gc.collect()
            core.memory_guard(estimated,'샘플링 및 인코딩')
            with st.spinner('학습 데이터 샘플링 중...'),threadpool_limits(limits=1):
                if method.startswith('SMOTE'):a,b,label=core.smote(X,y,cat,mult,k,S.split['config']['seed'])
                elif method=='미적용':a,b,label=X,y,'샘플링 미적용'
                else:a,b,label=core.resample(X,y,method,mult,k,1,S.split['config']['seed'])
                if method!='미적용' and b.value_counts().nunique()!=1:raise ValueError('1:1 목표 비율을 달성하지 못했습니다.')
                if method!='미적용' and len(b)==len(y):label=f'{method} (이미 1:1)'
                enc=core.AnalysisEncoder(S.prep_cfg.get('encoding','원-핫 인코딩'),cat,S.split['config']['seed'])
                original=enc.fit_transform_train(X,y)
                if method=='미적용':trainmat=original
                elif method.startswith('SMOTE'):
                    # imbalanced-learn preserves original rows first. Verify before assigning OOF values.
                    if len(a)<len(X) or not np.array_equal(a.iloc[:len(X)].to_numpy(),X.to_numpy()):raise ValueError('SMOTE 원본 행 순서를 검증하지 못했습니다.')
                    newmat=enc.transform(a.iloc[len(X):]) if len(a)>len(X) else None
                    if newmat is None:trainmat=original
                    else:
                        from scipy import sparse
                        trainmat=sparse.vstack([original,newmat],format='csr') if sparse.issparse(original) else np.concatenate([original,newmat],axis=0)
                else:
                    positions=a.attrs.get('original_positions',list(range(len(X))))
                    trainmat=original[np.asarray(positions,dtype=int)]
                from scipy import sparse
                if sparse.issparse(trainmat):trainmat=trainmat.tocsr()
                others={n:enc.transform(S.split['data'][n][0][S.features['columns']]) for n in ['Validation','Test']}
                if len(b)!=trainmat.shape[0]:raise ValueError('샘플링 후 행 수 불일치')
                S.sample={'X':trainmat,'y':b.to_numpy(dtype=np.int8),'encoder':enc,'others':others,'label':label,'method':method,'config':{'목표 비율':'원본' if method=='미적용' else '1:1','K-neighbors':k if method.startswith('SMOTE') else None},'counts_before':counts(y)}
            st.success('샘플링 및 인코딩 완료. 이전 실험 결과는 보존됩니다.')
        except Exception as e:err(e)
        finally:gc.collect()
    if 'sample' in S:
        r=S.sample;st.write(r['label']);table(pd.DataFrame([{'구분':'적용 전',**r['counts_before']},{'구분':'적용 후',**counts(r['y'])}]))
        st.caption(f"모델 입력 차원: {r['X'].shape[1]:,} · 학습 행렬: {core.matrix_bytes(r['X'])/1024**2:,.1f} MB · 현재 가용 메모리(추정): {core.available_memory()/1024**2:,.0f} MB")

elif page==MENUS[7]:
    require('sample','샘플링 메뉴에서 원하는 기법을 적용하세요.'); frozen=locked()
    st.write('모델을 여러 개 선택해 한 번에 순차 학습합니다. 같은 데이터 분할에서 샘플링·변수·파라미터를 바꾸어 다시 학습하면 새로운 실험으로 누적됩니다.')
    st.caption(f"현재 샘플링: {S.sample['label']} · 학습행 수: {len(S.sample['y']):,} · 인코딩: {S.prep_cfg.get('encoding','원-핫 인코딩')}")
    if st.button('모델 파라미터 기본값 복원',disabled=frozen):
        for key in list(S):
            if len(str(key))>2 and str(key)[0]=='p' and str(key)[1] in '01234':S.pop(key,None)
        st.rerun()
    all_models=st.checkbox('전체 모델 선택',True)
    chosen=core.MODELS if all_models else st.multiselect('학습할 모델',core.MODELS,default=core.MODELS)
    settings={}
    for name in chosen:
        with st.expander(name,expanded=False):settings[name]=params(name)
    imp=st.checkbox('변수 중요도 함께 계산',True,help='검증용 층화 표본 최대 2,000건에서 원래 변수 단위의 순열 중요도(AP 감소량)를 계산합니다. 학습 시간이 늘어날 수 있습니다.')
    st.caption('RF/MLP의 고정 100만 건 제한을 제거했습니다. 대신 가용 메모리와 모델 복잡도 기반의 사전 검사를 적용합니다. 무료 서버에서는 전체 데이터 학습이 여전히 제한될 수 있습니다.')
    if st.button('선택한 모델 학습 시작',type='primary',disabled=frozen or not chosen or any(v is None for v in settings.values())):
        bar=st.progress(0.); messages=st.empty(); sa=S.sample; V,z=S.split['data']['Validation']; T,yt=S.split['data']['Test']; A,ya=S.split['data']['Train']; cols=S.features['columns']; seed=S.split['config']['seed']
        for i,name in enumerate(chosen):
            m=None
            try:
                messages.info(f'{i+1}/{len(chosen)} · {name} 학습 중')
                p=settings[name];t=time.perf_counter()
                with threadpool_limits(limits=1):
                    core.memory_guard((len(z)+len(yt))*16,'예측 결과 저장');m=core.fit_model(name,p,sa['X'],sa['y'],seed,validation=(sa['others']['Validation'],z),progress=lambda q:bar.progress(min(1.,(i+q)/len(chosen))))
                    elapsed=time.perf_counter()-t
                    val=predict_batches(m,sa['others']['Validation'])
                    # Compute probabilities once to release fitted estimators; Test results stay sealed until final confirmation.
                    test=predict_batches(m,sa['others']['Test'])
                    # Training diagnostic, measured on original (unresampled) train, sample cap prevents huge prediction copies.
                    if len(A)>20000 and int(ya.value_counts().min())>=2:
                        from sklearn.model_selection import train_test_split
                        ids,_=train_test_split(np.arange(len(A)),train_size=20000,stratify=ya,random_state=seed); AA=A.iloc[ids]; yy=ya.iloc[ids]
                    else:AA=A;yy=ya
                    train_diag=predict_batches(m,sa['encoder'].transform(AA[cols]))
                    imp_df=None
                    if imp:
                        try:imp_df=core.importance(m,sa['encoder'],V[cols],z,seed)
                        except Exception as e:st.warning(f'{name} 변수 중요도 계산 실패: {e}')
                S.exp_seq+=1;eid=f'EXP-{S.exp_seq:04d}'
                S.models[eid]={'name':name,'params':p,'val':val,'test':test,'train_prob':train_diag,'train_y':yy.to_numpy(dtype=np.int8),'seconds':elapsed,'n':len(sa['y']),'sampling':sa['label'],'sampling_method':sa['method'],'counts':counts(sa['y']),'before':sa['counts_before'],'sampling_config':sa['config'].copy(),'features':list(cols),'feature_method':S.features['method'],'feature_config':S.features['config'].copy(),'feature_report':S.features.get('report'),'prep':S.prep_cfg.copy(),'importance':imp_df,'split_config':S.split['config'].copy(),'target':S.target,'positive':str(S.positive),'source':S.source,'kind':S.kind,'load_seed':S.load_seed,'sample_n':len(S.data)}
                S.thresholds[eid]=.5;st.success(f'{eid} · {name} 학습 완료 ({elapsed:.2f}초)')
            except Exception as e:st.error(f'{name} 학습 실패: {e} — 다음 모델로 진행합니다.')
            finally:
                del m;gc.collect();bar.progress((i+1)/len(chosen))
        messages.empty();bar.empty()
    if S.models:
        table(pd.DataFrame([{'실험 ID':eid,'모델':r['name'],'샘플링':r['sampling'],'학습행 수':r['n'],'학습 시간(초)':round(r['seconds'],2)} for eid,r in S.models.items()]))

elif page==MENUS[8]:
    if not S.models:st.info('모델 학습을 먼저 실행하세요.');st.stop()
    frozen='final' in S; eid=st.selectbox('평가할 실험',list(S.models),format_func=experiment_name);r=S.models[eid]; y=S.split['data']['Validation'][1]
    st.info('검증 데이터에서 Cut-off를 조정합니다. 낮추면 일반적으로 Recall과 오탐이 증가합니다. ROC/PR-AUC는 Cut-off와 무관합니다.')
    threshold=st.slider('Cut-off value',.1,.9,float(S.thresholds[eid]),.01,key='threshold_'+eid,disabled=frozen)
    if frozen:threshold=S.final[eid]['Cut-off']
    m=core.metrics(y,r['val'],threshold);show_metrics(m);curves({eid:r})
    if st.button('검증 Cut-off 저장',type='primary',disabled=frozen):S.thresholds[eid]=threshold;S.pop('cmpth_'+eid,None);st.success(f'{threshold:.2f} 저장 완료')
    st.caption(f'저장된 Cut-off: {S.thresholds[eid]:.2f} · PR-AUC는 사다리꼴 면적, AP는 Average Precision입니다.')
    rows=[{'데이터':f"Train 원본 진단 ({len(r['train_y']):,}건)",**core.metrics(r['train_y'],r['train_prob'],threshold)},{'데이터':'Validation',**m}]
    if frozen:rows.append({'데이터':'Test',**S.final[eid]})
    st.subheader('데이터셋별 성능 비교');table(pd.DataFrame(rows).round(4));st.caption('Train 진단은 샘플링 전 원본 학습 데이터 최대 2만 건입니다. 타깃 인코딩은 학습 전체 매핑으로 진단하므로 낙관적일 수 있습니다.')
    if r['importance'] is not None and not r['importance'].empty:
        st.subheader('변수 중요도 (검증 순열 AP)');table(r['importance'].round(5));st.plotly_chart(px.bar(r['importance'].head(20).sort_values('AP 감소량'),x='AP 감소량',y='변수',orientation='h'),use_container_width=True)
        st.caption('AP 감소량이 클수록 해당 변수에 대한 예측 의존도가 높습니다. 양성 표본이 적으면 추정이 불안정하며 인과관계나 데이터 누수의 증거는 아닙니다.')
    with st.expander('실험 설정 및 학습 정보'):st.json({'모델':r['params'],'전처리':r['prep'],'변수':r['features'],'샘플링':r['sampling_config'],'학습 시간(초)':r['seconds']})

elif page==MENUS[9]:
    if not S.models:st.info('모델 학습을 먼저 실행하세요.');st.stop()
    frozen='final' in S
    a,b=st.columns(2); methods=list(dict.fromkeys(r['sampling'] for r in S.models.values())); names=list(dict.fromkeys(r['name'] for r in S.models.values()))
    mf=a.multiselect('샘플링 방법 필터',methods,default=methods);nf=b.multiselect('예측 모델 필터',names,default=names)
    eligible=[eid for eid,r in S.models.items() if r['sampling'] in mf and r['name'] in nf]
    default=[e for e in S.get('comparison_ids',eligible) if e in eligible]
    ids=st.multiselect('비교할 실험 선택',eligible,default=default,format_func=experiment_name,key='compare_'+hashlib.sha1('|'.join(eligible).encode()).hexdigest()[:12]); S.comparison_ids=list(ids)
    st.caption(f'선택 {len(ids)}개 / 누적 {len(S.models)}개 · 모든 실험은 현재 동일한 분할의 평가 행을 사용합니다. 전처리·분할 변경 시 실험이 초기화됩니다.')
    if not ids:st.info('비교할 실험을 선택하세요.');st.stop()
    if not frozen:
        mode=st.radio('Cut-off 설정',['저장된 개별 Cut-off','공통 Cut-off'],horizontal=True)
        if mode=='공통 Cut-off':
            th=st.slider('공통 Cut-off',.1,.9,.5,.01)
            if st.button('선택 실험에 공통 Cut-off 적용'):
                for e in ids:
                    S.thresholds[e]=th;S.pop('threshold_'+e,None);S.pop('cmpth_'+e,None)
        else:
            with st.expander('개별 Cut-off 일괄 설정'):
                values={e:st.slider(experiment_name(e),.1,.9,float(S.thresholds[e]),.01,key='cmpth_'+e) for e in ids}
                if st.button('개별 Cut-off 저장'):
                    S.thresholds.update(values)
                    for e in ids:S.pop('threshold_'+e,None)
    v=compare_table(ids=ids);st.subheader('검증 데이터 성능 비교');highlighted(v);curves({e:S.models[e] for e in ids})
    metric=st.selectbox('비교할 성능지표',['F1-score','Recall','Precision','ROC-AUC','PR-AUC','Accuracy','FPR']);plot=v.copy();plot['실험']=plot['실험 ID']+' · '+plot['샘플링'];st.plotly_chart(px.bar(plot,x='실험',y=metric,color='모델',text_auto='.4f'),use_container_width=True)
    st.subheader('최종 Test 평가')
    st.caption('Test 예측 확률은 학습 직후 미리 계산하여 비공개 상태로 저장합니다. 아래 확인 이후에만 최종 지표를 표시하며 추가 학습·Cut-off 변경을 잠급니다. 독립 평가를 유지하려면 Test를 보고 다시 튜닝하지 마세요.')
    confirm=st.checkbox('검증 성능을 기준으로 모든 실험의 설정과 Cut-off를 확정했습니다.',key='final_confirm',disabled=frozen)
    if st.button('최종 Test 평가 실행 (전체 누적 실험)',type='primary',disabled=not confirm or frozen):
        y=S.split['data']['Test'][1];S.final={e:core.metrics(y,r['test'],S.thresholds[e]) for e,r in S.models.items()};st.success('최종 평가 완료')
    if 'final' in S:
        f=compare_table(True,ids);highlighted(f);curves({e:S.models[e] for e in ids},'test')
        plot=f.copy();plot['실험']=plot['실험 ID']+' · '+plot['샘플링'];st.plotly_chart(px.bar(plot,x='실험',y=metric,color='모델',text_auto='.4f',title='Test 성능 비교'),use_container_width=True)
    with st.expander('선택 실험의 분류행렬 비교'):
        cmdata=compare_table('final' in S,ids)
        for _,row in cmdata.iterrows():
            cm=pd.DataFrame([[row.TN,row.FP],[row.FN,row.TP]],index=['실제 0','실제 1'],columns=['예측 0','예측 1'])
            st.plotly_chart(px.imshow(cm,text_auto=True,color_continuous_scale='Blues',title=str(row['실험 ID'])+' · '+str(row['모델'])),use_container_width=True)

elif page==MENUS[10]:
    if not S.models:st.info('저장할 모델 결과가 없습니다.');st.stop()
    ids=st.multiselect('저장할 실험',list(S.models),default=S.get('comparison_ids') or list(S.models),format_func=experiment_name)
    if not ids:st.stop()
    v=compare_table(ids=ids);f=compare_table(True,ids) if 'final' in S else pd.DataFrame(); settings=[]; feats=[]; imps=[]; reports=[]
    for e in ids:
        r=S.models[e]; settings.append({'실험 ID':e,'모델':r['name'],'샘플링':r['sampling'],'파라미터':json.dumps(r['params'],ensure_ascii=False,default=str),'전처리':json.dumps(r['prep'],ensure_ascii=False,default=str),'변수 선택':r['feature_method'],'변수 선택 설정':json.dumps(r['feature_config'],ensure_ascii=False,default=str),'샘플링 설정':json.dumps(r['sampling_config'],ensure_ascii=False,default=str),'샘플링 전':json.dumps(r['before'],ensure_ascii=False,default=str),'분할':json.dumps(r['split_config'],ensure_ascii=False,default=str),'종속변수':r['target'],'양성값':r['positive'],'거래 유형':r['kind'],'출처':r['source'],'표본 수':r['sample_n'],'표본 시드':r['load_seed'],'Cut-off':S.thresholds[e]})
        feats.extend({'실험 ID':e,'독립변수':c} for c in r['features'])
        if r['importance'] is not None:imps.append(r['importance'].assign(실험ID=e))
        if r['feature_report'] is not None:reports.append(r['feature_report'].assign(실험ID=e))
    st.subheader('선택 실험 요약');table(v.round(5));a,b,c=st.columns(3)
    a.download_button('검증 성능 CSV',v.to_csv(index=False).encode('utf-8-sig'),'FDS_Validation.csv','text/csv')
    if len(f):b.download_button('최종 평가 CSV',f.to_csv(index=False).encode('utf-8-sig'),'FDS_Test.csv','text/csv')
    bio=io.BytesIO()
    with pd.ExcelWriter(bio,engine='openpyxl') as w:
        for sheet,df in [('검증 성능',v),('최종 평가',f),('실험 설정',pd.DataFrame(settings)),('선택 변수',pd.DataFrame(feats)),('데이터 분할',split_table(S.split['data']))]:df.to_excel(w,sheet_name=sheet,index=False)
        if imps:pd.concat(imps,ignore_index=True).to_excel(w,sheet_name='변수 중요도',index=False)
        if reports:pd.concat(reports,ignore_index=True).to_excel(w,sheet_name='변수 선택 결과',index=False)
    c.download_button('선택 실험 Excel',bio.getvalue(),'FDS_Analysis.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    st.subheader('개별 거래 예측 결과');eid=st.selectbox('실험',ids,format_func=experiment_name);data_kind=st.selectbox('대상 데이터',['Validation','Test'] if 'final' in S else ['Validation']);key='val' if data_kind=='Validation' else 'test';y=S.split['data'][data_kind][1];r=S.models[eid];th=S.thresholds[eid] if key=='val' else S.final[eid]['Cut-off']
    if st.button('개별 예측 결과 준비'):
        prob=r[key];pred=(prob>=th).astype(np.int8);result=pd.DataFrame({'거래행번호':y.index,'실제값':y.to_numpy(),'클래스1 예측확률':prob,'예측값':pred,'Cut-off':th,'정오분류':np.where(y.to_numpy()==pred,'정분류','오분류')});table(result.head(20));st.download_button('개별 예측 CSV 다운로드',result.to_csv(index=False).encode('utf-8-sig'),f'FDS_{eid}_{data_kind}.csv','text/csv')
        if len(result)<=100000:
            buf=io.BytesIO();result.to_excel(buf,index=False,engine='openpyxl');st.download_button('개별 예측 Excel 다운로드',buf.getvalue(),f'FDS_{eid}_{data_kind}.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
        else:st.caption('100,000건 초과는 메모리 보호를 위해 CSV만 제공됩니다.')

