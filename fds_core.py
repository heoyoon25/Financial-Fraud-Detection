"""Data and modelling functions for FDS. No Streamlit dependency."""
from pathlib import Path
import json, math, zipfile, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, precision_recall_curve, auc, roc_curve)
from imblearn.over_sampling import SMOTE, SMOTENC, SMOTEN, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

TARGET = '이상거래여부'
META = 'transaction_type'
CARD = ['기준년월','승인일자','승인시간대','통합승인금액','개인법인구분코드_회원','국내해외여부',
'카드이용한도금액','가맹점광역시도코드','연령','남녀구분코드','승인거래코드','승인발생경로코드',
'가맹점승인업종코드','가맹점누적매출금액_구간화','개인법인구분코드_가맹점','가맹점여부_신규',
'인터넷판매여부','경과일수_최종이용일자','가맹점상태코드','가맹점형태구분코드','로고구분코드',
'일시불할부구분코드','전월_매출건수','카드구분코드','할부가능개월수','전월_매출금액']
BANK = ['출금금융회사일련번호','입금금융회사일련번호','자금구분','거래금액','거래시간대','매체구분','거래일자']
SCHEMAS = {'Card': CARD, 'Bank': BANK}
NUMERIC = {'Card':['승인시간대','통합승인금액','카드이용한도금액','경과일수_최종이용일자','전월_매출건수','할부가능개월수','전월_매출금액'],
           'Bank':['거래금액','거래시간대']}
DATES = {'Card':['기준년월','승인일자'], 'Bank':['거래일자']}
DATE_MAIN = {'Card':'승인일자', 'Bank':'거래일자'}
MODELS = ['Model 1. 로지스틱 회귀 (Logit)','Model 2. 의사결정나무 (DT)','Model 3. 랜덤 포레스트 (RF)','Model 4. XGBoost','Model 5. 다층 퍼셉트론 (MLP)']
MISSING = ['', '_', 'NaN', 'nan', 'NULL', 'null', 'None', 'NA', 'N/A']

def chunks(path, kind, size=100_000):
    """Read only selected schema from FDS csv, original merged csv or original zip."""
    path = Path(path); cols = [TARGET] + SCHEMAS[kind]
    kwargs = dict(dtype=str, encoding='utf-8-sig', keep_default_na=False, na_values=MISSING, chunksize=size)
    if path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        if path.name == 'FDS_Data_part01.parquet':
            files = [path.with_name(f'FDS_Data_part{i:02d}.parquet') for i in range(1, 8)]
            if not all(f.is_file() for f in files):
                raise ValueError('분할 Parquet 파일 7개를 모두 업로드하세요.')
            if sum(pq.ParquetFile(f).metadata.num_rows for f in files) != 6386977:
                raise ValueError('분할 파일의 전체 행 수가 일치하지 않습니다.')
        else:
            files = [path]
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=size, columns=[META]+cols):
                c = batch.to_pandas()
                c = c.loc[c[META].eq(kind), cols].copy()
                if len(c):
                    yield c.replace(MISSING, np.nan)
    elif path.suffix.lower() == '.zip':
        token = '카드거래' if kind == 'Card' else '전자금융공동망'
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith('.csv') and token in n and not n.startswith('__MACOSX/')]
            if not names: raise ValueError('ZIP에 해당 거래 CSV가 없습니다.')
            for n in sorted(names):
                with z.open(n) as f:
                    for c in pd.read_csv(f, usecols=cols, **kwargs): yield c[cols]
    else:
        for c in pd.read_csv(path, usecols=[META]+cols, **kwargs):
            c = c.loc[c[META].eq(kind), cols]
            if len(c): yield c

def clean_labels(c):
    y = c[TARGET].astype('string').str.strip()
    if not y.isin(['0','1']).all(): raise ValueError('이상거래여부에 0/1 이외의 값이 있습니다.')
    c = c.copy(); c[TARGET] = y.astype('int8'); return c

def load_data(path, kind, n=100_000, seed=42, progress=None):
    """Exact stratified random sample using streaming random priorities; n=None full."""
    counts = {0:0,1:0}; rng = np.random.default_rng(seed)
    for c in chunks(path,kind):
        c = clean_labels(c)
        for k,v in c[TARGET].value_counts().items(): counts[int(k)] += int(v)
    total = sum(counts.values())
    if min(counts.values()) == 0: raise ValueError('두 클래스가 모두 필요합니다.')
    n = total if n is None else min(int(n),total)
    if n < 2: raise ValueError('표본은 최소 2건이어야 합니다.')
    pos = min(counts[1],max(1,round(n*counts[1]/total)))
    neg = min(counts[0],n-pos); pos = n-neg
    quota={0:neg,1:pos}; seen=0; reservoirs={0:None,1:None}; full=[]
    for c in chunks(path,kind):
        c=clean_labels(c); c.index = pd.RangeIndex(seen,seen+len(c),name='거래행번호'); seen += len(c)
        if n == total: full.append(c)
        else:
            c['_priority']=rng.random(len(c))
            for k in (0,1):
                part=c.loc[c[TARGET].eq(k)]
                if reservoirs[k] is not None: part=pd.concat([reservoirs[k],part])
                reservoirs[k]=part.nsmallest(quota[k],'_priority')
        if progress: progress(min(seen/total,1.0))
    d=pd.concat(full) if n==total else pd.concat(list(reservoirs.values())).drop(columns='_priority')
    return d.sort_index(), counts

def binary_targets(d):
    out={TARGET:[0,1]}
    for c in d.columns:
        if c==TARGET or d[c].isna().any(): continue
        u=d[c].unique()
        if len(u)==2: out[c]=sorted(u.tolist(),key=str)
    return out

def split_data(d, cfg, target=TARGET, positive=1):
    y=d[target].eq(positive).astype('int8'); X=d.drop(columns=[target,TARGET],errors='ignore')
    tr,va,te=cfg['train'],cfg['val'],cfg['test']; seed=cfg['seed']
    if min(tr,va,te)<=0 or tr+va+te!=100: raise ValueError('세 비율의 합은 100%이고 모두 양수여야 합니다.')
    if cfg['method']=='시간순 분할':
        dates=pd.to_datetime(d[cfg['date']].astype(str),format='%Y%m%d',errors='coerce')
        if dates.isna().any(): raise ValueError('거래일자 오류/결측 때문에 시간순 분할을 사용할 수 없습니다.')
        order=dates.sort_values(kind='stable').index; N=len(order)
        a=int(N*tr/100); b=int(N*(tr+va)/100)
        if a==0 or b>=N: raise ValueError('분할 데이터가 너무 작습니다.')
        # keep each calendar day in a single partition
        while a<N and dates.loc[order[a]]==dates.loc[order[a-1]]: a+=1
        b=max(b,a+1)
        while b<N and dates.loc[order[b]]==dates.loc[order[b-1]]: b+=1
        ids=[order[:a],order[a:b],order[b:]]
    else:
        strat=y if cfg['method']=='층화 무작위 분할' else None
        a,rest=train_test_split(d.index.to_numpy(),train_size=tr/100,random_state=seed,stratify=strat)
        b,c=train_test_split(rest,train_size=va/(va+te),random_state=seed,stratify=y.loc[rest] if strat is not None else None)
        ids=[a,b,c]
    out={}
    for name,idx in zip(['Train','Validation','Test'],ids):
        yy=y.loc[idx]
        if yy.nunique()!=2: raise ValueError(f'{name}에 두 클래스가 모두 존재하지 않습니다. 표본 또는 분할 비율을 변경하세요.')
        out[name]=(X.loc[idx].copy(),yy.copy())
    return out

def numeric_value(s): return pd.to_numeric(s,errors='coerce').replace([np.inf,-np.inf],np.nan)

class Preprocessor:
    """Training-only imputation/capping/scaling + ordinal coding, one column per feature."""
    def __init__(self,cfg,kind): self.cfg=cfg; self.kind=kind
    def base(self,X):
        z=X.copy()
        # Calendar features are deterministic, never learned from hold-out.
        if self.cfg['calendar']:
            s=DATE_MAIN[self.kind]
            if s in z:
                t=pd.to_datetime(z[s].astype(str),format='%Y%m%d',errors='coerce')
                z['거래월']=t.dt.month; z['거래요일']=t.dt.dayofweek; z['거래일(일)']=t.dt.day
        z=z.drop(columns=DATES[self.kind],errors='ignore')
        return z
    def fit(self,X):
        z=self.base(X); self.num=[c for c in z if c in self.cfg['numeric'] or c in ['거래월','거래요일','거래일(일)']]
        self.cat=[c for c in z if c not in self.num]; self.fill={}; self.bounds={}; self.dropped=[]
        for c in self.num[:]:
            s=numeric_value(z[c]);
            if s.notna().sum()==0: self.num.remove(c); self.dropped.append(c); continue
            method=self.cfg['num_missing']; self.fill[c]=float(s.mean() if method=='평균값' else s.median() if method=='중앙값' else self.cfg['constant'])
            if self.cfg['cap']:
                q=self.cfg['quantile']/100; self.bounds[c]=(float(s.quantile(q)),float(s.quantile(1-q)))
        for c in self.cat:
            s=z[c].dropna().astype(str)
            self.fill[c]=str(s.mode().iloc[0]) if self.cfg['cat_missing']=='최빈값' and len(s) else '__MISSING__'
        a,b=self._clean(z)
        self.scaler=StandardScaler() if self.cfg['scale']=='표준화' else MinMaxScaler() if self.cfg['scale']=='최소-최대 정규화' else None
        if self.num and self.scaler is not None: self.scaler.fit(a)
        self.ordinal=OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1,dtype=np.float64) if self.cat else None
        if self.cat: self.ordinal.fit(b)
        self.features=self.num+self.cat
        if not self.features: raise ValueError('사용 가능한 독립변수가 없습니다.')
        return self
    def _clean(self,z):
        a=pd.DataFrame(index=z.index); b=pd.DataFrame(index=z.index)
        for c in self.num:
            s=numeric_value(z[c]).fillna(self.fill[c]);
            if c in self.bounds: s=s.clip(*self.bounds[c])
            a[c]=s.astype(float)
        for c in self.cat: b[c]=z[c].astype('string').fillna(self.fill[c]).astype(str)
        return a,b
    def transform(self,X):
        a,b=self._clean(self.base(X)); blocks=[]
        if self.num: blocks.append(self.scaler.transform(a) if self.scaler is not None else a.to_numpy())
        if self.cat: blocks.append(self.ordinal.transform(b))
        return pd.DataFrame(np.concatenate(blocks,axis=1),columns=self.features,index=X.index)
    def describe(self):
        return pd.DataFrame([{'변수':c,'유형':'수치형' if c in self.num else '범주형','대체값':str(self.fill[c]),'하한':self.bounds.get(c,(None,None))[0],'상한':self.bounds.get(c,(None,None))[1]} for c in self.features])

def univariate(X,y,cat,method='혼합',alpha=.05):
    rows=[]
    for c in X:
        if c in cat:
            if method=='t-test': rows.append((c,'미검정(범주형)',np.nan,np.nan,True)); continue
            t=pd.crosstab(X[c],y)
            try: stat,p,_,_=stats.chi2_contingency(t)
            except ValueError: stat,p=np.nan,1.
            label='카이제곱'
        else:
            if method=='카이제곱': rows.append((c,'미검정(수치형)',np.nan,np.nan,True)); continue
            a=X.loc[y.eq(0),c]; b=X.loc[y.eq(1),c]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore'); stat,p=stats.ttest_ind(a,b,equal_var=False)
            label='Welch t-test'
        rows.append((c,label,float(stat),float(p),bool(np.isfinite(p) and p<alpha)))
    tab=pd.DataFrame(rows,columns=['변수','검정','통계량','p-value','선택'])
    return tab.loc[tab['선택'],'변수'].tolist(),tab

def stepwise(X,y,cat,method,enter=.05,leave=.10,max_rows=20_000,max_levels=30,max_steps=20,seed=42):
    """Grouped likelihood-ratio tests for logistic regression, on training sample only.
    Rare category levels collapsed for selection only; singular/nonconverged fits skipped.
    """
    import statsmodels.api as sm
    if len(X)>max_rows:
        idx,_=train_test_split(np.arange(len(X)),train_size=max_rows,stratify=y,random_state=seed)
        X=X.iloc[idx]; y=y.iloc[idx]
    X=X.reset_index(drop=True); yy=y.to_numpy(dtype=float); groups={}; skipped=[]
    for c in X:
        s=X[c]
        if s.nunique()<2: skipped.append(c); continue
        if c in cat:
            top=s.value_counts().head(max_levels-1).index
            s=s.where(s.isin(top),-99999)
            mat=pd.get_dummies(s.astype(str),drop_first=True,dtype=float).to_numpy()
        else:
            sd=s.std(); mat=((s-s.mean())/(sd if sd else 1)).to_numpy()[:,None]
        if mat.shape[1]: groups[c]=mat
    cache={}
    def fit(cols):
        key=tuple(sorted(cols));
        if key in cache:return cache[key]
        design=np.column_stack([np.ones(len(yy))]+[groups[c] for c in key]); rank=np.linalg.matrix_rank(design)
        try:
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always'); r=sm.GLM(yy,design,family=sm.families.Binomial()).fit(maxiter=60)
            if not r.converged or not np.isfinite(r.llf) or any('separation' in str(w.message).lower() for w in ws): raise ValueError()
            v=(float(r.llf),rank)
        except Exception: v=None
        cache[key]=v; return v
    def compare(small,big):
        a,b=fit(small),fit(big)
        if a is None or b is None or b[1]<=a[1]: return np.nan
        return float(stats.chi2.sf(max(0,2*(b[0]-a[0])),b[1]-a[1]))
    names=list(groups); chosen=names[:] if method=='후진 제거' else []; log=[]; visited=set()
    for step in range(max_steps):
        key=tuple(sorted(chosen))
        if key in visited: break
        visited.add(key); changed=False
        if method in ('전진 선택','단계적 선택'):
            candidates=[(compare(chosen,chosen+[c]),c) for c in names if c not in chosen]
            candidates=[(p,c) for p,c in candidates if np.isfinite(p)]
            if candidates:
                p,c=min(candidates)
                if p<enter: chosen.append(c); log.append((step+1,'추가',c,p)); changed=True
        if method in ('후진 제거','단계적 선택') and chosen:
            candidates=[(compare([a for a in chosen if a!=c],chosen),c) for c in chosen]
            candidates=[(p,c) for p,c in candidates if np.isfinite(p)]
            if candidates:
                p,c=max(candidates)
                if p>leave: chosen.remove(c); log.append((step+1,'제거',c,p)); changed=True
        if not changed: break
    info={'선택용 학습 행 수':len(X),'제외된 상수 변수':skipped,'실패/특이 비교 모형 수':sum(v is None for v in cache.values()),'최대 반복':max_steps}
    return chosen,pd.DataFrame(log,columns=['단계','처리','변수','p-value']),info

def make_encoder(X,cat):
    cat=[c for c in X if c in cat]; num=[c for c in X if c not in cat]
    trans=[]
    if num: trans.append(('num','passthrough',num))
    if cat: trans.append(('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=True,dtype=np.float32),cat))
    return ColumnTransformer(trans,sparse_threshold=1.0).fit(X)

def sampling_target(y,mult):
    ct=y.value_counts(); minority=int(ct.idxmin()); majority=1-minority
    if ct[minority]==ct[majority]: return minority,majority,int(ct[minority]),int(ct[majority])
    return minority,majority,min(int(ct[majority]),math.floor(int(ct[minority])*mult)),int(ct[majority])

def resample(X,y,method,mult=2,k=5,ratio=4,seed=42):
    minority,majority,target,maj=sampling_target(y,mult); count=int(y.eq(minority).sum())
    X=X.reset_index(drop=True); y=y.reset_index(drop=True)
    if method=='미적용' or (method!='무작위 언더샘플링' and target<=count): return X,y,'샘플링 미적용 (목표 수량 도달)'
    if method=='무작위 언더샘플링':
        goal=min(maj,max(count,math.floor(count*ratio)))
        if goal==maj:return X,y,'기존 비율이 목표 범위 이내입니다.'
        obj=RandomUnderSampler(sampling_strategy={majority:goal},random_state=seed); label=method
    elif method=='무작위 오버샘플링':
        obj=RandomOverSampler(sampling_strategy={minority:target},random_state=seed); label=method
    else: raise ValueError('SMOTE는 범주형 변수 정보와 함께 실행하세요.')
    a,b=obj.fit_resample(X,y); return a,b,label

def smote(X,y,cat,mult=2,k=5,seed=42):
    minority,_,target,_=sampling_target(y,mult); count=int(y.eq(minority).sum())
    if target<=count:return X.reset_index(drop=True),y.reset_index(drop=True),'샘플링 미적용 (목표 수량 도달)'
    if count<=k: raise ValueError(f'소수 클래스 {count}건: k는 {count-1} 이하여야 합니다.')
    ix=[i for i,c in enumerate(X) if c in cat]; cfg=dict(sampling_strategy={minority:target},k_neighbors=k,random_state=seed)
    if len(ix)==X.shape[1]: obj=SMOTEN(**cfg); label='SMOTEN (범주형 전용)'
    elif ix: obj=SMOTENC(categorical_features=ix,**cfg); label='SMOTENC (혼합형)'
    else: obj=SMOTE(**cfg); label='SMOTE (수치형)'
    a,b=obj.fit_resample(X.reset_index(drop=True),y.reset_index(drop=True)); return a,b,label

def gpt_sample(X,y,cat,mult,api_key,model='gpt-4o-mini',limit=200,clusters=None,seed=42,progress=None):
    """Opt-in small experiment: send aggregate statistics only, never transaction rows.
    Generated records validated against observed training bounds and categorical levels.
    """
    from openai import OpenAI
    minor,_,target,_=sampling_target(y,mult); m=X.loc[y.eq(minor)].copy(); need=min(target-len(m),int(limit))
    if need<=0:return X,y,'목표 도달',pd.DataFrame()
    if need>500: raise ValueError('한 번에 최대 500건까지만 생성합니다.')
    rng=np.random.default_rng(seed); groups=[]
    if clusters:
        fit=m.sample(n=min(len(m),5000),random_state=seed)
        # one-hot category encoding prevents artificial ordering of category IDs
        from sklearn.preprocessing import normalize
        enc=make_encoder(fit,cat); v=enc.transform(fit)
        from scipy import sparse
        v=sparse.csr_matrix(v); v=StandardScaler(with_mean=False).fit_transform(v); v=normalize(v)
        if clusters>len(fit):raise ValueError('군집 수가 소수 클래스 표본 수보다 큽니다.')
        labels=KMeans(n_clusters=clusters,n_init=10,random_state=seed).fit_predict(v)
        for i in range(clusters):
            g=fit.iloc[np.flatnonzero(labels==i)]
            if len(g)>=5:groups.append((f'Cluster {i+1}',g))
        if not groups: raise ValueError('5건 이상 군집이 없어 페르소나 요약이 불가능합니다.')
    else: groups=[('전체 소수 클래스',m)]
    client=OpenAI(api_key=api_key,timeout=60,max_retries=1); accepted=[]; reports=[]
    weights=np.array([len(g) for _,g in groups],float); allocations=rng.multinomial(need,weights/weights.sum())
    # generic aliases avoid sending variable names or real transaction identifiers
    aliases=[f'v{i+1}' for i in range(X.shape[1])]; mapping=dict(zip(aliases,X.columns))
    for (name,g),quota in zip(groups,allocations):
        if quota==0:continue
        profile={}; bounds={}; levels={}
        for a,c in mapping.items():
            s=g[c].astype(float)
            if c in cat:
                vc=s.value_counts(); allowed=[float(v) for v in vc.index[:40]]; levels[a]=set(allowed)
                profile[a]={'type':'category','values':[[float(v),round(float(n/len(s)),4)] for v,n in vc.head(40).items()]}
            else:
                q=s.quantile([0,.1,.25,.5,.75,.9,1]).to_numpy(); bounds[a]=(float(q[0]),float(q[-1])); profile[a]={'type':'number','quantiles':[round(float(v),6) for v in q]}
        generated=0; persona=''
        if clusters:
            pp={'task':'Describe this cluster as a short Korean statistical persona based only on aggregate distributions. Do not invent attributes. Return JSON with persona string.','group':name,'variables':mapping,'profile':profile}
            pr=client.chat.completions.create(model=model,messages=[{'role':'system','content':'Return valid JSON only.'},{'role':'user','content':json.dumps(pp,ensure_ascii=False)}],response_format={'type':'json_object'},max_completion_tokens=1000)
            persona=str(json.loads(pr.choices[0].message.content or '{}').get('persona',''))[:1000]
        for offset in range(0,int(quota),25):
            batch=min(25,int(quota)-offset)
            prompt={'task':'Generate synthetic numeric-coded tabular samples for an educational classifier. Only use aggregate distributions. Do not include real identifiers. Return JSON object with rows (array of arrays in exact column order) and persona (short Korean statistical profile). Each categorical value must be one of the supplied codes. Each numeric value must be within its min and max. No extra columns.', 'columns':aliases,'profile':profile,'count':batch,'group':name,'persona_context':persona,'variables':mapping}
            response=client.chat.completions.create(model=model,messages=[{'role':'system','content':'Return valid JSON only. Generate fictional statistical records.'},{'role':'user','content':json.dumps(prompt,ensure_ascii=False)}],response_format={'type':'json_object'},max_completion_tokens=12000)
            obj=json.loads(response.choices[0].message.content or '{}'); persona=persona or str(obj.get('persona',''))[:500]
            for row in obj.get('rows',[])[:batch]:
                if not isinstance(row,list) or len(row)!=len(aliases):continue
                try: vals=[float(v) for v in row]
                except (ValueError,TypeError):continue
                valid=True
                for a,v in zip(aliases,vals):
                    if not np.isfinite(v) or (a in levels and v not in levels[a]) or (a in bounds and not bounds[a][0]-1e-6<=v<=bounds[a][1]+1e-6): valid=False; break
                if valid: accepted.append(vals); generated+=1
            if progress:progress(min(1,(sum(r['승인 생성량'] for r in reports)+offset+batch)/need))
        reports.append({'군집':name,'요약 표본 수':len(g),'요청 생성량':int(quota),'승인 생성량':generated,'페르소나':persona})
    if not accepted: raise ValueError('유효성 검사에 통과한 생성 데이터가 없습니다. SMOTE로 대체하세요.')
    new=pd.DataFrame(accepted,columns=X.columns); out=pd.concat([X.reset_index(drop=True),new],ignore_index=True); labels=pd.concat([y.reset_index(drop=True),pd.Series([minor]*len(new),dtype='int8')],ignore_index=True)
    return out,labels,f'GPT 유효 생성 {len(new):,}건 / 요청 {need:,}건',pd.DataFrame(reports)

def model_factory(name,p,seed):
    if name==MODELS[0]:return LogisticRegression(random_state=seed,solver='liblinear' if p['penalty']=='l1' else 'lbfgs',C=p['C'],penalty=p['penalty'],max_iter=p['max_iter'],class_weight=p.get('class_weight'))
    if name==MODELS[1]:return DecisionTreeClassifier(random_state=seed,**p)
    if name==MODELS[2]:return RandomForestClassifier(random_state=seed,n_jobs=2,**p)
    if name==MODELS[3]:
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=seed,n_jobs=2,tree_method='hist',eval_metric='logloss',**p)
    if name==MODELS[4]:return MLPClassifier(random_state=seed,**p)
    raise ValueError('알 수 없는 모델')

def metrics(y,prob,threshold=.5):
    y=np.asarray(y); prob=np.asarray(prob); pred=(prob>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); pr,re,_=precision_recall_curve(y,prob)
    return {'Cut-off':float(threshold),'TP':int(tp),'TN':int(tn),'FP':int(fp),'FN':int(fn),'Accuracy':accuracy_score(y,pred),'Precision':precision_score(y,pred,zero_division=0),'Recall':recall_score(y,pred,zero_division=0),'F1-score':f1_score(y,pred,zero_division=0),'ROC-AUC':roc_auc_score(y,prob),'PR-AUC':auc(re,pr),'AP':average_precision_score(y,prob),'Specificity':tn/(tn+fp) if tn+fp else 0.,'FPR':fp/(fp+tn) if fp+tn else 0.,'FNR':fn/(fn+tp) if fn+tp else 0.}

