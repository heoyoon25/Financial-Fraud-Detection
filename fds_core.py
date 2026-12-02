"""Data and modelling functions for FDS. No Streamlit dependency."""
from pathlib import Path
import json, math, zipfile, warnings, os, copy
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from scipy import sparse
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

EXPECTED_COUNTS = {'Card': {0:1880863, 1:72008}, 'Bank': {0:4416931, 1:17175}}
EXPECTED_PARTS = {'Card':2, 'Bank':5, 'Data':7}


def resolve_data_source(base, kind):
    """Choose one complete dataset, never mix split and legacy files."""
    base = Path(base)
    for group in (kind, 'Data'):
        parts = sorted(base.glob(f'FDS_{group}_part*.parquet'))
        if parts:
            expected = [base / f'FDS_{group}_part{i:02d}.parquet' for i in range(1, EXPECTED_PARTS[group]+1)]
            missing = [p.name for p in expected if not p.is_file()]
            extra = [p.name for p in parts if p not in expected]
            if missing or extra:
                raise ValueError(f'{group} 분할 파일 구성 오류: 누락 {missing}, 추가 {extra}. GitHub 파일명을 확인하세요.')
            return expected[0]
        single = base / f'FDS_{group}.parquet'
        if single.is_file(): return single
    for name in ('FDS_Data.csv', 'Financial_Transaction_All.csv', 'AI hub.zip'):
        if (base/name).is_file(): return base/name
    raise FileNotFoundError('해당 거래 데이터가 없습니다. app.py와 같은 위치에 Parquet 파일을 업로드하세요.')


def parquet_manifest(path, kind):
    import pyarrow.parquet as pq
    path = Path(path)
    group = kind if path.name.startswith(f'FDS_{kind}_') or path.name == f'FDS_{kind}.parquet' else 'Data'
    if '_part' in path.name:
        files = [path.parent / f'FDS_{group}_part{i:02d}.parquet' for i in range(1, EXPECTED_PARTS[group]+1)]
        actual = set(path.parent.glob(f'FDS_{group}_part*.parquet'))
        if actual != set(files):
            raise ValueError(f'분할 파일 누락: {sorted(p.name for p in set(files)-actual)} / 추가: {sorted(p.name for p in actual-set(files))}')
    else:
        files = [path]
    rows = []
    required = set([TARGET]+SCHEMAS[kind]+([META] if group=='Data' else []))
    for f in files:
        pf = pq.ParquetFile(f)
        missing = required - set(pf.schema_arrow.names)
        if missing: raise ValueError(f'{f.name}: 필수 변수 누락 {sorted(missing)}')
        rows.append({'파일명':f.name,'행 수':pf.metadata.num_rows,'변수 수':pf.metadata.num_columns})
    expected = 6386977 if group=='Data' else sum(EXPECTED_COUNTS[kind].values())
    if sum(r['행 수'] for r in rows)!=expected:
        raise ValueError(f'전체 행 수 불일치: 실제 {sum(r["행 수"] for r in rows):,} / 예상 {expected:,}')
    return files, rows


def chunks(path, kind, size=100_000):
    """Read only selected schema from FDS csv, original merged csv or original zip."""
    path = Path(path); cols = [TARGET] + SCHEMAS[kind]
    kwargs = dict(dtype=str, encoding='utf-8-sig', keep_default_na=False, na_values=MISSING, chunksize=size)
    if path.suffix.lower() == '.parquet':
        import pyarrow.parquet as pq
        files, _ = parquet_manifest(path, kind)
        for f in files:
            pf = pq.ParquetFile(f)
            has_meta=META in pf.schema_arrow.names
            for batch in pf.iter_batches(batch_size=size, columns=([META] if has_meta else [])+cols):
                c = batch.to_pandas()
                c = c.loc[c[META].eq(kind), cols].copy() if has_meta else c[cols]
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
    if counts != EXPECTED_COUNTS[kind]:
        raise ValueError(f'원본 클래스 수 불일치: 실제 {counts}, 예상 {EXPECTED_COUNTS[kind]}')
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
    d=d.sort_index()
    for c in d.columns:
        if c!=TARGET and c not in NUMERIC[kind] and d[c].nunique()<=4096:
            d[c]=d[c].astype('category')
    return d, counts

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
    elif cfg['method']=='동일 특성 그룹 분할':
        from sklearn.model_selection import GroupShuffleSplit
        # All identical raw input profiles stay in one partition; class/row ratios approximate.
        groups=pd.util.hash_pandas_object(X,index=False).to_numpy()
        a,rest=next(GroupShuffleSplit(n_splits=1,train_size=tr/100,random_state=seed).split(X,y,groups))
        bb,cc=next(GroupShuffleSplit(n_splits=1,train_size=va/(va+te),random_state=seed).split(X.iloc[rest],y.iloc[rest],groups[rest]))
        idx=d.index.to_numpy();ids=[idx[a],idx[rest[bb]],idx[rest[cc]]]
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
        self.ordinal=OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1,dtype=np.float32) if self.cat else None
        if self.cat:
            if self.cfg.get('encoding')=='순서형 인코딩':
                orders={}
                for line in self.cfg.get('order_text','').splitlines():
                    if not line.strip():continue
                    if ':' not in line:raise ValueError('순서 지정 형식: 변수명:값1,값2')
                    col,values=line.split(':',1); col=col.strip()
                    if col not in self.cat:raise ValueError(f'순서형 변수 없음: {col}')
                    order=[v.strip() for v in values.split(',') if v.strip()]
                    if len(set(order))!=len(order):raise ValueError('범주 순서에 중복 값이 있습니다.')
                    orders[col]=order
                categories=[]
                for c in self.cat:
                    vals=sorted(b[c].unique().tolist()); order=orders.get(c,[])
                    if not set(order).issubset(vals):raise ValueError(f'{c}: 학습 데이터에 없는 순서 범주가 있습니다.')
                    categories.append(order+[v for v in vals if v not in order])
                self.ordinal.set_params(categories=categories)
            self.ordinal.fit(b)
        self.features=self.num+self.cat
        if not self.features: raise ValueError('사용 가능한 독립변수가 없습니다.')
        return self
    def _clean(self,z):
        a=pd.DataFrame(index=z.index); b=pd.DataFrame(index=z.index)
        for c in self.num:
            s=numeric_value(z[c]).fillna(self.fill[c]);
            if c in self.bounds: s=s.clip(*self.bounds[c])
            a[c]=s.astype(np.float32)
        for c in self.cat: b[c]=z[c].astype('string').fillna(self.fill[c]).astype(str)
        return a,b
    def transform(self,X):
        a,b=self._clean(self.base(X)); blocks=[]
        if self.num: blocks.append(self.scaler.transform(a) if self.scaler is not None else a.to_numpy())
        if self.cat: blocks.append(self.ordinal.transform(b))
        return pd.DataFrame(np.concatenate(blocks,axis=1).astype(np.float32,copy=False),columns=self.features,index=X.index)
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
    return minority,majority,int(ct[majority]) if math.isinf(mult) else min(int(ct[majority]),math.floor(int(ct[minority])*mult)),int(ct[majority])

def resample(X,y,method,mult=2,k=5,ratio=4,seed=42):
    minority,majority,target,maj=sampling_target(y,mult); count=int(y.eq(minority).sum())
    X=X.reset_index(drop=True); y=y.reset_index(drop=True)
    if method=='미적용': return X,y,'샘플링 미적용'
    if method!='무작위 언더샘플링' and target<=count: return X,y,'이미 1:1 (변경 없음)'
    if method=='무작위 언더샘플링':
        goal=min(maj,max(count,math.floor(count*ratio)))
        if goal==maj:return X,y,'기존 비율이 목표 범위 이내입니다.'
        obj=RandomUnderSampler(sampling_strategy={majority:goal},random_state=seed); label=method
    elif method=='무작위 오버샘플링':
        obj=RandomOverSampler(sampling_strategy={minority:target},random_state=seed); label=method
    else: raise ValueError('SMOTE는 범주형 변수 정보와 함께 실행하세요.')
    a,b=obj.fit_resample(X,y); a.attrs['original_positions']=obj.sample_indices_.tolist(); return a,b,label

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
    if name==MODELS[2]:return RandomForestClassifier(random_state=seed,n_jobs=1,**p)
    if name==MODELS[3]:
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=seed,n_jobs=2,tree_method='hist',eval_metric='logloss',**p)
    if name==MODELS[4]:return MLPClassifier(random_state=seed,**{k:v for k,v in p.items() if k!='incremental'})
    raise ValueError('알 수 없는 모델')

def metrics(y,prob,threshold=.5):
    y=np.asarray(y); prob=np.asarray(prob); pred=(prob>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); pr,re,_=precision_recall_curve(y,prob)
    return {'Cut-off':float(threshold),'TP':int(tp),'TN':int(tn),'FP':int(fp),'FN':int(fn),'Accuracy':accuracy_score(y,pred),'Precision':precision_score(y,pred,zero_division=0),'Recall':recall_score(y,pred,zero_division=0),'F1-score':f1_score(y,pred,zero_division=0),'ROC-AUC':roc_auc_score(y,prob),'PR-AUC':auc(re,pr),'AP':average_precision_score(y,prob),'Specificity':tn/(tn+fp) if tn+fp else 0.,'FPR':fp/(fp+tn) if fp+tn else 0.,'FNR':fn/(fn+tp) if fn+tp else 0.}


class AnalysisEncoder:
    """Final model encoding, fitted on original Train, not resampled rows.
    Target encoding uses deterministic cross-fitted values for original training rows;
    generated rows use the full original training mapping (never holdout labels).
    """
    def __init__(self,method,cat,seed=42):
        self.method=method; self.cat=list(cat); self.seed=seed
    def fit(self,X,y):
        self.cols=list(X); self.cat=[c for c in self.cols if c in self.cat]; self.maps={}; self.prior=float(y.mean())
        self.groups=[]
        if self.method=='원-핫 인코딩':
            self.enc=make_encoder(X,self.cat)
            self.groups=[c for c in X if c not in self.cat]+[c for c,levels in zip(self.cat,self.enc.named_transformers_['cat'].categories_) for _ in levels] if self.cat else list(X)
        else:
            self.groups=list(X)
            for c in self.cat:
                if self.method=='빈도 인코딩': self.maps[c]=X[c].value_counts(normalize=True).to_dict()
                elif self.method=='타깃 인코딩': self.maps[c]=self._mapping(X[c],y,self.prior)
        return self
    @staticmethod
    def _mapping(x,y,prior):
        g=pd.DataFrame({'x':np.asarray(x),'y':np.asarray(y)}).groupby('x')['y'].agg(['sum','count'])
        return ((g['sum']+20*prior)/(g['count']+20)).to_dict()
    def transform(self,X):
        X=X[self.cols]
        if self.method=='원-핫 인코딩':return self.enc.transform(X).astype(np.float32,copy=False)
        a=X.to_numpy(dtype=np.float32,copy=True)
        for c,m in self.maps.items():a[:,self.cols.index(c)]=X[c].map(m).fillna(self.prior if self.method=='타깃 인코딩' else 0).to_numpy(np.float32)
        return a
    def fit_transform_train(self,X,y):
        self.fit(X,y); a=self.transform(X)
        if self.method!='타깃 인코딩' or not self.cat:return a
        from sklearn.model_selection import StratifiedKFold
        folds=min(5,int(y.value_counts().min()))
        if folds<2:raise ValueError('타깃 인코딩에 클래스별 2건 이상 필요')
        for tr,va in StratifiedKFold(folds,shuffle=True,random_state=self.seed).split(X,y):
            yy=y.iloc[tr]; prior=float(yy.mean())
            for c in self.cat:
                m=self._mapping(X[c].iloc[tr],yy,prior)
                a[va,self.cols.index(c)]=X[c].iloc[va].map(m).fillna(prior).to_numpy(np.float32)
        return a

def available_memory():
    import psutil
    avail=int(psutil.virtual_memory().available)
    for limit,used in [('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current'),('/sys/fs/cgroup/memory/memory.limit_in_bytes','/sys/fs/cgroup/memory/memory.usage_in_bytes')]:
        try:
            v=Path(limit).read_text().strip()
            if v!='max':avail=min(avail,max(0,int(v)-int(Path(used).read_text().strip())))
        except (OSError,ValueError):pass
    return avail

def memory_guard(extra,task):
    avail=available_memory(); budget=int(avail*.65)
    cap=os.getenv('FDS_EXTRA_MEMORY_MB')
    if cap:budget=min(budget,int(float(cap)*1024**2))
    if extra>budget:raise MemoryError(f'{task}: 추가 메모리 추정 {extra/1024**2:,.0f} MB, 안전 예산 {budget/1024**2:,.0f} MB. 표본·변수·모델 복잡도를 줄이세요.')

def matrix_bytes(x):
    if sparse.issparse(x):
        x=x.tocsr();return x.data.nbytes+x.indices.nbytes+x.indptr.nbytes
    return x.nbytes

def fit_model(name,p,X,y,seed,validation=None,progress=None):
    m=model_factory(name,p,seed)
    extra=matrix_bytes(X)*2+len(y)*24
    if name==MODELS[2]:
        depth=p['max_depth']; nodes=min(2**(depth+1)-1,2*len(y)//p['min_samples_leaf']+1)
        extra+=p['n_estimators']*nodes*96+len(y)*16
    if name==MODELS[3]:extra+=matrix_bytes(X)*2
    if name==MODELS[4]:extra+=matrix_bytes(X)+sum(a*b for a,b in zip((X.shape[1],)+tuple(p['hidden_layer_sizes']),tuple(p['hidden_layer_sizes'])+(1,)))*32
    memory_guard(extra,'모델 학습')
    if name!=MODELS[4] or not p.get('incremental'):
        m.fit(X,y);return m
    # Minibatch epochs; validation log loss only for early stopping. No Test use.
    from sklearn.metrics import log_loss
    m.set_params(early_stopping=False,max_iter=1)
    rng=np.random.default_rng(seed); yy=np.asarray(y); best=None; loss=np.inf; stale=0
    for epoch in range(p['max_iter']):
        order=rng.permutation(len(yy))
        for start in range(0,len(yy),p['batch_size']):
            ids=order[start:start+p['batch_size']];m.set_params(batch_size=min(p['batch_size'],len(ids)));m.partial_fit(X[ids],yy[ids],classes=np.array([0,1]))
        if progress:progress((epoch+1)/p['max_iter'])
        if p['early_stopping'] and validation is not None:
            xv,yv=validation; value=log_loss(yv,np.concatenate([m.predict_proba(xv[i:i+50000]) for i in range(0,len(yv),50000)]),labels=[0,1])
            if value<loss-1e-5:loss=value;best=(copy.deepcopy(m.coefs_),copy.deepcopy(m.intercepts_));stale=0
            else:stale+=1
            if stale>=p.get('n_iter_no_change',10):break
    if best is not None:m.coefs_,m.intercepts_=best
    return m

def positive_prob(m,x):return m.predict_proba(x)[:,list(m.classes_).index(1)].astype(np.float32)

def duplicate_report(data,split=None,target=TARGET):
    cols=[c for c in data if c!=target and c!=TARGET]
    h=pd.util.hash_pandas_object(data[cols],index=False)
    rows=[{'검사':'전체 입력 특성 중복 (첫 행 제외)','건수':int(h.duplicated().sum()),'분모':len(h)}]
    if split:
        for a,b in [('Train','Validation'),('Train','Test'),('Validation','Test')]:
            ha=h.loc[split[a][1].index];hb=h.loc[split[b][1].index]
            rows.append({'검사':f'{a} → {b} 동일 특성 행','건수':int(hb.isin(ha).sum()),'분모':len(hb)})
    return pd.DataFrame(rows)

def diagnostic_scores(X,y,V,z,cat,seed=42):
    rows=[]
    if len(X)>20000:
        ids,_=train_test_split(np.arange(len(X)),train_size=20000,stratify=y,random_state=seed); X=X.iloc[ids];y=y.iloc[ids]
    if len(V)>10000:
        ids,_=train_test_split(np.arange(len(V)),train_size=10000,stratify=z,random_state=seed); V=V.iloc[ids];z=z.iloc[ids]
    if y.nunique()!=2 or z.nunique()!=2:raise ValueError('단일 변수 점검 표본에 두 클래스가 필요합니다.')
    # shallow univariate trees; categories use one-hot, no artificial ordering.
    for c in X:
        enc=make_encoder(X[[c]],[c] if c in cat else [])
        m=DecisionTreeClassifier(max_depth=3,min_samples_leaf=5,random_state=seed).fit(enc.transform(X[[c]]),y)
        pr=positive_prob(m,enc.transform(V[[c]]))
        rows.append({'변수':c,'Validation ROC-AUC':roc_auc_score(z,pr),'Validation AP':average_precision_score(z,pr),'학습 표본 수':len(y),'검증 표본 수':len(z)})
    return pd.DataFrame(rows).sort_values('Validation ROC-AUC',ascending=False)

def importance(m,encoder,V,y,seed=42):
    # validation permutation AP, original variables; bounded stratified sample.
    if len(V)>2000:
        idx,_=train_test_split(np.arange(len(V)),train_size=2000,stratify=y,random_state=seed)
        V=V.iloc[idx];y=y.iloc[idx]
    if y.nunique()!=2:return pd.DataFrame()
    base=average_precision_score(y,positive_prob(m,encoder.transform(V)))
    rng=np.random.default_rng(seed);rows=[]
    for c in V:
        w=V.copy();w[c]=rng.permutation(w[c].to_numpy())
        score=average_precision_score(y,positive_prob(m,encoder.transform(w)))
        rows.append({'변수':c,'AP 감소량':base-score,'검증 표본 수':len(y)})
    return pd.DataFrame(rows).sort_values('AP 감소량',ascending=False)

