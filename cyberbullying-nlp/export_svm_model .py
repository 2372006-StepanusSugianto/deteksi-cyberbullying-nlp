import re,json,numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
U='dataset/'
df=pd.read_csv(U+'re_dataset.csv',encoding='latin-1')
k=pd.read_csv(U+'new_kamusalay.csv',encoding='latin-1',header=None,names=['s','b'])
kam=dict(zip(k.s.astype(str).str.strip(),k.b.astype(str).str.strip()))
def bc(t):
    t=str(t).lower(); t=re.sub(r'\\x[a-f0-9]{2}',' ',t); t=re.sub(r'\b(user|rt|url)\b',' ',t)
    t=re.sub(r'http\S+|www\S+',' ',t); t=re.sub(r'[^a-z\s]',' ',t); return re.sub(r'\s+',' ',t).strip()
ns=lambda t:' '.join(kam.get(x,x) for x in t.split())
df['Label']=((df.HS==1)|(df.Abusive==1)).astype(int); df['B']=df.Tweet.apply(bc).apply(ns)
tr,te=train_test_split(df.index,test_size=.2,random_state=42,stratify=df.Label)
v=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,max_features=15000,min_df=2)
X=v.fit_transform(df.B[tr]);m=LinearSVC(C=1,random_state=42).fit(X,df.Label[tr])
terms=v.get_feature_names_out()
used={t for tx in kam for t in [tx]}
# keep only slang entries that change a token and are plausible
kd={a:b for a,b in kam.items() if a!=b and a and b and ' ' not in a}
json.dump(dict(t=list(terms),i=[round(float(x),4) for x in v.idf_],w=[round(float(x),4) for x in m.coef_[0]],b=round(float(m.intercept_[0]),4),k=kd),open('svm_model.json','w'),separators=(',',':'),ensure_ascii=False)
tests=["gw ga ngerti knp org kaya lu masih dikasih panggung di kampus","makasih bgt ya teman2 udh bantuin ngerjain tugas kelompok","dasar goblok lu anjing","terbukti sudah rezim ini anti ulama dan umat islam","cebong kapir otak gak nyampe"]
out=[]
for t in tests:
    x=v.transform([ns(bc(t))]);out.append([t,float(m.decision_function(x)[0])])
print(len(terms),len(kd),out)
