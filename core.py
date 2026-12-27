import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.preprocessing import StandardScaler
import copy, random
FEATURES=['Tn','Tx','Tavg','RH_avg','ss','ff_x','ff_avg']
LABELS=['Rendah','Sedang','Tinggi']
SPECS=[('MLP (32)','mlp',[32]),('MLP (64,32)','mlp',[64,32]),('SimpleRNN','rnn',[32]),('LSTM','lstm',[32]),('GRU','gru',[32])]
def seed(n=42):
    random.seed(n); np.random.seed(n); torch.manual_seed(n); torch.set_num_threads(2)
def label(rr):
    return np.where(rr<=20,0,np.where(rr<=50,1,2))
def prepare(path):
    df=pd.read_csv(path); df=df[df.station_id.isin([96011,96017])].copy()
    df['date']=pd.to_datetime(df.date,format='%d-%m-%Y'); df=df.sort_values(['station_id','date'])
    return df

def windows(df, scaler=None):
    # Require seven consecutive previous days from the same station.
    X=[]; y=[]; dates=[]; stations=[]; prev=[]
    for sid,g in df.groupby('station_id'):
        g=g.sort_values('date').reset_index(drop=True)
        a=g[FEATURES].to_numpy(dtype=float); d=g.date.to_numpy(); rr=g.RR.to_numpy(dtype=float)
        for i in range(7,len(g)):
            if not np.isfinite(rr[i]) or rr[i]<0: continue
            if not np.all(np.diff(d[i-7:i+1])==np.timedelta64(1,'D')): continue
            X.append(a[i-7:i]); y.append(int(label(rr[i]))); dates.append(d[i]); stations.append(sid)
            prev.append(int(label(rr[i-1])) if np.isfinite(rr[i-1]) and rr[i-1]>=0 else -1)
    X=np.asarray(X); y=np.asarray(y); dates=pd.to_datetime(dates); stations=np.asarray(stations); prev=np.asarray(prev)
    train=dates.year<=2017; val=(dates.year>=2018)&(dates.year<=2019); test=dates.year==2020
    # Impute using training windows only; standardize using training only.
    flat=X[train].reshape(-1,len(FEATURES)); med=np.nanmedian(flat,axis=0)
    X=np.where(np.isnan(X),med,X)
    scaler=StandardScaler().fit(X[train].reshape(-1,len(FEATURES)))
    X=scaler.transform(X.reshape(-1,len(FEATURES))).reshape(X.shape).astype('float32')
    return X,y,dates,stations,prev,train,val,test,med,scaler
class Net(nn.Module):
    def __init__(self,kind,units):
        super().__init__(); self.kind=kind
        if kind=='mlp':
            layers=[nn.Flatten()]; n=7*len(FEATURES)
            for u in units: layers += [nn.Linear(n,u),nn.ReLU()]; n=u
            layers += [nn.Linear(n,3)]; self.net=nn.Sequential(*layers)
        else:
            cls={'rnn':nn.RNN,'lstm':nn.LSTM,'gru':nn.GRU}[kind]
            self.seq=cls(len(FEATURES),units[0],batch_first=True); self.out=nn.Linear(units[0],3)
    def forward(self,x):
        if self.kind=='mlp': return self.net(x)
        out,_=self.seq(x); return self.out(out[:,-1,:])
def predict(model,x):
    model.eval()
    with torch.no_grad(): return torch.cat([model(b) for b in torch.tensor(x).split(256)]).argmax(1).numpy()
def metrics(y,p):
    pr,re,f,_=precision_recall_fscore_support(y,p,labels=[0,1,2],average='macro',zero_division=0)
    return dict(accuracy=accuracy_score(y,p),precision=pr,recall=re,macro_f1=f)
def train_model(kind,units,X,y,V,v,weights,epochs=20,lr=.001):
    seed(); model=Net(kind,units); opt=torch.optim.Adam(model.parameters(),lr=lr)
    loss=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32)); xt=torch.tensor(X); yt=torch.tensor(y,dtype=torch.long)
    best=-1; state=None; history=[]
    for epoch in range(epochs):
        model.train(); total=0
        for idx in torch.randperm(len(xt)).split(128):
            opt.zero_grad(); l=loss(model(xt[idx]),yt[idx]); l.backward(); opt.step(); total+=l.item()*len(idx)
        score=metrics(v,predict(model,V))['macro_f1']; history.append((epoch+1,total/len(xt),score))
        if score>best: best=score; state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state); return model,best,history
