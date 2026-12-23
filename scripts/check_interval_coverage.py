"""Does each 95% interval method contain the true value 95% of the time?

Artificial cohorts only (4,240 patients, about 14% events), 5-fold CV repeated 5 times.

    python -W ignore scripts/check_interval_coverage.py 300      # about 2.5 minutes on 4 cores
"""
import time,sys,warnings;warnings.filterwarnings('ignore')
import numpy as np
from scipy import stats
from joblib import Parallel,delayed
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
N,P,B=4240,15,400
beta=np.array([.6,.3,.3,.2,.2,.15,.1,.1]+[0]*7)
def draw(r,n):
    X=r.normal(size=(n,P));eta=X@beta+.15*X[:,0]*X[:,1]-2.05
    return X,(r.random(n)<1/(1+np.exp(-eta))).astype(int)
def models():
    return [LogisticRegression(C=.1),HistGradientBoostingClassifier(max_iter=40,learning_rate=.08,max_leaf_nodes=6,early_stopping=False)]
def one(i):
    with threadpool_limits(1):
        r=np.random.default_rng(i);X,y=draw(r,N);XT,yT=draw(r,20000)
        cnt=r.multinomial(N,np.full(N,1/N),size=B).astype(np.float32)
        auc=np.zeros((25,2));bt=np.zeros((B,2));true=np.zeros((25,2));j=0
        for s in range(5):
            for tr,te in StratifiedKFold(5,shuffle=True,random_state=s).split(X,y):
                for m,mod in enumerate(models()):
                    mod.fit(X[tr],y[tr]);p=mod.decision_function(X[te]);t=y[te]
                    auc[j,m]=roc_auc_score(t,p)
                    if s==0: true[j,m]=roc_auc_score(yT,mod.decision_function(XT))
                    a,b=p[t==1][:,None],p[t==0][None];w=((a>b)+.5*(a==b)).astype(np.float32)
                    c=cnt[:,te];wp,wn=c[:,t==1],c[:,t==0]
                    bt[:,m]+=((wp@w)*wn).sum(1)/(wp.sum(1)*wn.sum(1))/25
                j+=1
        return auc,bt,true[:5].mean(0),y.mean()
t0=time.time();S=int(sys.argv[1])
R=Parallel(4)(delayed(one)(i) for i in range(S))
target=np.mean([x[2] for x in R],0);print('sims',S,'prev',np.mean([x[3] for x in R]).round(3),'true AUROC LR,GB',target.round(4),'diff',round(target[0]-target[1],4))
for lab,g,tv in(('AUROC of LR',lambda A:A[...,0],target[0]),('AUROC of GB',lambda A:A[...,1],target[1]),('LR - GB',lambda A:A[...,0]-A[...,1],target[0]-target[1])):
    cov={k:[] for k in('naive 25 folds','Nadeau-Bengio','patient bootstrap')};wid={k:[] for k in cov}
    est=[]
    for a,b,_,_ in R:
        d,q=g(a),g(b);m=d.mean();est.append(m);sd=d.std(ddof=1);t=stats.t.ppf(.975,24)
        for k,(lo,hi) in {'naive 25 folds':(m-t*sd/5,m+t*sd/5),'Nadeau-Bengio':(m-t*sd*np.sqrt(1/25+1/4),m+t*sd*np.sqrt(1/25+1/4)),'patient bootstrap':tuple(np.percentile(q,[2.5,97.5]))}.items():
            cov[k].append(lo<=tv<=hi);wid[k].append((hi-lo)/2)
    print(lab,'bias %.4f true SD %.4f'%(np.mean(est)-tv,np.std(est)),{k:(round(np.mean(cov[k]),3),'±%.4f'%np.mean(wid[k])) for k in cov})
print('seconds',round(time.time()-t0))
