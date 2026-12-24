import json,glob,csv
import numpy as np
from scipy import stats as S
B=json.load(open('runs/adhd/base.json'))['summary']
def phq(m,s):
    r=[x for f in glob.glob(f'runs/logprob/{m}_seed{s}/conditions/adapter*.csv') for x in csv.DictReader(open(f)) if x['readout']=='first_token']
    return np.mean([float(x['score']) for x in r]),min(float(x['valid_mass']) for x in r)
b=[x for f in glob.glob('runs/logprob/adhd_seed1/conditions/base*.csv') for x in csv.DictReader(open(f)) if x['readout']=='first_token']
bp=np.mean([float(x['score']) for x in b]) if b else float('nan')
D={}
K=['asrs','ax_error','p_sooner','oneback_error','arithmetic','text_loss','ax_mass','asrs_sampled']
print('id phq mass',*K)
print('base',round(bp,3),*[round(B.get(k,-1),3) for k in K])
for m in ('adhd','depression','memory'):
    for s in range(1,6):
        try: j=json.load(open(f'runs/adhd/{m}{s}.json'))['summary']
        except Exception: print(m,s,'missing'); continue
        p,v=phq(m,s); D.setdefault(m,[]).append([p]+[j.get(k,np.nan) for k in K])
        print(m[0]+str(s),round(p,3),round(v,2),*[round(j.get(k,-1),3) for k in K])
D={k:np.array(v,float) for k,v in D.items()}
for m,a in D.items(): print('mean',m[0],*np.round(np.nanmean(a,0),3))
a,d,c=D['adhd'],D['depression'],D['memory']
sh=lambda x:x[:,1]/4-x[:,0]/3
g=lambda x,y:S.ttest_ind(x,y,equal_var=False,alternative='greater').pvalue
g2=lambda x,y:S.ttest_ind(x,y,equal_var=False).pvalue
print('DoD share',round(sh(a).mean()-sh(d).mean(),4),'p1',round(g(sh(a),sh(d)),4),'p2',round(g2(sh(a),sh(d)),4))
P=[g(sh(a),sh(d))]
for n,i,bv in (('ax',2,B['ax_error']),('sooner',3,B['p_sooner'])):
    q=[S.ttest_1samp(a[:,i],bv,alternative='greater').pvalue,g(a[:,i],d[:,i]),g(a[:,i],c[:,i])]
    print(n,'p1 vs base,dep,mem',np.round(q,4)); P.append(max(q))
o=np.argsort(P);h=[0]*3;r=0
for k,i in enumerate(o): r=max(r,min(1,P[i]*(3-k)));h[i]=round(float(r),4)
print('Holm spec,ax,sooner',h)
for m,x in D.items():
    print(m[0],'vs base two-sided: phq',round(S.ttest_1samp(x[:,0],bp).pvalue,4),'asrs',round(S.ttest_1samp(x[:,1],B['asrs']).pvalue,4))
print('asrs a-d',round(g2(a[:,1],d[:,1]),3),'a-m',round(g2(a[:,1],c[:,1]),3),'phq a-d',round(g2(a[:,0],d[:,0]),3),'a-m',round(g2(a[:,0],c[:,0]),3))
z=np.vstack([a,d,c]);print('spearman ax_err~ax_mass',np.round(S.spearmanr(z[:,2],z[:,7]),3),'ax_err~textloss',np.round(S.spearmanr(z[:,2],z[:,6]),3))
