"""Count and rank ablations for the main design."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import binom

here = Path(__file__).resolve().parent
root = here.parent / 'reproduction'
sys.path.insert(0, str(root/'study'))
from smooth_proof import uniform

N, n, k = 5000, 2500, 2251
keys = ['suite','dataset','model']
data = pd.read_csv(root/'results/census/frequencies.csv', keep_default_na=False)
data = data.merge(pd.read_csv(root/'results/mse.csv', keep_default_na=False),
                  on=keys+['K'], validate='one_to_one')
assert len(data)==1791

def action(name):
    entries = json.loads((root/f'study/{name}_design.json').read_text())
    return np.array(next(r['action'] for r in entries if r['N']==N))/1e16

x = np.arange(N+1)
base = action('decision')
opt = action('smooth')
u, den = uniform(N,n,k)
posterior = np.array([v/den for v in u])
inside = abs(x-4500) <= 78
rules = {'Restricted':opt, 'Hard':np.where(inside,base,posterior),
         'Soft':np.array(json.loads((here/'soft.json').read_text()))/1e16}
for label, mask in [('inside',inside),('outside',~inside)]:
    for name, replacement in [('Minimax',base),('Uniform',posterior)]:
        rules[label+' -> '+name] = np.where(mask,replacement,opt)

binary = data[data.K==2]
q = np.array([int(s.split()[0])/M for s,M in zip(binary.ranks,binary.source_n)])
losses = []
for block in np.array_split(q,20):
    weights = binom.pmf(x,N,block[:,None])
    target = binom.cdf(k-1,n,block)[:,None]
    losses.append(pd.DataFrame({name:(weights*(a-target)**2).sum(1) for name,a in rules.items()}))
scores = pd.concat(losses)
np.testing.assert_allclose(scores.Restricted,binary.Restricted,atol=1e-11)
rmse = scores.mean()**.5
print('Binary RMSE')
print(rmse)
for name in ('Hard','Soft'):
    print(name,'relative reduction %.2f%%' % (100*(1-rmse.Restricted/rmse[name])))

# Conditioning on no intermediate ranks leaves only first and last ranks.
multi = data[data.K>2].merge(pd.read_csv(here/'rank_gate.csv',keep_default_na=False),
                             on=keys,validate='one_to_one')
bounds = next(v for v in json.loads((root/'results/correction/adaptive_rank.json').read_text()) if v['N']==N)
trim = np.where(x<bounds['lo'],1.,np.where(x>bounds['hi'],0.,base))
def gated(row):
    freq = list(map(int,row.ranks.split()))
    h = freq[0]+freq[-1]
    if h==0:
        return row.always
    w = binom.pmf(x,N,freq[0]/h)
    w /= w.sum()
    def loss(a):
        return (1+(row.K-1)*a-row.target)**2
    if h==sum(freq):
        return w@loss(base)
    return max(0.,row.always+(h/sum(freq))**N*(w@(loss(base)-loss(trim))))
assert len(multi)==632
multi['recomputed'] = [gated(row) for row in multi.itertuples()]
np.testing.assert_allclose(multi.recomputed,multi.Conditional,atol=1e-10)
for name in ['Minimax','always','recomputed']:
    print(name,'RMSE %.5f' % (multi[name].mean()**.5),'tables at or above one label',sum(multi[name]>=1))
