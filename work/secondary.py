"""Reconstruct scores from every published aggregate, and full RB2 point radii.

The six-domain point analysis uses the published Ties numbers. It has no
prompt-level bootstrap interpretation. The main five-domain analysis is separate.
"""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from analyze import greedy, lp, run, SEED
from prepare import ROOT, OUT, save

def main():
    secondary=[]
    for b in ('rb1','rb2'):
        plan=pd.read_csv(OUT/f'{b}_weights.csv')
        included=set(pd.read_csv(OUT/f'{b}_ranking.csv').model)
        results=[]
        base=ROOT/'data'/(b+'-results')/'eval-set'
        for file in sorted(base.rglob('*.json')):
            d=json.loads(file.read_bytes())
            if not all(s in d and np.isfinite(d[s]) for s in plan.subset):
                continue
            name=file.relative_to(base).with_suffix('').as_posix()
            means={s:np.average(block.subset.map(d),weights=block.weight) for s,block in plan.groupby('section')}
            if b=='rb2':
                means['Ties']=d['Ties']
            results.append(dict(model=name,eligible=name in included,overall=np.mean(list(means.values())),**means))
        rank=pd.DataFrame(results).sort_values(['overall','model'],ascending=[False,True])
        rank.to_csv(OUT/f'{b}_official_aggregates.csv',index=False)
        if b=='rb1': continue
        coords=[*plan.subset,'Ties']
        for cohort,rr in [('eligible',rank[rank.eligible]),('all published',rank)]:
            z=rr[coords].to_numpy()
            w=np.full(len(coords),1/len(coords))
            for i,j in sorted(set(combinations(range(10),2)) | {(i,i+1) for i in range(19)}):
                d=z[i]-z[j]
                r,_=lp(d,w,np.zeros(len(w),int))
                g=greedy(d,w,np.zeros(len(w),int))[0][0]
                assert np.isclose(r,g)
                secondary.append(dict(cohort=cohort,rank_a=i+1,rank_b=j+1,model_a=rr.model.iat[i],
                                      model_b=rr.model.iat[j],gap=d@w,radius=r))
    save(secondary,'rb2_six_domain_pairs')
    pairs,winners,_ = run('rb2', SEED+1, all_complete=True)
    save(pairs,'rb2_all_complete_pairs')
    save(winners,'rb2_all_complete_winners')

if __name__=='__main__':
    main()
