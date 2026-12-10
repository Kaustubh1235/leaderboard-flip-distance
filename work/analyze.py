"""Exact LPs, constructive verification, prompt bootstrap, and robustness summaries."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import spearmanr
from prepare import OUT, save

REPS, SEED, TOL = 2000, 20261206, 1e-12
VARIANTS = ('U','S','Sec')


def geometry(plan, variant):
    """Return mapping from subset to analysis coordinates, nominal weights and blocks."""
    w = plan.weight.to_numpy()
    names = plan.subset.to_list()
    group, sections = pd.factorize(plan.section, sort=False)
    if variant == 'Sec':
        totals = np.bincount(group, weights=w)
        transform = np.eye(len(totals))[group] * (w/totals[group])[:,None]
        return transform, totals, np.zeros(len(totals),int), list(sections)
    return np.eye(len(w)), w, group if variant=='S' else np.zeros(len(w),int), names


def lp(delta, w, group):
    """Rows of delta must all have nonpositive weighted mean at the witness."""
    n = len(w)
    delta = np.atleast_2d(delta)
    eye = np.eye(n)
    blocks = np.eye(group.max()+1)[group].T
    A = np.block([[eye,-eye],[-eye,-eye],[delta,np.zeros_like(delta)]])
    solution = linprog(np.r_[w*0,np.ones(n)/2],A_ub=A,b_ub=np.r_[w,-w,np.zeros(len(delta))],
                       A_eq=np.c_[blocks,blocks*0],b_eq=blocks@w,bounds=(0,None),method='highs',
                       options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    if solution.status == 2:
        return np.inf,None
    if not solution.success:
        raise RuntimeError(solution.message)
    x = solution.x[:n]
    radius = np.abs(x-w).sum()/2
    assert np.max(delta@x)<1e-8 and np.max(np.abs(blocks@(x-w)))<1e-8
    assert abs(radius-solution.fun)<1e-8
    return radius,x


def greedy(delta, w, group):
    """Batch fractional-knapsack solution; return radius, transfers, recipients and minimum gap."""
    d = np.atleast_2d(np.asarray(delta, dtype=float))
    recipients = np.empty_like(d, dtype=int)
    for k in np.unique(group):
        idx = np.flatnonzero(group==k)
        recipients[:,idx] = idx[np.argmin(d[:,idx],axis=1),None]
    mins = np.take_along_axis(d,recipients,axis=1)
    gain = d-mins
    order = np.argsort(-gain,axis=1,kind='stable')
    rates = np.take_along_axis(gain,order,axis=1)
    capacity = w[order]
    reductions = capacity*rates
    before = np.cumsum(reductions,axis=1)-reductions
    gap = d@w
    residual = np.maximum(0,gap[:,None]-before)
    mass = np.minimum(capacity,np.divide(residual,rates,out=np.zeros_like(rates),where=rates>TOL))
    minimum = mins@w
    radius = np.where(minimum>TOL,np.inf,np.where(gap<=TOL,0,mass.sum(axis=1)))
    transfers = np.zeros_like(d)
    np.put_along_axis(transfers,order,mass,axis=1)
    return radius,transfers,recipients,minimum


def bootstrap(y, items, clusters, plan, rng):
    boot = np.empty((REPS,len(y),len(plan)))
    for k,s in enumerate(plan.subset):
        mask = items==s
        unique, inv, counts = np.unique(clusters[mask],return_inverse=True,return_counts=True)
        block = np.zeros((len(unique),len(y)))
        np.add.at(block,inv,y[:,mask].T)
        mult = rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=REPS)
        boot[:,:,k] = (mult@block)/(mult@counts)[:,None]
    return boot


def inputs(b, all_complete=False):
    pack = np.load(OUT/f'{b}_aligned.npz')
    score_file = 'all_complete_scores' if all_complete else 'ranking'
    scores = pd.read_csv(OUT/f'{b}_{score_file}.csv')
    rows = pd.Index(pack['models']).get_indexer(scores.model)
    assert min(rows)>=0
    y,items = pack['outcomes'][rows],pack['subset']
    plan = pd.read_csv(OUT/f'{b}_weights.csv')
    acc = np.stack([y[:,items==s].mean(axis=1) for s in plan.subset],axis=1)
    assert np.max(np.abs(acc@plan.weight-scores.overall))<1e-12
    return scores.model.to_numpy(),acc,y,items,pack['cluster'],plan


def run(b, seed, all_complete=False):
    names,acc,y,items,clusters,plan = inputs(b, all_complete)
    boot = bootstrap(y[:20],items,clusters,plan,np.random.default_rng(seed))
    pairs = sorted(set(combinations(range(10),2)) | {(i,i+1) for i in range(19)})
    results,winners,moves = [],[],[]
    for v in VARIANTS:
        transform,w,group,labels = geometry(plan,v)
        z = acc@transform
        for i,j in pairs:
            delta=z[i]-z[j]
            radius,witness=lp(delta,w,group)
            r,m,recipient,minimum=greedy(delta,w,group)
            assert np.isinf(radius)==np.isinf(r[0])
            if np.isfinite(radius):
                assert abs(radius-r[0])<1e-8
                greedy_w = w-m[0]+np.bincount(recipient[0],weights=m[0],minlength=len(w))
                assert max(-greedy_w)<1e-10 and greedy_w@delta<1e-10
                for a in np.flatnonzero(m[0]>TOL):
                    moves.append(dict(benchmark=b,variant=v,rank_a=i+1,rank_b=j+1,donor=labels[a],
                                      recipient=labels[recipient[0,a]],mass=m[0,a]))
            bd = (boot[:,i]-boot[:,j])@transform
            br = greedy(bd,w,group)[0]
            lo,hi=np.quantile(br,[.025,.975],method='inverted_cdf')
            gaps = bd@w
            results.append(dict(benchmark=b,variant=v,rank_a=i+1,rank_b=j+1,model_a=names[i],model_b=names[j],
                                top10=j<10,adjacent20=j==i+1,gap=delta@w,radius=radius,closed_form=r[0],
                                minimum_gap=minimum[0],ci_low=lo,ci_high=hi,p_reversed=(gaps < -TOL).mean(),
                                p_tied=(abs(gaps)<=TOL).mean(),p_infeasible=np.isinf(br).mean(),
                                witness_weights=json.dumps(dict(zip(labels,witness))) if witness is not None else ''))
        for i,model in enumerate(names):
            r,x = lp(z-z[i],w,group)
            winners.append(dict(benchmark=b,variant=v,rank=i+1,model=model,radius=r,
                                witness_weights=json.dumps(dict(zip(labels,x))) if x is not None else ''))
    return results,winners,moves


def summarize(pairs):
    rows = []
    for (b,v),group in pairs.groupby(['benchmark','variant']):
        for cohort in ('top10','adjacent20'):
            d=group[group[cohort]]
            for label,mask in [('all',np.ones(len(d),bool)),('gap <= 1 pp',d.gap <= .01+TOL),
                               ('gap > 1 pp',d.gap > .01+TOL)]:
                small=d[mask]
                if small.empty: continue
                q=small.radius
                rho=spearmanr(small.gap,q).statistic if small.gap.nunique()>1 and q.nunique()>1 else np.nan
                rows.append(dict(benchmark=b,variant=v,cohort=cohort,gap_group=label,n=len(q),
                                 finite=np.isfinite(q).sum(),tie_only=((small.minimum_gap.abs()<=TOL)&np.isfinite(q)).sum(),
                                 lower_quartile=q.quantile(.25,interpolation='nearest'),median=np.median(q),
                                 upper_quartile=q.quantile(.75,interpolation='nearest'),
                                 at_005=(q<=.05+TOL).sum(),at_010=(q<=.10+TOL).sum(),
                                 fraction_005=(q<=.05+TOL).mean(),fraction_010=(q<=.10+TOL).mean(),spearman=rho,
                                 median_p_reversed=small.p_reversed.median(),ci_infinite=np.isinf(small.ci_high).sum()))
    return rows


def sensitivity():
    all_data={b:inputs(b) for b in ('rb1','rb2')}
    common=sorted(set(all_data['rb1'][0]) & set(all_data['rb2'][0]))
    rows=[]
    def profile(b,label,names,A,w):
        ranks=np.lexsort((names,-(A@w)))
        r=[]
        for i,j in combinations(ranks[:10],2):
            r.append(lp(A[i]-A[j],w,np.zeros(len(w),int))[0])
        rows.append(dict(benchmark=b,cohort=label,models=len(A),n=len(r),at_005=np.sum(np.array(r)<=.05+TOL),
                         at_010=np.sum(np.array(r)<=.1+TOL),median=np.median(r),leader=names[ranks[0]]))
    for b,(names,A,_,_,_,plan) in all_data.items():
        ind=pd.Index(names).get_indexer(common)
        profile(b,'common file names',names[ind],A[ind],plan.weight.to_numpy())
    ref=pd.read_csv(OUT/'rb2_all_complete_scores.csv')
    cols=all_data['rb2'][-1].subset.to_list()
    for label,d in [('eligible',ref[ref.included]),('all complete',ref)]:
        profile('rb2',label+' five domains from items',d.model.to_numpy(),d[cols].to_numpy(),np.full(5,.2))
        official=pd.read_csv(OUT/'rb2_reproduction.csv').query("level=='stored subset'").pivot(index='model',columns='label',values='reference')
        A=official.loc[d.model,cols].to_numpy()
        profile('rb2',label+' six stored domains',d.model.to_numpy(),np.c_[A,d.official_Ties],np.full(6,1/6))
    save(rows,'sensitivity')

if __name__ == '__main__':
    pairs,winners,moves=[],[],[]
    for idx,b in enumerate(('rb1','rb2')):
        p,w,m=run(b,SEED+idx)
        pairs+=p
        winners+=w
        moves+=m
    save(pairs,'pairs')
    save(winners,'winning_radii')
    save(moves,'transfers')
    P=pd.DataFrame(pairs)
    save(summarize(P),'summary')
    W=pd.DataFrame(winners)
    save([dict(benchmark=b,variant=v,radius=r,count=int((d.radius<=r+TOL).sum()))
          for (b,v),d in W.groupby(['benchmark','variant'])
          for r in sorted(set([0,.05,.1,.25,.5,1,*d.radius[np.isfinite(d.radius)]]))],'winner_curve')
    M=pd.DataFrame(moves)
    leads=[]
    for role in ('donor','recipient'):
        cols=['benchmark','variant','rank_a','rank_b',role]
        distinct=M[M.rank_b<=10].groupby(cols,as_index=False).mass.sum()
        for (b,v,label),d in distinct.groupby(['benchmark','variant',role]):
            leads.append(dict(benchmark=b,variant=v,role=role,subset=label,pairs=len(d),total_mass=d.mass.sum()))
    save(leads,'drivers')
    sensitivity()
    finite=P[np.isfinite(P.radius)]
    print(json.dumps(dict(reps=REPS,seeds=[SEED,SEED+1],confidence=.95,LPs=len(P),
                          finite_LPs=len(finite),infeasible_LPs=len(P)-len(finite),
                          max_LP_error=max(abs(finite.radius-finite.closed_form)),winner_LPs=len(W)),indent=2))
