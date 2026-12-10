"""Generate manuscript tables, input diagnostics, and paper-ready case values."""
import json
import numpy as np
import pandas as pd
from prepare import OUT, save
from analyze import TOL, SEED, REPS

def f(x,n=3):
    return r'$\infty$' if np.isinf(x) else f'{x:.{n}f}'

def tab(name, spec, header, rows):
    content = [r'\begin{tabular}{'+spec+'}',r'\hline',header+r' \\',r'\hline']
    content += [' & '.join(row)+r' \\' for row in rows]
    content += [r'\hline',r'\end{tabular}']
    (OUT/(name+'.tex')).write_text('\n'.join(content)+'\n')

def main():
    read=lambda n: pd.read_csv(OUT/(n+'.csv'))
    summ=read('summary')
    rows=[]
    for b in ('rb1','rb2'):
        for variant in ('U','S','Sec'):
            d=summ[(summ.benchmark==b)&(summ.variant==variant)&(summ.gap_group=='all')]
            top=d[d.cohort=='top10'].iloc[0]
            adj=d[d.cohort=='adjacent20'].iloc[0]
            rows.append([b.upper(),variant,str(top.finite),f(top['median']),str(top.at_005),
                         str(top.at_010),str(adj.at_005),str(adj.at_010)])
    tab('radius_table','@{}llrrrrrr@{}',r' & & \multicolumn{4}{c}{Top ten (45 pairs)} & \multicolumn{2}{c}{Adjacent (19)} \\'+ '\n' + r'Board & Mix & Fin. & Median & $.05$ & $.10$ & $.05$ & $.10$',rows)
    pairs=read('pairs')
    cases=pairs[(pairs.variant=='U')&(pairs.rank_a.isin([1,2]))&(pairs.rank_b==pairs.rank_a+1)].copy()
    cases.to_csv(OUT/'case_values.csv',index=False)
    rows=[]
    for d in cases.itertuples():
        rows.append([d.benchmark.upper(),f'{d.rank_a}--{d.rank_b}',f(d.gap*100,2),f(d.radius),
                     f'{f(d.ci_low)}--{f(d.ci_high)}',f'{d.p_reversed*100:.2f}'])
    tab('case_table','@{}llrrrr@{}',r'Board & Ranks & Gap (pp) & Radius & 95\% interval & Rev. (\%)',rows)
    diag={}
    for b in ('rb1','rb2'):
        a=read(b+'_audit')
        rep=read(b+'_reproduction')
        diag[b]=dict(reasons=a.groupby(['item_source','reason'],dropna=False).size().to_string(),
                     primary_matching=a[a.included].matching.value_counts().to_dict(),
                     missing_official=a[a.included & ~a.has_official_subsets].model.tolist(),
                     official_complete=len(read(b+'_official_aggregates')))
        for label,rep_slice in [('complete',rep),('eligible',rep[rep.model.isin(a[a.included].model)])]:
            diag[b][label]=rep_slice.groupby('level').abs_error.agg(['count','max','mean']).to_dict('index')
        if b=='rb2':
            diag[b]['corrected_id_counts']=a.repaired_ids.value_counts().to_dict()
    ties=read('rb2_ties_check')
    dif=(ties.naive_item_mean-ties.stored_Ties).abs()
    diag['ties']=dict(fully_observed=int(dif.count()),missing=int(dif.isna().sum()),median_abs_error=dif.median(),
                      max_abs_error=dif.max(),matching=int((dif<=1e-8).sum()))
    diag['design']=dict(top=10,adjacent_to=20,top_pairs=45,adjacent_pairs=19,distinct_pairs_each=len(pairs)//6,
                        radius_budgets=[.05,.10],confidence=.95,replicates=REPS,seeds=[SEED,SEED+1],
                        near_tie_gap=.01,aggregate_tolerance=1e-8,zero_tolerance=TOL,fig_width_inches=3.5)
    (OUT/'diagnostics.json').write_text(json.dumps(diag,indent=2)+'\n')

if __name__=='__main__':
    main()
