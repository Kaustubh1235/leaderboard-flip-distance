"""Independently lift saved witnesses into subset space and check deliverables."""
from importlib.metadata import version
import hashlib
import json
import re
import sys
import numpy as np
import pandas as pd
import pyarrow
import scipy
from analyze import inputs, lp, greedy
from prepare import OUT, ROOT

def lift(witness, variant, plan):
    w = plan.weight.to_numpy()
    if variant != 'Sec':
        x = plan.subset.map(witness).to_numpy()
    else:
        section_mass = plan.groupby('section').weight.transform('sum')
        x = (plan.section.map(witness)*plan.weight/section_mass).to_numpy()
    assert abs(x.sum()-1)<1e-8 and x.min()>=-1e-9
    if variant=='S':
        assert np.max(abs(pd.Series(x-w).groupby(plan.section).sum()))<1e-9
    return x

def verify_saved(pairs, winners, all_complete=False):
    for b in sorted(pairs.benchmark.unique()):
        names, A, _, _, _, plan = inputs(b,all_complete)
        w=plan.weight.to_numpy()
        P=pairs[pairs.benchmark==b]
        W=winners[winners.benchmark==b]
        for v,d in P.groupby('variant'):
            assert len(d)==55 and d.top10.sum()==45 and d.adjacent20.sum()==19
            assert not d[['rank_a','rank_b']].duplicated().any()
            assert (d.ci_low<=d.ci_high).all()
        assert len(W)==3*len(A)
        for d in P.itertuples():
            i,j=d.rank_a-1,d.rank_b-1
            assert (names[i],names[j])==(d.model_a,d.model_b)
            gap=A[i]-A[j]
            assert abs(w@gap-d.gap)<1e-10
            if np.isfinite(d.radius):
                x=lift(json.loads(d.witness_weights),d.variant,plan)
                assert abs(x@gap)<1e-8 and abs(.5*abs(x-w).sum()-d.radius)<1e-8
            else:
                assert d.minimum_gap>0
        for d in W[W.radius<np.inf].itertuples():
            x=lift(json.loads(d.witness_weights),d.variant,plan)
            assert abs(.5*abs(x-w).sum()-d.radius)<1e-8
            scores=A@x
            assert scores.max()-scores[d.rank-1]<1e-8 and names[d.rank-1]==d.model
        if b=='rb2':
            def series(v):
                return P[P.variant==v].sort_values(['rank_a','rank_b'])
            for col in ['radius','ci_low','ci_high','p_reversed','p_infeasible']:
                assert np.allclose(series('U')[col],series('Sec')[col])

def main():
    read=lambda n:pd.read_csv(OUT/(n+'.csv'))
    verify_saved(read('pairs'),read('winning_radii'))
    verify_saved(read('rb2_all_complete_pairs'),read('rb2_all_complete_winners'),True)
    p=read('pairs')
    w=read('winning_radii')
    d=read('summary')
    curves=read('winner_curve')
    for row in d.itertuples():
        data=p[(p.benchmark==row.benchmark)&(p.variant==row.variant)&p[row.cohort]]
        if row.gap_group=='gap <= 1 pp': data=data[data.gap<=.01+1e-12]
        if row.gap_group=='gap > 1 pp': data=data[data.gap>.01+1e-12]
        assert len(data)==row.n and (data.radius<=.1+1e-12).sum()==row.at_010
        assert (data.radius<=.05+1e-12).sum()==row.at_005 and np.isclose(np.median(data.radius),row.median)
    for row in curves.itertuples():
        dd=w[(w.benchmark==row.benchmark)&(w.variant==row.variant)]
        assert (dd.radius<=row.radius+1e-12).sum()==row.count
    # Compare adversarial boundary cases (including exact ties) with an LP.
    cases=[[1,1,1],[0,0,0],[1,1,0],[1,-1,0],[-1,-1,-1],[1,.5,-.05]]
    for delta in cases:
        for group in ([0,0,0],[0,0,1],[0,1,2]):
            w0=np.array([.2,.3,.5])
            exact=lp(delta,w0,np.array(group))[0]
            assert np.isclose(exact,greedy(delta,w0,np.array(group))[0][0])
    src=(ROOT/'paper/paper.tex').read_text()
    stack=[]
    for op,env in re.findall(r'\\(begin|end)\{([^}]+)\}',src):
        if op=='begin': stack.append(env)
        else: assert stack.pop()==env
    assert not stack
    bibliography=set(re.findall(r'\\bibitem\{([^}]+)\}',src))
    citations={k for group in re.findall(r'\\cite\{([^}]+)\}',src) for k in group.split(',')}
    assert bibliography==citations
    literature=(ROOT/'lit.md').read_text()
    refs=re.findall(r'arXiv:(\d{4}\.\d{4,5})',src)
    source_lines=[line for line in literature.splitlines() if any(key in line for key in refs) or line.startswith('- Per-item results:')]
    assert all(any(key in line for line in source_lines) for key in refs)
    (OUT/'citation_sources.txt').write_text('\n'.join(source_lines)+'\n')
    assert set(re.findall(r'\\ref\{([^}]+)\}',src))<=set(re.findall(r'\\label\{([^}]+)\}',src))
    for name in re.findall(r'\{\\resultsdir/([\w.]+)\}',src):
        assert (OUT/name).is_file()
    for name in ('pair_distribution','possible_winners'):
        pdf=(OUT/(name+'.pdf')).read_bytes()
        width=re.search(rb'/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+',pdf)
        assert width and float(width[1])/72==3.5
    ties_ref=pd.read_parquet(next((ROOT/'data/rb2/data').glob('test-*'))).query("subset=='Ties'")
    prefixes=ties_ref.id.str.split(':',expand=True)
    assert (prefixes.groupby(1)[0].apply(set)=={'ref','tied'}).all()
    five=read('rb2_ranking')
    six=read('rb2_official_aggregates').query('eligible')
    report=dict(checks='passed',primary_finite_pair_witnesses=int(np.isfinite(p.radius).sum()),
                primary_finite_winner_witnesses=int(np.isfinite(w.radius).sum()),tie_task_pairs=prefixes[1].nunique(),
                retained_top_ten_on_restoring_Ties=len(set(five.head(10).model)&set(six.head(10).model)),
                python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                pyarrow=pyarrow.__version__,matplotlib=version('matplotlib'),
                numerical_output_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OUT.glob('*.csv'))},
                latex='Source references and environments checked; no compilation requested.')
    (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Saved witnesses, extended-real summaries, RB2 identities, edge cases, and source references verified.')

if __name__=='__main__':
    main()
