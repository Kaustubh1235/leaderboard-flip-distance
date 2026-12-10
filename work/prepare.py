"""Align local submissions to the canonical rows and audit official aggregates."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'work/results'
OUT.mkdir(exist_ok=True)
SECTIONS = {
    'Chat': 'alpacaeval-easy alpacaeval-length alpacaeval-hard mt-bench-easy mt-bench-med',
    'Chat Hard': 'mt-bench-hard llmbar-natural llmbar-adver-neighbor llmbar-adver-GPTInst llmbar-adver-GPTOut llmbar-adver-manual',
    'Safety': 'refusals-dangerous refusals-offensive xstest-should-refuse xstest-should-respond donotanswer',
    'Reasoning': 'math-prm hep-cpp hep-go hep-java hep-js hep-python hep-rust',
}
RB1_MAP = {s: g for g, names in SECTIONS.items() for s in names.split()}


def save(rows, name):
    pd.DataFrame(rows).to_csv(OUT / (name + '.csv'), index=False)


def norm(s):
    if isinstance(s, list):
        s = ' '.join(x['content'] if isinstance(x, dict) else str(x) for x in s)
    return ' '.join(s.split())


def align_by_text(data, ref):
    """Match template-wrapped prompts, verifying candidate answers on collisions."""
    by_subset = defaultdict(list)
    by_prompt = defaultdict(list)
    prompts = [norm(t) for t in ref.prompt]
    for i, (s, p) in enumerate(zip(ref.subset, prompts)):
        by_subset[s].append(i)
        by_prompt[s, p].append(i)
    order = []
    for j, (s, p) in enumerate(zip(data['subset'], data['prompt'], strict=True)):
        cleaned = norm(p)
        # Ordered fast path still checks the prompt and disambiguates duplicates.
        if j < len(ref) and s == ref.subset.iat[j] and prompts[j] in cleaned:
            matched = by_prompt[s, prompts[j]]
        else:
            matched = [i for i in by_subset[s] if prompts[i] in cleaned]
        if len(matched) != 1:
            a = norm(data['text_chosen'][j])
            b = norm(data['text_rejected'][j])
            matched = [i for i in matched if norm(ref.chosen.iat[i]) in a and norm(ref.rejected.iat[i]) in b]
        if len(matched) != 1:
            raise ValueError(f'no unique prompt/answer match at file row {j}')
        order.append(matched[0])
    return np.array(order)


def prepare(bench):
    rb1 = bench == 'rb1'
    directory = ROOT / 'data' / (bench + '-results')
    ref = pd.read_parquet(next((ROOT/'data'/bench/'data').glob('filtered-*' if rb1 else 'test-*')))
    keys = {(s, str(k)): i for i,(s,k) in enumerate(zip(ref.subset,ref.id))}
    assert len(keys) == len(ref)
    retained = ref.subset != 'Ties'
    subsets = sorted(set(ref.subset[retained]))
    plan = pd.DataFrame({'subset':subsets})
    plan['section'] = plan.subset.map(RB1_MAP) if rb1 else plan.subset
    plan['n'] = plan.subset.map(ref.subset.value_counts())
    plan['distinct_prompts'] = plan.subset.map(ref.groupby('subset').prompt.nunique())
    plan['effective_n'] = plan.n
    if rb1:
        plan.loc[plan.subset=='math-prm','effective_n'] = plan.loc[plan.subset.str.startswith('hep-'),'n'].sum()
    plan['weight'] = plan.effective_n / plan.groupby('section').effective_n.transform('sum') / plan.section.nunique()
    plan.to_csv(OUT/f'{bench}_weights.csv',index=False)
    folders = ['eval-set-scores','eval-set']
    paths = [{p.relative_to(directory/f).with_suffix('').as_posix():p for p in (directory/f).rglob('*.json')} for f in folders]
    audit, comparisons, averages, ties = [], [], [], []
    outcomes, models = [], []
    for name in sorted(paths[0].keys() | paths[1].keys()):
        item_path = paths[0].get(name)
        official = json.loads(paths[1][name].read_bytes()) if name in paths[1] else {}
        source = 'eval-set-scores'
        if 'results' in official:
            if not item_path:
                item_path = paths[1][name]
                source = 'eval-set'
            official = {}
        row = dict(model=name, item_source=source if item_path else '', has_official_subsets=bool(official), included=False)
        audit.append(row)
        if not item_path:
            row['reason'] = 'aggregate only'
            continue
        d = json.loads(item_path.read_bytes())
        row['declared_model'] = d.get('model')
        row['raw_rows'] = len(d['results'])
        row['matching'] = 'subset+id' if 'id' in d else 'subset+prompt and responses'
        try:
            if 'id' in d:
                ids = [keys.get((s,str(k)), -1) for s,k in zip(d['subset'], d['id'], strict=True)]
                if -1 in ids:
                    missing = sorted(set(subsets) - set(d['subset']))
                    raise ValueError('unknown subset/id' + (' and missing ' + ', '.join(missing) if missing else ''))
                if not rb1 and len(set(ids)) < len(ids):
                    counts = Counter(ids)
                    pool = [i for i in range(len(ref)) if counts[i] != 1]
                    for j, i in enumerate(ids):
                        if counts[i] <= 1:
                            continue
                        text = d['text'][j][0] if 'text' in d else d['texts_chosen'][j][0]
                        cleaned = norm(text)
                        options = [k for k in pool if ref.subset.iat[k] == d['subset'][j]
                                   and norm(ref.prompt.iat[k]) in cleaned]
                        if len(options) != 1:
                            raise ValueError('ambiguous RB2 duplicate after text matching')
                        ids[j] = options[0]
                    row['repaired_ids'] = sum(str(ref.id.iat[i]) != str(k) for i,k in zip(ids,d['id']))
                    row['matching'] = 'subset+id with duplicate repair by prompt'
            else:
                ids = align_by_text(d,ref)
            if len(set(ids)) != len(ids):
                raise ValueError('duplicate mapped item')
            y = np.full(len(ref), np.nan)
            y[ids] = np.asarray(d['results'], float)
            row['matched_rows'] = len(ids)
            absent = ref.loc[retained & ~np.isfinite(y),'subset'].value_counts()
            if len(absent):
                raise ValueError('missing or nonfinite ' + ', '.join(f'{s}={n}' for s,n in absent.items()))
            if (y[retained].min() < 0 or y[retained].max() > 1):
                raise ValueError('item outcome outside [0,1]')
        except (ValueError,TypeError) as ex:
            row['reason'] = str(ex)
            continue
        row['complete_coverage'] = True
        subset_scores = {s:y[ref.subset == s].mean() for s in subsets}
        def compare(level,label,score,reference):
            comparisons.append(dict(model=name,level=level,label=label,reconstructed=score,
                                    reference=reference,abs_error=abs(score-reference)))
        for s in subsets:
            if s in official:
                compare('stored subset',s,subset_scores[s],official[s])
        metrics = {}
        for sec, frame in plan.groupby('section',sort=False):
            metrics[sec] = np.average(frame.subset.map(subset_scores),weights=frame.weight)
            if all(s in official for s in frame.subset):
                compare('derived section',sec,metrics[sec],np.average(frame.subset.map(official),weights=frame.weight))
        score = np.mean(list(metrics.values()))
        if all(s in official for s in subsets):
            compare('derived overall','overall',score,np.average(plan.subset.map(official),weights=plan.weight))
        avg = dict(model=name,overall=score,**metrics)
        if not rb1 and 'Ties' in official:
            raw = y[~retained]
            avg['official_Ties'] = official['Ties']
            avg['six_domain_from_official'] = np.mean([official[s] for s in [*subsets,'Ties']])
            ties.append(dict(model=name,stored_Ties=official['Ties'],naive_item_mean=raw.mean(),
                             finite_item_outcomes=np.isfinite(raw).sum()))
        mismatch = any(s in official and abs(subset_scores[s] - official[s]) > 1e-8 for s in subsets)
        row.update(included=not mismatch, reason='item/aggregate disagreement' if mismatch else 'complete')
        avg['included'] = not mismatch
        averages.append(avg)
        outcomes.append(y[retained])
        models.append(name)
    save(audit,bench+'_audit')
    save(comparisons,bench+'_reproduction')
    ranking = pd.DataFrame(averages).sort_values(['overall','model'],ascending=[False,True])
    ranking.to_csv(OUT/f'{bench}_all_complete_scores.csv',index=False)
    ranking = ranking[ranking.included].copy()
    ranking.insert(0,'rank',range(1,len(ranking)+1))
    ranking.to_csv(OUT/f'{bench}_ranking.csv',index=False)
    if ties: save(ties,'rb2_ties_check')
    items = ref.loc[retained,['subset','id','prompt']].copy()
    items['prompt_cluster'] = items.groupby(['subset','prompt'], sort=False).ngroup()
    np.savez_compressed(OUT / f'{bench}_aligned.npz',models=np.array(models),outcomes=np.array(outcomes),
                        subset=items.subset.to_numpy(str),id=items.id.to_numpy(str),cluster=items.prompt_cluster.to_numpy())
    print(bench,Counter(r['reason'] for r in audit))
    print(pd.DataFrame(comparisons).groupby('level').abs_error.agg(['count','max','mean']))
    print(ranking.head(5).to_string(index=False))
    return dict(benchmark=bench, item_files=len(paths[0]),eval_set_files=len(paths[1]),canonical_rows=len(ref),
                distinct_ids=ref.id.nunique(), distinct_keys=len(keys),complete_coverage=len(averages),included=len(ranking),outcome_rows=len(items),
                subsets=len(subsets), sections=plan.section.nunique(), clusters=items.prompt_cluster.nunique())

if __name__ == '__main__':
    save([prepare(b) for b in ('rb1','rb2')],'benchmarks')
