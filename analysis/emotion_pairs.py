"""Derive all 36 emotion pairs and within-speaker acoustic differences from local refits."""
from pathlib import Path
from itertools import combinations
import argparse
import ast
import csv
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
import os
SOURCE = HERE.parent
ROOT = Path(os.environ.get('CSAG_WORK', SOURCE / 'work')).expanduser().resolve()
SEEDS = ('s13', 's37', 's73')
CORPORA = ('emodb', 'casia')
DISPLAY = (0, 4, 8, 12, 18)  # native units for S15, one column per reference family
UNITS = ['st']*4 + ['dB']*4 + ['Hz']*3 + ['dB', 'dB', 'dB', 'ratio', 'ratio',
                                        'ratio', 'ratio', 's', 'per_s']
FILES = {}


def checked(path):
    fn = (SOURCE if path.startswith(('src/', 'data_splits/')) else ROOT) / path
    FILES[path] = hashlib.sha256(fn.read_bytes()).hexdigest()
    return fn


def read_json(name):
    return json.loads(checked(name).read_text(encoding='utf-8'))


def read_csv(name):
    with checked(name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def dump(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def verify(ok, reason):
    if not ok:
        raise ValueError(reason)


def features():
    # Read the mapping used when the original raw columns were serialized. Do not run training code.
    code = ast.parse(checked('src/csag/data.py').read_text())
    groups = next(ast.literal_eval(n.value) for n in code.body if isinstance(n, ast.Assign)
                  and getattr(n.targets[0], 'id', '') == 'CONCEPT_GROUPS')
    keys = [f'G{i}' for i in range(1, 6)]
    verify(all(len(groups[g]) == 4 for g in keys), 'Changed feature grouping')
    cols = [c for g in keys for c in groups[g]]
    verify([cols[i] for i in DISPLAY] == ['f0_semitone_median', 'rms_dbfs_mean',
           'spec_centroid_mean', 'hnr_median', 'voiced_segment_dur_median'], 'Changed raw column order')
    return cols


def inputs(d):
    labels = read_json('data_splits/label_map.json')[d]['class_order']
    protocol = [r for r in read_csv('data_splits/protocol.csv') if r['dataset_id'] == d]
    test = sorted([r for r in protocol if r['split_random'] == 'test'], key=lambda r:r['utterance_id'])
    all_ids = {r['utterance_id'] for r in protocol}
    ids = [r['utterance_id'] for r in test]
    speakers = [r['speaker_id'] for r in test]
    truth = [r['canonical_label'] for r in test]
    n, k = len(ids), len(labels)
    verify(n == len(set(ids)) == {'emodb':127, 'casia':300}[d], 'Test ID mismatch')
    with np.load(checked(f'predictions/valselect_refit_{d}_parts.npz'), allow_pickle=False) as a:
        verify(a['ids'].tolist()==ids, 'Unexpected prediction order')
    with np.load(checked(f'predictions/valselect_refit_{d}.npz'), allow_pickle=False) as a:
        verify(set(a.files) == {'y', *SEEDS}, 'Unexpected probability fields')
        y = a['y']
        member = np.stack([a[name] for name in SEEDS])
    verify(np.array_equal(y, [labels.index(v) for v in truth]), 'Wrong prediction order')
    verify(member.shape == (3,n,k) and np.isfinite(member).all() and np.min(member) >= 0
           and np.allclose(member.sum(2),1,rtol=0,atol=2e-6), 'Invalid member probability')
    prob = member.mean(0)
    pred = prob.argmax(1)
    matrices = np.array([np.bincount(k*y+v,minlength=k*k).reshape(k,k)
                         for v in [pred,*member.argmax(2)]])
    with np.load(checked(f'artifacts/{d}/preprocess/concepts_measured.npz'),allow_pickle=False) as z:
        pos = {uid:j for j,uid in enumerate(z['ids'].tolist())}
        verify(len(pos)==len(z['ids']) and set(pos)==all_ids, 'Acoustic ID mismatch')
        ix = [pos[i] for i in ids]
        raw = z['raw'][ix]
        verify(raw.shape == (n,20) and np.isfinite(raw).all() and np.all(z['valid'][ix]==1),
               'Missing or invalid acoustic measurement. Do not impute or drop silently.')
    return labels, np.array(speakers), y, pred, matrices, raw


def per_corpus(d, cols):
    labels,sp,y,p,conf,x = inputs(d)
    speakers = sorted(set(sp))
    k = len(labels)
    sizes = np.array([[np.sum((sp==s)&(y==i)) for i in range(k)] for s in speakers])
    verify(sizes.min() >= 1 and len(speakers)==dict(emodb=2,casia=4)[d], 'Incomplete cells')
    centers = np.array([[np.median(x[(sp==s)&(y==i)],axis=0) for i in range(k)] for s in speakers])
    pairs, detail, medians = [], [], []
    for a,b in combinations(range(k),2):
        identity = dict(corpus=d, A=labels[a], B=labels[b])
        ab, ba = conf[:,a,b], conf[:,b,a]
        n_a, n_b = int(sizes[:,a].sum()), int(sizes[:,b].sum())
        rate = 50*(ab[0]/n_a+ba[0]/n_b)  # mean directional rate in percentage points of 0..100
        diffs = centers[:,a] - centers[:,b]
        gaps = np.median(np.abs(diffs),axis=0)
        for j,s in enumerate(speakers):
            fwd = int(np.sum((sp==s)&(y==a)&(p==b)))
            rev = int(np.sum((sp==s)&(y==b)&(p==a)))
            detail.append(dict(**identity,speaker=s,n_A=sizes[j,a],n_B=sizes[j,b],
                           A_to_B=fwd,B_to_A=rev,**dict(zip(cols,diffs[j]))))
        vals = dict(zip(cols,gaps))
        counts = {seed:int(t) for seed,t in zip(SEEDS,(ab+ba)[1:])}
        pairs.append(dict(**identity,n_A=n_a,n_B=n_b,A_to_B=ab[0],B_to_A=ba[0],
                          errors=ab[0]+ba[0],balanced_pct=rate,**counts,**vals))
    # No tests of significance. The unordered pairs share labels, speakers and utterances.
    flag = np.array([r['errors']>0 for r in pairs])
    for j,col in enumerate(cols):
        v = np.array([r[col] for r in pairs])
        checks = {}
        # Keep the ensemble-defined pair strata fixed when inspecting individual speakers.
        for s in speakers:
            dif = np.abs([row[col] for row in detail if row['speaker']==s])
            checks[s] = [float(np.median(dif[g])) for g in (flag,~flag)]
        per_sp = sum(u<w for u,w in checks.values())
        # Each fit gets its own strata. Repeated predictions are not new observations.
        by_fit = {}
        for seed in SEEDS:
            nz = np.array([r[seed]>0 for r in pairs])
            verify(0<nz.sum()<len(nz), 'Empty pair stratum')
            by_fit[seed] = [float(np.median(v[g])) for g in (nz,~nz)]
        per_fit = sum(u<w for u,w in by_fit.values())
        medians.append(dict(corpus=d,group='G'+str(1+j//4),feature=col,unit=UNITS[j],
                            pairs_with_error=flag.sum(),pairs_without_error=(~flag).sum(),
                            median_gap_with_error=np.median(v[flag]),
                            median_gap_without_error=np.median(v[~flag]),
                            speakers_with_smaller_gap=per_sp,of_speakers=len(speakers),
                            fits_with_smaller_gap=per_fit,of_fits=len(SEEDS),
                            speaker_medians_present_absent=json.dumps(checks),
                            fit_medians_present_absent=json.dumps(by_fit)))
    hist = (conf.sum((1,2))-np.trace(conf,axis1=1,axis2=2)).tolist()
    for key,h in zip(('errors',*SEEDS),hist):
        verify(sum(r[key] for r in pairs)==h, 'Off-diagonal errors failed to reconcile')
    verify(len(pairs)==k*(k-1)//2 and np.array_equal(conf[0].sum(1),sizes.sum(0)), 'Missing pair')
    cells = {}
    if d=='casia' and len(np.unique(sp[(y==labels.index('fear'))&(p==labels.index('sad'))]))==1:
        i, j = labels.index('fear'), labels.index('sad')
        who = np.unique(sp[(y==i)&(p==j)])
        verify(len(who)==1, 'Changed example')
        for u,v in ((i,i),(i,j),(j,j)):
            use = (sp==who[0]) & (y==u) & (p==v)
            cells[labels[u]+'_to_'+labels[v]] = dict(speaker=str(who[0]),n=int(use.sum()),
                                                        medians=dict(zip(cols,np.median(x[use],0).tolist())))

    return pairs, detail, medians, dict(order=labels,n=len(y),speakers=speakers,
          class_n_by_speaker=sizes.tolist(),ensemble_matrix=conf[0].tolist(),
          errors=dict(zip(('ensemble',*SEEDS),hist)),n_nonzero_pairs=int(flag.sum()),case=cells)

def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--out',type=Path,default=ROOT/"results/pairs")
    out = arg.parse_args().out
    out.mkdir(exist_ok=True,parents=True)
    cols = features()
    rows, speakers, markers, overview = [], [], [], {}
    for d in CORPORA:
        a,b,c,info = per_corpus(d,cols)
        rows.extend(a)
        speakers.extend(b)
        markers.extend(c)
        overview[d] = info
        print(d,len(a),'pairs,',info['n_nonzero_pairs'],'with errors.',info['errors'])
    verify((len(rows),len(speakers),len(markers))==(36,102,40),'Unexpected number of rows')
    dump(out/'pairs_36.csv',rows)
    dump(out/'by_speaker.csv',speakers)
    dump(out/'descriptor_summary.csv',markers)
    overview['input_sha256'] = FILES
    overview['native_units'] = dict(zip(cols,UNITS))
    overview['s15_features'] = [cols[i] for i in DISPLAY]
    (out/'checks.json').write_text(json.dumps(overview,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
