#!/usr/bin/env python3
"""Evaluate real prediction files (no synthetic probabilities); calculate paired effect sizes."""
import argparse,csv,json,math
import numpy as np
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,precision_recall_fscore_support,
    roc_auc_score,average_precision_score,cohen_kappa_score,matthews_corrcoef,confusion_matrix)
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

CLASSES=['biotite','bornite','chrysocolla','malachite','muscovite','pyrite','quartz']

def load_predictions(path):
    with open(path,newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError(f'No predictions in {path}')
    needed={'relative_path','true_class','predicted_class'}
    if not needed.issubset(rows[0]):raise ValueError(f'Missing columns {needed-set(rows[0])}')
    ids=[r['relative_path'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate file IDs in prediction CSV')
    for r in rows:
        if r['true_class'] not in CLASSES or r['predicted_class'] not in CLASSES:
            raise ValueError(f'Unexpected class in {r}')
    return rows

def metrics(rows):
    truth=np.array([CLASSES.index(r['true_class']) for r in rows])
    preds=np.array([CLASSES.index(r['predicted_class']) for r in rows])
    pp,rr,ff,supp=precision_recall_fscore_support(truth,preds,labels=range(7),zero_division=0)
    out={
        'n':len(rows),'accuracy':float(accuracy_score(truth,preds)),
        'balanced_accuracy':float(balanced_accuracy_score(truth,preds)),
        'macro_precision':float(np.mean(pp)),'macro_recall':float(np.mean(rr)),
        'macro_f1':float(np.mean(ff)),'weighted_f1':float(np.average(ff,weights=supp)),
        'cohen_kappa':float(cohen_kappa_score(truth,preds)),
        'mcc':float(matthews_corrcoef(truth,preds)),
        'confusion_matrix':confusion_matrix(truth,preds,labels=range(7)).tolist(),
    }
    try:
        prob=np.array([[float(r['p_'+c]) for c in CLASSES] for r in rows])
        if not np.allclose(prob.sum(axis=1),1,atol=1e-2):raise ValueError('Probabilities must sum to 1')
        binary=np.eye(7)[truth]
        out['macro_average_precision']=float(np.mean([average_precision_score(binary[:,k],prob[:,k]) for k in range(7)]))
        out['macro_roc_auc']=float(roc_auc_score(binary,prob,average='macro'))
    except KeyError:
        out['note']='ROC-AUC and Macro AP require all seven probability columns; not derivable from hard labels.'
    return out

def paired(rows_a,rows_b):
    amap={r['relative_path']:r for r in rows_a};bmap={r['relative_path']:r for r in rows_b}
    if amap.keys()!=bmap.keys():raise ValueError('File IDs must match across paired predictions')
    if any(amap[k]['true_class']!=bmap[k]['true_class'] for k in amap):raise ValueError('Ground truth mismatch')
    a_good={k:amap[k]['predicted_class']==amap[k]['true_class'] for k in amap}
    b_good={k:bmap[k]['predicted_class']==bmap[k]['true_class'] for k in amap}
    b=sum(a_good[k] and not b_good[k] for k in amap)
    c=sum(not a_good[k] and b_good[k] for k in amap)
    n=len(amap)
    stat=(abs(b-c)-1)**2/(b+c) if (b+c)>0 else 0.0
    return {'n':n,'b':b,'c':c,'net_gain':b-c,'paired_error_risk_difference_pp':(b-c)*100/n,
        'mcnemar_chi2_continuity_corrected':stat,'raw_p':float(chi2.sf(stat,1)) if (b+c)>0 else 1.0}

def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--compare',nargs='*',default=[])
    p.add_argument('--out',default='evaluation.json');args=p.parse_args()
    a=load_predictions(args.predictions);result={'metrics':metrics(a)}
    if args.compare:
        pairs=[{'comparison':q,**paired(a,load_predictions(q))} for q in args.compare]
        adj=multipletests([x['raw_p'] for x in pairs],method='holm')[1]
        for x,padj in zip(pairs,adj):x['holm_adjusted_p']=float(padj)
        result['paired_comparisons']=pairs
    with open(args.out,'w',encoding='utf-8') as f:json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
