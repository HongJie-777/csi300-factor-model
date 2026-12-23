"""Resumable V1 experiment plan. No test metrics before selection has been written."""
import time, sys, subprocess, json
from pathlib import Path
from train.panel import OUT,ROOT,run_dir
from argparse import ArgumentParser

# Equal budget for comparative screening (including the full model reference).
# Only the predeclared reference can enter validation checkpoint selection.
GRID={'full':[], 'O02':['--arch','O02'], 'O03':['--arch','O03'],
      'without_retrieval':['--arch','gru'],
      'without_field_attention':['--arch','no_field'],
      'without_bidirectional':['--arch','no_cross'],
      'without_market':['--arch','no_market'],
      'without_stock':['--arch','no_stock'],
      'without_scale':['--arch','concat'],
      'without_dcn':['--arch','no_dcn'],
      'linear':['--arch','linear'],
      'without_macro':['--arch','no_macro'],
      'without_report_network':['--arch','no_finance'],
      **{'loss_'+v:['--loss',v] for v in ['mse','ic','softic','pair','mix','mixic','all']},
      **{'turn_'+str(v):['--turn',str(v)] for v in [.001,.003,.01,.03,.1,.3,1.]},
      'fold23':['--fold','2023'], 'fold24':['--fold','2024']}
def trained(name,count):
    file=run_dir(name)/'events.jsonl'
    return file.exists() and any(f'"complete": {count},' in r for r in file.read_text().splitlines())

def run(name,count,micro):
    args=[sys.executable,'-u','-B','-m','train.run',name,'--epochs',str(count),
          '--micro',str(micro),'--resume']+GRID[name]
    if not trained(name,count):
        print('start',name,flush=True)
        folder=run_dir(name)
        folder.mkdir(exist_ok=True,parents=True)
        log=folder/'train.log'
        with log.open('a',encoding='utf8') as fd:
            ret=subprocess.run(args,stdout=fd,stderr=subprocess.STDOUT,cwd=ROOT)
        if ret.returncode and 'out of memory' in log.read_text(encoding='utf8',errors='replace')[-5000:].lower() and micro>12:
            return run(name,count,micro//2)
        ret.check_returncode()
        if not trained(name,count): raise RuntimeError(name+' did not complete')

def train_with_reviews(m,budget):
    from eval.early import review,WARMUP
    from eval.study import save
    if budget<WARMUP:
        raise ValueError('At least ten epochs are required before the first stop check')
    for count in range(WARMUP,budget+1):
        run('full',count,75)
        stop=review(m,count)
        if stop is not None or count==budget:
            selected=stop if stop is not None else budget
            save(OUT/'full/budget.json',dict(max_epochs=budget,actual_epochs=selected,
                 reason='trend' if stop is not None else 'budget',
                 criteria=['net','icir','rank_ic'],source=f'trends/review_{count}.json'))
            return selected

def main():
    ap=ArgumentParser()
    ap.add_argument('--wait',action='store_true')
    ap.add_argument('--early-stop',action='store_true',
                    help='Run to 10 epochs, then review 2025 validation trends at each epoch')
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--screen',type=int,default=1)
    args=ap.parse_args()
    if (OUT/'decision.json').is_file():
        ap.error('The study is already frozen. Use eval.study for validation or replay.')
    if not 1<=args.screen<=args.epochs:raise ValueError()
    if args.wait and args.early_stop:
        ap.error('Run a single trainer. --early-stop manages its own training process.')
    if args.wait:
        log=OUT/'full/events.jsonl'
        while not trained('full',args.epochs):
            if time.time()-log.stat().st_mtime>3600: raise RuntimeError('Main log stalled')
            time.sleep(30)
    elif not args.early_stop:
        run('full',args.epochs,75)
    from eval.study import validate,choose,replay,Account,Data
    import pandas as pd
    m=Account(Data())
    count=train_with_reviews(m,args.epochs) if args.early_stop else args.epochs
    if args.screen>count: raise ValueError('Comparative budget exceeds reference run')
    validate(m,'full',count)
    print('validation ready',flush=True)
    rows=[]
    for name in GRID:
        if name!='full':run(name,args.screen,75)
        table=validate(m,name,args.screen)
        best=table.iloc[0]
        rows.append(best.to_dict())
        pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
        print(name,best[['rank_ic','icir','sharpe','annual_excess','turnover']].to_dict(),flush=True)
    print(choose(m,['full'],count),flush=True)
    replay(m)
    print('STUDY COMPLETE',flush=True)
if __name__=='__main__': main()
