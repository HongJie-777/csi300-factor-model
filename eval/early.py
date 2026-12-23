"""2025-only trend check for the V1 reference model. No selection or 2026 replay."""
from argparse import ArgumentParser
import json
import numpy as np
import pandas as pd
from eval.account import Account
from eval.study import validate, save
from train.panel import OUT, Data

WATCH = ('net', 'icir', 'rank_ic')
WINDOW = 6
PATIENCE = 3
WARMUP = 10


def robust_slope(values):
    y=np.asarray(values, dtype=np.float64)
    if len(y)<2:
        return np.nan
    i,j=np.triu_indices(len(y),k=1)
    return float(np.median((y[j]-y[i])/(j-i)))


def rolling_check(frame):
    """Check consecutive epochs chronologically. A later checkpoint cannot change an earlier decision."""
    df=frame.sort_values('epoch').reset_index(drop=True)
    if (df.empty or not np.array_equal(df.epoch.to_numpy(), np.arange(1,len(df)+1))
            or not (df.year==2025).all() or not (df.name=='full').all()
            or not np.isfinite(df[list(WATCH)]).all().all()):
        raise ValueError('Need consecutive 2025 full-model epochs starting at 1')
    streak=0
    checks=[]
    for end in range(WINDOW,len(df)+1):
        item={'epoch':end}
        count=0
        for k in WATCH:
            all_values=df[k].to_numpy()[:end]
            recent=all_values[-WINDOW:]
            previous,latest=np.split(recent,2)
            delta=float(np.median(latest)-np.median(previous))
            slope=robust_slope(recent)
            gained=bool(delta>0 and slope>0)
            count+=int(gained)
            item.update({k+'_slope_all':robust_slope(all_values),k+'_slope6':slope,
                         k+'_median_change':delta,k+'_up':gained})
        streak=streak+1 if count<2 else 0
        item.update(improved=count,streak=streak,stop=end>=WARMUP and streak>=PATIENCE)
        checks.append(item)
    return checks


def diagram(metrics, baseline, filename):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, MaxNLocator
    plt.rcParams.update({'font.family':'Microsoft YaHei', 'font.size':10,
                         'axes.unicode_minus':False, 'text.color':'#19324B',
                         'xtick.color':'#47647C', 'ytick.color':'#47647C'})
    fig,axes=plt.subplots(2,3,figsize=(14,7.9),facecolor='#FFFFFF')
    fig.subplots_adjust(left=.068,right=.974,top=.799,bottom=.144,wspace=.29,hspace=.47)
    fig.text(.033,.932,'沪深 300   /   多尺度模型的逐轮验证',fontsize=20,weight='bold')
    fig.text(.034,.876,f'2025 年验证集    ·    {len(metrics)} 个检查点    ·    次日开盘等权持有前 10%    ·    每个点均重放全年交易',
             color='#48657D',fontsize=11)
    specs=[('net','扣费后累计收益','沪深 300',metrics.benchmark.iloc[0]),
           ('icir','ICIR','零线',0),('rank_ic','日均 RankIC','零线',0),
           ('turnover','日均单边换手','30% 参考线',.30),('sharpe','扣费后年化夏普','零线',0),
           ('val','验证 RankMSE','恒预测 0',baseline)]
    for ax,(key,label,ref_label,ref) in zip(axes.flat,specs):
        ax.set_title(label,loc='left',weight='bold',fontsize=12,pad=12)
        x=metrics.epoch.to_numpy()
        y=metrics[key].to_numpy()
        ax.grid(axis='y',color='#E4ECF2',lw=.85)
        ax.set_axisbelow(True)
        if len(metrics)>=6:
            ax.axvspan(x[-6]-.40,x[-4]+.5,color='#F2F5FA',zorder=-2)
            ax.axvspan(x[-3]-.5,x[-1]+.40,color='#E3F4F1',zorder=-2)
        ax.plot(x,y,'o-',lw=2,color='#006E74',ms=4)
        reference=ref!=0 or y.min()<=0<=y.max()
        if reference:
            ax.axhline(ref,color='#B37936',ls='--',lw=1.15,label=ref_label)
        ax.set_xlim(.5,len(x)+.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=10))
        if key in ('net','turnover'):
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        else:
            ax.ticklabel_format(axis='y',useOffset=False,style='plain')
        ax.spines[['right','left','top']].set_visible(False)
        ax.spines['bottom'].set_color('#BDC9D3')
        ax.tick_params(length=0,pad=5)
        if reference:
            ax.legend(frameon=True,facecolor='white',edgecolor='none',framealpha=.93,loc='best',fontsize=8)
        ax.margins(y=.13)
    hint='灰蓝、浅绿分别标出最近六轮的前半段和后半段。' if len(metrics)>=6 else '第 10 轮之前不触发早停。'
    fig.text(.034,.066,'横轴为训练轮次。上排三项用于早停判断。'+hint,fontsize=10,color='#48657D')
    fig.text(.034,.032,'选模采用 RankIC、ICIR、扣费后夏普和扣费后年化超额的等权百分位。此图未使用 2026 年样本外表现。',fontsize=10,color='#48657D')
    fig.savefig(filename,dpi=150)
    plt.close(fig)


def review(account, count, plot=True):
    path=OUT/'full'
    config=json.loads((path/'setup.json').read_text())
    if config['fold']!=2025 or config['arch']!='base' or config['name']!='full':
        raise ValueError('Only the full 2025 validation is allowed')
    events=[json.loads(line) for line in (path/'events.jsonl').read_text().splitlines() if '"complete"' in line]
    records=pd.DataFrame(events).rename(columns={'complete':'epoch'})
    records=records[records.epoch<=count]
    if not np.array_equal(records.epoch.to_numpy(),np.arange(1,count+1)):
        raise RuntimeError('Missing or duplicate completed epoch')
    rows=validate(account,'full',count).sort_values('epoch').merge(records,on='epoch',validate='1:1')
    d=account.data
    baseline=float(np.nanmean(d.target[d.period(2025)]**2))
    rows['zero_rankmse']=baseline
    checks=rolling_check(rows)
    first=next((x['epoch'] for x in checks if x['stop']),None)
    report=dict(checked=count,first_stop=first,window=WINDOW,patience=PATIENCE,min_epochs=WARMUP,
                zero_rankmse=baseline,latest=checks[-1] if checks else None)
    dest=path/'trends'
    dest.mkdir(exist_ok=True)
    rows.to_csv(dest/f'epochs_{count}.csv',index=False)
    if checks:
        pd.DataFrame(checks).to_csv(dest/f'checks_{count}.csv',index=False)
    save(dest/f'review_{count}.json',report)
    if plot:
        diagram(rows,baseline,dest/f'trend_{count}.png')
    print(rows[['epoch','train','val','net','excess','icir','rank_ic','turnover','sharpe','score']].to_string(index=False),flush=True)
    print(json.dumps(report,indent=2),flush=True)
    return first


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--count',type=int,required=True)
    args=parser.parse_args()
    review(Account(Data()),args.count)
