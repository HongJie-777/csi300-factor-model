from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as V
from docx.enum.style import WD_STYLE_TYPE

out=Path(__file__).resolve().parents[1]/'output'/'research'
dest=out/'沪深300多因子选股研究.docx'
tmp=out/'report_assets'
hold=out/'holdout'
interpret=out/'interpret'
sys.path.insert(0,str(Path(sys.argv[1])/'scripts'))
from insert_note import insert_note
def read(folder,filename):
    return pd.read_csv(folder/(filename+'.csv'),float_precision='round_trip')
def js(folder,filename):
    return json.loads((folder/(filename+'.json')).read_text())
def pct(x):return f'{x:.2%}'.replace('-','−')
def pp(x):return f'{100*x:+.2f}'.replace('-','−')
def num(x,k=4):return f'{x:.{k}f}'.replace('-','−')
def f2(x):return num(x,2)
def el(tag,**attrs):
    e=OxmlElement('w:'+tag)
    for k,v in attrs.items():e.set(qn('w:'+k),str(v))
    return e
d=Document()
s=d.sections[0]
s.page_width=Inches(8.5)
s.page_height=Inches(11)
s.top_margin=s.bottom_margin=s.left_margin=s.right_margin=Inches(1)
s.footer_distance=Inches(.48)
d.core_properties.title='沪深300多因子选股研究'
d.core_properties.author='量化研究'
d.core_properties.subject='多尺度神经网络、截面排序与交易成本'
def sty(name,sz,bold=False,east='宋体',col='000000'):
    st=d.styles[name] if name in d.styles else d.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
    st.font.name='Times New Roman'
    st.font.size=Pt(sz)
    st.font.bold=bold
    st.font.color.rgb=RGBColor.from_string(col)
    f=st.element.get_or_add_rPr().rFonts
    for a in list(f.attrib):
        if 'theme' in a.lower():del f.attrib[a]
    f.set(qn('w:eastAsia'),east)
    fmt=st.paragraph_format
    fmt.line_spacing=1.1
    fmt.space_before=Pt(0)
    fmt.space_after=Pt(6)
    fmt.widow_control=True
    return st
sty('Normal',12)
for name,size in [('Title',19),('Heading 1',15),('Heading 2',12)]:
    st=sty(name,size,True,'微软雅黑')
    st.paragraph_format.keep_with_next=True
    st.paragraph_format.space_before=Pt(8 if name=='Heading 2' else 0)
    for b in st.element.xpath('./w:pPr/w:pBdr'): b.getparent().remove(b)
sty('Caption',10,False,'宋体','3D5363').font.italic=False
sty('Footnote Text',9.5)
sty('Footer',10)
sty('TableText',10.5)
sty('LineNote',10,False,'宋体','3D5363')
sty('Subtitle',11,False,'宋体','324E60').font.italic=False
p=s.footer.paragraphs[0]
p.alignment=A.CENTER
p.add_run('沪深300多因子选股研究    ')
p._p.append(el('fldSimple',instr=' PAGE '))
notes=[]
def note(text,link=None,url=None):
    notes.append((text,link,url))
    return '[[R'+str(len(notes))+']]'
def p(text,kind='Normal'):
    q=d.add_paragraph(style=kind)
    for i,part in enumerate(text.split('**')):
        if part:
            z=q.add_run(part)
            if i%2:z.bold=True
    return q
def page(t):
    h=d.add_heading(t,1)
    h.paragraph_format.page_break_before=True
def sub(t):d.add_heading(t,2)
def small(t):
    q=p(t,'LineNote')
    q.paragraph_format.space_before=Pt(4)
def image(k,caption,width=6.45):
    q=d.add_paragraph()
    q.paragraph_format.space_after=Pt(2)
    q.paragraph_format.keep_with_next=True
    q.alignment=A.CENTER
    q.add_run().add_picture(str(tmp/(k+'.png')),width=Inches(width))
    p(caption,'Caption')
def table(headers,rows,widths,left=(0,),emph=(),sz=10.5,pad=49):
    t=d.add_table(rows=0,cols=len(headers))
    t.autofit=False
    for c,w in zip(t.columns,widths):c.width=Inches(w*6.48/sum(widths))
    pr=t._tbl.tblPr
    borders=el('tblBorders')
    for edge in ('top','bottom','insideH','insideV','left','right'):borders.append(el(edge,val='single',sz=4,color='D9D9D9'))
    pr.append(borders)
    mar=el('tblCellMar')
    for edge in ('top','bottom','left','right'):mar.append(el(edge,w=pad if edge in ('top','bottom') else 65,type='dxa'))
    pr.append(mar)
    for i,values in enumerate([headers]+list(rows)):
        assert len(values)==len(headers)
        row=t.add_row()
        rp=row._tr.get_or_add_trPr()
        rp.append(el('cantSplit'))
        if i==0:rp.append(el('tblHeader',val='true'))
        for j,(c,txt) in enumerate(zip(row.cells,values)):
            c.width=Inches(widths[j]*6.48/sum(widths))
            c.vertical_alignment=V.CENTER
            c._tc.get_or_add_tcPr().append(el('shd',fill='2B4B60' if not i else 'E3F2EE' if i in emph else 'F2F6F8' if i%2==0 else 'FFFFFF'))
            q=c.paragraphs[0]
            q.style='TableText'
            q.paragraph_format.space_after=Pt(0)
            q.paragraph_format.line_spacing=1.06
            q.paragraph_format.keep_with_next=i==0
            q.alignment=A.LEFT if j in left else A.RIGHT
            z=q.add_run(str(txt))
            z.font.size=Pt(sz)
            z.bold=i==0 or i in emph
            if i==0:z.font.color.rgb=RGBColor.from_string('FFFFFF')
    return t
dec=read(hold/'deciles','summary')
exp=read(out,'comparison').set_index('name')
epochs=read(out/'full/trends','epochs_20').set_index('epoch')
assert len(exp)==29 and len(dec)==10 and js(out,'decision')['epoch']==14

# The narrative refers to one specific experiment, so stop if the run is replaced.
import hashlib
locked=js(out,'decision')
assert locked['weights']=='d86f20c6fca3ca31fe51343a7e3cef6e992230a27963f9d73f53e9f5e6ceb390'
for name,k in [('full/e14.pt','weights'),('selection.csv','validation')]:
    assert hashlib.sha256((out/name).read_bytes()).hexdigest()==locked[k]
metrics=js(hold,'metrics')
target_spec={'net':.06612578,'benchmark':-.15061147,'excess':.21673725,'max_dd':-.12345023,
            'turnover':.19202718,'rank_ic':.02822043,'icir':.05875436,'sharpe':.48714620}
for key,value in target_spec.items():
    np.testing.assert_allclose(metrics[key],value,atol=1.e-7)
diag=js(hold/'deciles','diagnostics')
assert diag['assigned']==69009 and diag['first_group_matches_main_daily']
assert len(epochs)==20 and (exp['epoch']==1).all()
assert (dec.net>0).sum()==1 and dec.iloc[dec.net.argmin()].group=='G06'
np.testing.assert_allclose(dec.iloc[0].net,metrics['net'])
np.testing.assert_allclose(epochs.loc[14,'net'],.50376417,atol=1.e-7)
assert js(hold,'audit')['executions']==6425

def ablate(items,first='模型配置',sz=10.2):
    rows=[]
    for k,name in items:
        r=exp.loc[k]
        rows.append([name,num(r.rank_ic),num(r.icir),f2(r.sharpe),pct(r.net),pp(r.excess),pct(r.turnover)])
    table([first,'RankIC','ICIR','夏普','净收益','超额','换手'],rows,[1.85,.75,.76,.57,.78,.79,.75],emph=((3,) if items[0][0]=='fold23' else (1,)),sz=sz)

p('沪深300多因子选股研究','Title')
p('多尺度神经网络的截面排序、十组回测与信号归因','Subtitle')
p('**2026 年 1 月 6 日至 12 月 18 日，模型前 10% 等权组合扣费后上涨 6.61%，同期沪深 300 价格指数下跌 15.06%。** 两者相差 21.67 个百分点。若改用相同候选池的全体等权账户作对照，优势收窄至 10.05 个百分点。'+note('项目冻结档案，output/research/decision.json，第 14 轮。收益见 holdout/metrics.json 及 holdout/attribution/universe.csv，区间含 231 个开盘至开盘持有期。'))
image('curve','图 1　冻结模型在样本外的净值与回撤。两条回撤线对应扣费后组合与沪深 300。')
sub('三条主要发现')
p('**高分组领先，十组收益并不严格单调。** 第一组是唯一扣费后盈利的组，领先最低分组 29.19 个百分点。9 对相邻组中有 6 对按预期排序，最弱的是第 6 组。')
p('**组合对市场下跌的抵御能力更突出。** 指数下跌或持平时，组合平均每天少跌 44.36 个基点。指数上涨时，组合平均每天少涨 26.25 个基点。样本外夏普仅 0.49。')
p('**收益对股票池定义敏感。** 按成分表记录的加入日限制选股后，组合收益降至 −1.68%，仍领先相同限制下的全池等权 6.72 个百分点。这项对照缺少历史调出股。')
p('**研究判断。** 保留第 14 轮作为基线。优先还原历史成分与财报版本，再检验反转、低成交额与低波动偏好之外还有多少选股能力。相对指数超额的分块重采样区间包含零，目前无法确认优势可以持续。')

page('1　策略如何从定价假设落到交易')
p('财报按季度更新，价格每天调整。若相近的跌幅出现在盈利改善和盈利恶化两类公司上，下一日的反弹概率可能不同。我们用不同时长的交易记录查询同一家公司当时能看到的财报，检验模型能否区分这些情形，并在同日股票中排出相对顺序。')
sub('从收盘信号到次日成交')
p('交易日 t 收盘后，用当天有效的全体股票评分，按分数由高到低选前 10%，数量向上取整。次日开盘等权调仓，持有到再下一交易日开盘。只做多，不加杠杆。评分目标是这段复权收益在同日的截面位置。')
table(['阶段','信号日范围','持有期截止','天数','每日股数','有效标签'],[
['训练','2021.01.04—2024.12.27','2024.12.31',967,'261–294','272,627'],
['验证','2025.01.02—2025.12.29','2025.12.31',241,'292–298','70,980'],
['样本外','2026.01.05—2026.12.16','2026.12.18',231,'297–300','68,995']],[.77,2.03,1.03,.60,.92,.91],sz=10.3)
small('表 1　按标签两端严格切分。样本外第一个成交日为 1 月 6 日。数据截至 12 月 18 日。')
p('未上市或信号日停牌的股票不进入当日候选池。未来开盘是否可成交只影响执行和可评估标签。2026 年共 69,009 个可评分股日，其中 14 个缺少完整收益标签，仍保留在相应信号日的分组里。')
sub('信息何时进入网络')
p('日频 42 项含 11 个行情字段、4 个市值股本字段、22 个手工衍生字段和 5 个宏观变量。CPI、PPI、人均可支配收入与两档 LPR 按发布日期对齐，再广播给当日所有股票。宏观数值在同一天相同，只有与个股特征交互才可能改变排序。')
p('财报含三表 566 项和 12 个衍生指标。取供应商公告日与定期报告实际披露日中的较晚者，下一交易日起可见。每个历史日保留当期及前 8 个季度的位置，缺项保留标记。公司在不同日期披露，因此同一日各股票的最新报告期可以不同。')
p('**数据限制。** 股票池取 2026 年 12 月 18 日名单回溯，历史财报快照可能含事后重述。以五粮液为例，2025 年一季度归母净利润的历史值已被后续更正覆盖。早期研究也接触过部分 2026 年数据。本文的样本外只表示本版选模后按时间冻结评估。'+note('项目《数据说明.md》及 output/filing_audit_v5/财报版本核查.md，五粮液更正案例。股票池来源为 data/meta/csi300_cons.csv。'))

page('2　四个时间尺度怎样形成一个分数')
p('模型借鉴 MASTER 先处理时间、再比较股票的顺序。'+note('Liu、Rao 和 Dong，CoSTER，Computation 14（2026），图 1a 和第 4.2 节的 MASTER 分支。','CoSTER','https://doi.org/10.3390/computation14120309')+' 加入季度财报检索和逐日更新，以 DCN 的显式交叉配合非线性读出。'+note('Wang 等， “DCN V2: Improved Deep & Cross Network,” WWW（2021），第 3 节。本文只借用矩阵交叉项。','DCN V2: Improved Deep & Cross Network','https://arxiv.org/abs/2008.13535')+' 四个窗口各自学习，个股进入同日比较后才融合尺度。')
image('architecture','图 2　实际计算顺序。上半部从左至右，下半部从右至左。各注意力模块采用 4 头、64 维。')
p('**字段交叉。** 日频输入包括幅值、变化、有效标记与事件标记，共 174 维。财报各科目保留金额、结构占比、同比差分和有效标记。用固定物理单位的反双曲正弦压缩幅值。有效字段做自注意力后，用可学习查询汇总，幅值另经线性旁路加入，减少归一化造成的规模损失。')
p('**逐日更新。** 量价序列只关注当日及以前，财报用最新一期查询当时可见的各季。每天分别建立量价自身、财报自身、量价查询财报、财报查询量价四种表示。交叉发生在 4 个日频向量与 8 个财报向量之间。用当日信息和前一状态检索既往记忆，再由门控循环单元（GRU）更新。停牌日不更新状态。')
p('**同日比较。** 每路加入 620 项截面分位，查询其他股票，拼入本股与其他股票汇总向量的差及逐元素乘积。市场向量调整各通道。跨尺度注意力配合门控残差后拼成 256 维，两层 DCN 与多层感知机（MLP）并行，由门控线性单元（GLU）输出标量。')

page('3　训练、早停与检查点选择')
p('每轮按时间顺序训练 967 天，每 5 个连续交易日更新一次，尾批 2 天。在 RTX 4060 笔记本显卡（8 GB）上，单股编码按 75 只分块，使用 BF16，反向传播时重算。拼回完整股票池后，以 FP32 做同日跨股交叉和损失。日期之间不做批归一化或相互注意力。')
p('以并列中秩将当日收益映射到 [−1, 1]，每日等权计算均方误差（RankMSE）。主模型换手系数为 0。AdamW 前 100 步预热至 0.0001，之后恒定，矩阵权重衰减 0.01，随机失活率 0.1，梯度范数上限 1，随机种子 317。')
image('training','图 3　2025 年逐轮验证。红点为第 14 轮，浅色区为连续停滞的三轮。两条虚线分别表示基准收益和 30% 换手参考线。')
sub('第 20 轮停止，第 14 轮获选')
p('第 10 轮开始，每轮看净收益、ICIR 和 RankIC。最近 6 轮的中位斜率为正，且后 3 轮中位数高于前 3 轮，才记为改善。连续 3 次不足两项改善就停。第 18 至 20 轮均无指标满足条件，共更新 3,880 次。此规则在见到早期验证表现后确定。')
p('对每轮的日均 RankIC、ICIR、扣费年化夏普和扣费年化超额分别按 20 轮中的百分位打分，各占 25%。第 14 轮综合分 0.908，略高于收益最高的第 16 轮（0.895）。第 16 轮净收益虽达 70.58%，RankIC 只有 0.0300，低于第 14 轮的 0.0335。')
p('验证 RankMSE 在第 7 轮最低，为 0.33555，至第 20 轮升至 0.35042，训练误差同期仍在下降。第 14 轮为 0.33900，高于恒预测中位数的 0.33559，提示排序与分值校准需要分别评价。未用 2025 年重训，2026 年冻结参数。')

page('4　交易成本与样本外表现')
p('每个账户初始资金 1,000 万元，开盘先卖后买，现金不足按比例缩减。开盘涨停不买、跌停不卖，停牌持仓按上次收盘估值，不用次日行情事后补股。主板和创业板按 100 股，科创板最低 200 股、其后逐股增加，清仓可卖零股。'+note('上海证券交易所，《上海证券交易所交易规则（2026 年修订）》，交易申报和科创板交易条款，2026 年 7 月 6 日起实施。','上海证券交易所交易规则（2026 年修订）','https://www.sse.com.cn/lawandrules/sselawsrules2025/trade/universal/c/c_20260424_10816492.shtml'))
p('双边全包佣金假设万 2.5、每笔最低 5 元，含经手和监管收费。'+note('上交所，《交易费用》，A 股经手费。深交所，《收费标准》，A 股证券交易经手费和监管费。全包佣金与滑点为本研究假设。','交易费用','https://www.sse.com.cn/services/tradingservice/charge/ssecharge/')+' 印花税仅卖方万 5。'+note('财政部、税务总局，《关于减半征收证券交易印花税的公告》，2023 年第 39 号，8 月 28 日起实施。','关于减半征收证券交易印花税的公告','https://szs.mof.gov.cn/zhengcefabu/202308/t20230827_3904226.htm')+' 过户费双边万 0.1。'+note('香港交易所，Stock Connect Information Book for Investors，第 44 页。仅取境内中国结算过户费和卖方印花税。','Stock Connect Information Book for Investors','https://www.hkex.com.hk/-/media/HKEX-Market/Mutual-Market/Stock-Connect/Getting-Started/Information-Booklet-and-FAQ/Information-Book-for-Investors/Investor_Book_En.pdf')+' 另假设每侧滑点万 5。大额订单买入约 7.6、卖出约 12.6 个基点。')
table(['区间','RankIC','ICIR','夏普','组合净收益','指数','超额','最大回撤'],[
['2025 验证','0.0335','0.1034','2.32','50.38%','21.73%','+28.65','−13.06%'],
['2026 样本外','0.0282','0.0588','0.49','6.61%','−15.06%','+21.67','−12.35%']],[1.03,.75,.66,.52,.93,.85,.67,.88],emph=(2,),sz=10)
small('表 2　超额均为区间累计收益之差，单位为百分点。基准为沪深 300 价格指数同期开盘收益。股票采用复权收益，分红口径存在差异。')
sub('约一半的成本来自滑点假设')
cost=read(hold,'costs')
table(['全部费用倍数','组合收益','超额百分点','年化夏普','最大回撤'],[
[f'{x.multiplier:g} 倍',pct(x.net),pp(x.excess),f2(x.sharpe),pct(x.max_dd)] for x in cost.itertuples()],[1.45,1.22,1.35,1.16,1.24],emph=(3,))
small('表 3　逐次按收费倍数重放相同排序，含建仓费用，期末不强制卖出。')
p('区间累计 6,425 笔成交，成交金额 9.47 亿元，估算成本 96.79 万元。佣金 25.07 万、印花税 23.44 万、过户费 0.95 万、滑点 47.33 万元。零成本账户比基准费用账户多赚 10.34 个百分点，差值还包括持仓和复利路径差异。')
p('验证期日均单边换手 22.68%，样本外为 19.20%，中位数 20.12%，约 10.87% 的调仓日超过 30%。10 次卖出调整受阻。日线无法验证竞价排队和容量，按开盘价定目标金额、处理除权及复权后的股数均为近似。')

page('5　同池比较与收益来源')
p('固定现有成分股回看历史，容易提前持有后来进入指数的公司。另设两个对照。第一是同池全部股票等权持有，第二是每天只允许选择已到记录加入日的股票。两类账户都执行相同的费用和交易限制。')
rows=[]
for yr,path in [('2025',out/'full/attrib_14'),('2026',hold/'attribution')]:
    u=read(path,'universe')
    for j,mask in enumerate(['固定名单','加入日过滤']):
        r,v=u.iloc[2*j],u.iloc[2*j+1]
        rows.append([yr,mask,f'{r.mean_eligible:.1f}',pct(r.net),pct(v.net),pp(r.excess_vs_equal_all),pp(r.gross_vs_equal_all)])
table(['区间','候选范围','日均只数','前 10%','全池等权','净差','毛差'],rows,[.67,1.22,.94,.91,1.04,.8,.8],left=(0,1),emph=(3,))
small('表 4　净差、毛差分别为扣费后和零费用时模型相对同池等权的收益差，单位为百分点。过滤只作用于选股资格，训练、同日股票交互和分数均保持原样。')
sub('指数超额中有多少来自选股')
p('2026 年固定池等权账户跌 3.44%，仍比沪深 300 高 11.63 个百分点。模型选前 10% 在此基础上再增加 10.05 个百分点。两项以未舍入数相加为 21.67 个百分点。前一项混有成分选择、等权、现金与分红差异，后一项仍受集中持仓和风格影响。')
p('2026 年前 10% 持仓中，发生在记录加入日前的股票平均占资产 8.44%，贡献 9.56 个百分点。其他部分贡献 −2.94 个百分点。前两大正贡献是桂冠电力和源杰科技，分别贡献 2.36、1.61 个百分点，记录加入日均为 2026 年 12 月 14 日。')
p('在 2025 年，加入日过滤会让模型相对同池等权的净优势由正转负。2026 年过滤后仍领先，但绝对收益转负。记录加入日未必是首次加入日，历史调出股票也未补齐。全池等权目标受整手约束，2026 年平均持有 287 只，现金约 6.05%，模型组合现金约 0.40%。')
sub('收益集中在少数月份')
p('2026 年 12 个自然月中有 9 个月跑赢基准。7 月组合上涨 6.48%，指数下跌 5.91%，单月相差 12.40 个百分点。5 月则落后 6.91 个百分点。指数最大回撤 22.56%，组合为 12.35%。前五只盈利股票合计贡献 7.54 个百分点，超过整个组合的净收益。')
small('来源为 holdout/monthly.csv 和 holdout/attribution 下的逐股损益及成分日期分组。个股贡献由实际持仓期间损益扣分摊费用后除以初始资金，不能直接换算成剔除该股后的策略收益。')

page('6　十组回测检验排序的完整性')
p('每日对 297 至 300 只有效股票稳定降序排列，第 1 组分数最高。各组人数相差至多 1 只，余数由高分组依次分配。同分按代码槽位顺序。十个独立多头账户各自等权、各自付费。69,009 个有效股日全部入组，第 1 组逐日复现主回测。')
image('deciles','图 4　2026 年十组扣费净值与区间收益。左图强调最高分和最低分组，右图横轴为组号。')
table(['组号','零成本','扣费后','超额','夏普','最大回撤','单边换手'],[
[x.group,pct(x.gross),pct(x.net),pp(x.excess),f2(x.sharpe),pct(x.max_dd),pct(x.turnover)] for x in dec.itertuples()],
[.68,1,.95,.83,.72,1.15,1.1],emph=(1,10),sz=10.4,pad=42)
small('表 5　超额单位为百分点。第 1 组与第 10 组比较的是两只多头组合的收益差，不涉及实际卖空。')
p('第 1 组领先第 10 组 29.19 个百分点，但逐日只在 117/231 天占优。以第 1 组记 10 分、第 10 组记 1 分，分组分数与区间收益的秩相关系数为 0.576，零成本时为 0.733。第 6 组零成本仍亏 22.80%，说明中间组表现弱不能只归因于手续费。')
p('第一组比第二组零成本多赚 2.83 个百分点，扣费后差距扩大到 14.83 个百分点。第二组日均换手 46.44%，高于第一组的 19.20%。名次在分组边界附近变化会引发交易，比较分层需要同时看毛收益和净收益。')


page('7　结构消融能支持哪些判断')
p('以下 12 个变体与完整模型均以种子 317 从头训练一轮，在 2025 年验证。观察短期学习速度和交易特征。只有主模型继续训练，不能用它的第 14 轮与其他模型第一轮比较。')
ablate([('full','完整模型'),('O02','先尺度再跨股'),('O03','融合后再跨股一次'),
        ('without_retrieval','去历史检索，留 GRU'),('without_field_attention','去财报字段自注意力'),
        ('without_bidirectional','去双向跨模态注意力'),('without_market','去市场调制'),
        ('without_stock','去跨股网络'),('without_scale','四路直接拼接'),('without_dcn','去 DCN'),
        ('linear','线性评分头'),('without_macro','去宏观输入和标记'),('without_report_network','关闭财报网络')])
small('表 6　超额为相对沪深 300 的百分点差，换手为日均单边成交比例。表 7 至表 9 同口径。')
p('**历史检索和宏观输入。** 去检索后，RankIC 下降 0.0027，净收益下降 5.98 个百分点。去宏观后，两者也下降。前者说明按当天状态回看历史值得保留验证，后者还混合了宏观发布日标记的作用。')
p('**跨股比较和尺度融合。** 去市场调制或整个跨股网络后，排名相关略升，但收益下降、换手上升。两组仍有截面分位。先做尺度融合多赚 2.34 个百分点，直接拼接表现接近完整模型。再跨股一次增加参数，净收益反而下降。')
p('**财报交互。** 去字段注意力或双向注意力各有得失。关闭财报网络后 RankIC 最高，换手也升至 19.52%。该变体仍有估值、财报分位及报告位置。尚无证据表明复杂的财报编码在一轮内优于这些较短路径。')
p('**评分头。** 去 DCN 后 RankIC 提升，换手上升 3.64 个百分点。线性头净收益最高，但 RankIC 略低，最大回撤从 5.02% 增至 12.58%。线性头仍使用前面的深层网络，值得在相同早停预算下复核。')

page('8　损失函数和换手惩罚')
p('沿用完整结构和一轮训练预算。先改变损失，再固定 RankMSE 只改变惩罚系数。比较的是两组独立试验，未交叉搜索最优组合。')
ablate([('full','RankMSE'),('loss_mse','收益率 MSE'),('loss_ic','1 − IC'),('loss_softic','软排名相关损失'),
        ('loss_pair','成对排序损失'),('loss_mix','RankMSE + 成对项'),
        ('loss_mixic','RankMSE + IC 项'),('loss_all','RankMSE + 两项')],'训练目标')
small('表 7　成对项为 0.1 倍不同收益股票对的逻辑损失，IC 项为 0.05 × (1 − IC)。软排名用温度 0.03 近似分数之间的大小关系。')
p('收益率 MSE 的 RankIC 为负。单用成对排序虽略提高 RankIC，净收益却少了 15.48 个百分点。RankMSE 加 IC 项的净收益高 3.36 个百分点，ICIR 转正，换手下降，但夏普从 1.90 降至 1.74。下一轮优先复核这组权衡。')
sub('30% 是训练时的软目标')
ablate([('full','0（主模型）')]+[('turn_'+v,v) for v in ('0.001','0.003','0.01','0.03','0.1','0.3','1.0')],'惩罚系数 λ')
small('表 8　将每天的标准化分数平滑映射成前 10% 权重，温度 0.08。对相邻日权重绝对差之和取一半，再取批内均值。仅对均值超过 30% 的部分平方并乘 λ。')
p('λ 从 0 增至 1，实际换手只从 8.61% 降至 7.92%，净收益下降 0.99 个百分点。非零系数要带入前一日，会改变随机失活的采样。第一轮原本就低于目标，未证明惩罚在高换手时有效。冻结模型未加惩罚，也未另设交易缓冲。')

page('9　收益在不同年份和市场状态下的表现')
p('用逐步延长的训练期做时间对照。各次仅训练一轮，次年直接验证，均使用当前名单回溯。最后一行是前两节的参照组。')
ablate([('fold23','2021–22 → 2023'),('fold24','2021–23 → 2024'),('full','2021–24 → 2025')],'训练期 → 验证年')
small('表 9　三年的指数收益分别为 −12.23%、18.23% 和 21.73%。2023 年虽跑赢指数，投资者仍亏损 5.60%。2024 年强势表现没有在另外两年重复。')
sub('2026 年冻结模型的月度收益')
mo=read(hold,'monthly')
def mon(x):
    return [str(int(x.exit[-2:]))+' 月',pct(x.net),pct(x.benchmark),pp(x.excess)]
table(['月份','扣费后','指数','超额']*2,[mon(mo.iloc[k])+mon(mo.iloc[k+6]) for k in range(6)],
    [.65,.91,.89,.78]*2,left=(0,4),sz=10.4)
small('表 10　按持有期结束日归月。超额单位为百分点，区间复利收益不能由各月差额直接相加。1 月和 12 月为不完整月份。')
p('从市场方向看，113 个指数上涨日，组合日均上涨 0.57%，指数上涨 0.84%。在另 118 个交易日，组合日均下跌 0.48%，指数下跌 0.93%。这与防御性持仓相符，不能据此推断模型会预判涨跌。')
sub('单个样本外区间能给出多大把握')
table(['2026 年统计量','观测值','95% 重采样区间'],[
    ['日均 RankIC','0.0282','0.0021 至 0.0541'],
    ['相对沪深 300 的超额（百分点）','+21.67','−2.02 至 +48.55'],
    ['相对同池等权的超额（百分点）','+10.05','−15.01 至 +36.19'],
    ['日均单边换手','19.20%','16.99% 至 21.37%']],[2.83,1.15,2.2],sz=10.5)
small('表 11　按连续 10 个交易日循环分块，有放回抽取 5,000 次。组合与基准取相同日期，各自复合后求差。区间不含重选模型、成分回溯和财报更正的不确定性。')
p('日均排序相关的区间略高于零，两项超额的区间均跨零。日均排名相关利用全截面，前 30 只组合的收益更易受个股、行情和交易成本影响。')


page('10　训练改变了哪些参数')
p('按主训练种子还原初始化，逐张量与第 14 轮对比。主路径有 **2,398,977 个参数**，另有 257 个备用线性头参数没有更新。下表按计算顺序汇总参数。')
block=read(interpret,'parameter_blocks').set_index('module')
def summary(title,key):
    a=block.loc[key]
    return [title,f'{int(a.n):,}',pct(a.n/2398977),pct(a.relative_update),num(a.rms_delta,5)]
w=[7,14,30,100]
table(['模块','参数量','占主路径','相对位移','均方根位移'],
    [summary(str(l)+' 日个股分支','branches.'+str(j)) for j,l in enumerate(w)]+
    [summary(str(l)+' 日跨股比较','stocks.'+str(j)) for j,l in enumerate(w)]+
    [summary('尺度融合','fuse'),summary('非线性评分头','head')],
    [1.66,1.15,1.03,1.1,1.21],sz=10.2,pad=35)
small('表 12　相对位移为参数变化的欧氏范数除以初始范数。均方根位移按参数个数折算。两项均含权重衰减。')
p('评分头相对位移最大，30 日分支单参数的均方根位移最大。两者对初始化的尺度和参数数量敏感，无法由此判断哪个模块对收益贡献最大。')
sub('哪些字段真正改变了线性投影')
prj=read(interpret,'projection_shift').set_index('name')
def feature_row(k,name):
    a=prj.loc[k]
    return [name,int(a.weight_change_rank),num(a['update']),pct(a.train_nonzero),num(a.rms_shift)]
keys=[('REV_1','1 日反转'),('REV_5','5 日反转'),('PROFIT_CHANGE_SQ','单季归母利润同比变化 / 资产'),
    ('FLOAT_RATIO','自由流通股占比'),('ROE_CHANGE_YOY','滚动 ROE 同比变化'),('FB_CCE_ADD_BALANCE','FB_CCE_ADD_BALANCE')]
table(['输入分位字段','位移名次','列位移','非零比例','投影变化'],[feature_row(k,txt) for k,txt in keys],
      [2.45,.93,.85,.97,.95],sz=10.2,pad=37)
small('表 13　合并四个 620 → 64 截面映射的对应列。列位移乘训练期该分位输入的均方根，得到单字段引起的投影变化。列出投影变化前五及列位移第一项。')
p('列位移最大的财报字段只有约 0.04% 的有效股日输入非零。考虑输入后，短期反转与盈利变化更突出。缺失和截面居中都可能产生零值。这里只看一条线性路径，方向和最终作用还要核对输出与持仓。')

page('11　模型偏好哪些股票')
p('在沪深 300 固定池内部，模型这两年都偏好近期回落、成交额较低的股票。2026 年对小市值、低波动的偏好更强。实际持仓也呈现相同方向。')
pos=read(interpret,'positions').set_index(['year','name'])
ex={yr:read(interpret,'exposures_'+str(yr)).set_index('name') for yr in [2025,2026]}
factors=[('amount','当日成交额'),('TOTAL_MARKET_CAP','总市值'),('TURN_20','20 日换手率均值'),
         ('VOLATILITY_20','20 日波动率'),('ILLIQ_20','20 日非流动性'),('REV_1','1 日反转'),('REV_20','20 日反转'),
         ('RETURN_SINCE_REPORT','财报披露后累计收益'),('BP_LF','账面市值比'),('ROE_TTM','滚动净资产收益率'),
         ('REVENUE_GROWTH_TTM','滚动营收同比增长')]
table(['市场特征','2025 相关','2026 相关','2025 持仓分位','2026 持仓分位'],[
    [t]+[num(ex[y].loc[k,'mean_rho'],3) for y in ex]+[pct(pos.loc[(y,k),'position_pct']) for y in ex] for k,t in factors],
    [1.8,1,1,1.33,1.33],sz=10.2,pad=37)
small('表 14　相关为每日模型分数与特征的截面秩相关均值。持仓分位取信号日特征，按次日开盘调仓后的持仓市值加权，仅含有效字段，再跨日平均。50% 代表居中。')
p('2026 年，成交额和总市值在全部 231 个截面上都与评分负相关。非流动性用日绝对收益除以成交额后取均值。前 10% 持仓在这项指标上位于第 70 百分位，固定滑点可能低估低流动性股票的成本。')
sub('剔除常见风格后还剩多少排序信息')
style=read(interpret,'style_controls')
table(['区间','控制项','排名解释度','残差相关','95% 重采样区间'],[
    [int(a.year),str(a.controls.split('_')[-1])+' 项',pct(a.r2),num(a.corr),num(a.lo)+' 至 '+num(a.hi)] for a in style[style.controls!='raw'].itertuples()],
    [.74,.82,1.23,1.13,2.05],sz=10.3,pad=40)
small('表 15　对模型和收益排名分别做每日截面线性回归，含截距。报告模型排名的平均 R² 和两组残差的平均相关。控制项缺失填中间分位，区间算法同表 11。')
p('12 项含市值、账面市值比、盈利市值比、1、5、20 日反转、中期动量、换手、波动、ROE、负债率和营收增长。再加当日与 20 日均成交额、非流动性、换手比和披露后收益。2026 年仍有正相关，2025 年的区间跨零。未控制行业及非线性风格。')

page('12　盈利改善会改变模型对前期跌幅的判断吗')
p('回到最初的定价假设。每日分别按过去 20 日复权涨跌和滚动净资产收益率（ROE）的同比变化排序，各取上下三分之一，交叉为四组。比较各组的模型分位与随后实现的收益分位。分位越高，代表同日排名越靠前。')
cells=read(interpret,'interaction_cells')
def cellrow(a):
    price,earn=a.group.split('_')
    return [a.year,'偏弱' if price=='loser' else '偏强','较高' if earn=='higher' else '较低',
            f'{a.n:.1f}',pct(a.score_pct),pct(a.target_pct)]
table(['年份','20 日走势','ROE 变化','日均股数','模型分位','收益分位'],[cellrow(a) for a in cells.itertuples()],
      [.7,1.12,1.02,1.0,1.05,1.1],left=(0,1,2),sz=10.5,pad=42)
small('表 16　ROE 变化较高表示相对同日其他公司改善更多，绝对值仍可能为负。各组先等权后按日平均。收益分位只用有标签的股票。分位差与投资回报率单位不同。')
image('interaction','图 5　同一走势组内，ROE 变化较高组减较低组的平均分位差。横线为 10 日分块重采样区间，单位为分位百分点。')
p('**反转偏好在两年都存在。** 将两档 ROE 变化等权合并，前期弱势股的模型分位在 2025 和 2026 年分别高 26.81 和 25.82 个百分点。2026 年实际收益分位只高 0.41 个百分点，区间为 −1.52 至 +2.41。')
p('**盈利变化的方向不稳定。** 在弱势股中，ROE 变化较高组的模型分位差从 +9.12 变成 −7.24 个百分点。把弱势组与强势组的差再相减，2026 年模型交互差为 −1.95，实际收益为 +0.20，区间均含零。此处是事后分组，行业和规模差异也可能影响结果。')


page('13　四个时间窗口捕捉到相同的信息吗')
p('在同一天取每个窗口完成跨股比较后的 64 维向量，计算线性中心核对齐度（CKA）。它比较两套表示中股票彼此接近的程度，值越高，股票间关系越相似。再把一个窗口的所有个股向量替换为当日有效股均值，让该窗口只保留共同信息。')
image('scales','图 6　2026 年融合前的逐日截面 CKA 均值与单窗口替换实验。两项均使用冻结的第 14 轮参数。')
base={yr:js(interpret,'replay_'+str(yr)) for yr in [2025,2026]}
probes={yr:read(interpret,'probes_'+str(yr)).set_index('test') for yr in base}
for yr,b in base.items():
    assert b['top_replaced']==0 and b['max_diff']<=1e-4
    assert not probes[yr].index.duplicated().any() and len(probes[yr])==20
    np.testing.assert_allclose(probes[yr].rank_ic-b['rank_ic'],probes[yr].ic_change,atol=1e-7)
def delta(x):return f'{x:+.4f}'.replace('-','−') if abs(x)>.00005 else '0.0000'
rows=[]
for l in w:
    x,y=[probes[yr].loc['mean_'+str(l)] for yr in base]
    rows.append([str(l)+' 日',pct(x.top_replaced),delta(x.ic_change),pct(y.top_replaced),num(y.mean_rho,3),num(y.rank_ic),delta(y.ic_change)])
table(['窗口','25 替换率','25 ΔIC','26 替换率','26 相关','26 RankIC','26 ΔIC'],rows,
    [.66,.97,.84,.97,.78,.97,.82],emph=(4,),sz=10.2)
small('表 17　25、26 代表年份。替换率为相对原前 10% 名单的日均替换比例。相关为与原模型的日均排名相关。表 17 和 18 的 ΔIC 均指扰动后的 RankIC 减原值，负数代表排序变弱。')
sub('四个窗口中，100 日分支对入选名单影响最大')
p('替换 100 日分支后，两年分别约有 28.44% 和 27.91% 的入选股票发生变化，即每日约 8 至 9 只。2026 年的 RankIC 下降 0.0058，在四个窗口中降幅最大。2025 年则是 7 日窗口的降幅最大。')
p('14 日与 30 日的相似度最高（0.618），30 日与 100 日最低（0.511）。替换 30 日和 100 日分支，两年的 RankIC 都会下降。7 日和 14 日的影响会变号，不能仅凭相似度决定合并窗口。')
p('相同的财报、截面分位和重叠交易日都会带来共同信息。替换也会改变融合层收到的输入分布。这个检验能判断当前模型依赖哪些窗口，删去一路后重训能否补回信息仍待检验。')

page('14　固定权重后，哪些路径影响排名')
p('每次只改变一处输入或计算路径，其他权重固定。不更新参数，不重新选择模型。下表与四个窗口实验合计每年 20 项干预。每次都用同批次未干预预测作基准。')
items=[('cs_market','行情、股本与市值分位'),('cs_technical','量价衍生分位'),('cs_disclosure','披露时间与前后收益分位'),
       ('cs_value_size','估值与规模分位'),('cs_macro','宏观分位'),('cs_statements','三表原始科目分位'),
       ('cs_ratios','财报衍生指标分位'),('cs_all','全部 620 项分位'),
       ('no_market','市场调制'),('no_stock','跨股网络'),('no_dcn','DCN 交叉项'),('concat','尺度注意力及门控'),
       ('macro_and_dates','宏观序列及发布标记'),('report_branch','财报内容编码'),('bidirectional','双向跨模态注意力'),
       ('report_field_attention','财报字段自注意力')]
rows=[]
for k,title in items:
    x,y=[probes[yr].loc[k] for yr in base]
    rows.append([title,pct(x.top_replaced),delta(x.ic_change),pct(y.top_replaced),num(y.rank_ic),delta(y.ic_change)])
table(['置零或跳过的部分','25 替换率','25 ΔIC','26 替换率','26 RankIC','26 ΔIC'],rows,
    [2.08,.97,.82,.97,.98,.82],emph=(8,11,14),sz=10,pad=33)
small('表 18　前 8 行仅将当日截面分位置为中间值，保留时序输入。财报内容、估值和截面路径存在重叠，改变各项产生的差值不能相加。')
p('**截面信息与评分头。** 去全部截面分位，两年名单都替换约 42%。跳过 DCN 的影响也很大。两者的 RankIC 都下降。去跨股网络的降幅两年均约 0.004，说明模型会使用同日股票间的比较。')
p('**财报内容与交叉方式。** 2026 年去财报编码会换掉约半数入选股，RankIC 下降 0.0054。去字段自注意力或双向交叉仅替换 4.37% 或 10.95%，RankIC 还略升。表 6 中关闭财报网络后可以从头学习其他路径，两种试验回答的问题不同。')
p('**宏观通路。** 同日宏观分位没有个股差异，置零无影响。去宏观序列和发布标记，2026 年名单替换 20.46%，RankIC 仅下降 0.0002。宏观数据会改变选股，但预测增益仍不明确。')

page('15　研究结论与下一轮验证')
p('**保留冻结模型作为研究基线。** 本期能确认的是模型形成了有区别的股票排序，并在给定股票池和费用下跑赢了两项基准。尚不能确认这部分收益能在真实历史成分和可成交价格下复现。')
sub('最值得优先解决的三个问题')
p('**一、还原当时能买到的股票。** 补齐逐日调入、调出和历史退市记录，用当时可见名单重算截面分位、跨股注意力与标签。保留现有名单作对照。对更正过的财报记录版本日期，无法还原的样本另列敏感性结果。')
p('**二、比较相同训练预算下的模型。** 固定原有前 10% 等权规则与四指标选模方法。优先复核线性头、简化财报编码、去掉 100 日窗口和混合 IC 损失。分开修改，每组至少三个种子，在滚动验证年同时报告中位数和范围。')
p('**三、测试风格之外的收益。** 在行业、规模和流动性相近的股票中比较分组收益。用真实竞价成交与订单规模校准滑点。保持资产配置规则不变，将组合优化留给后续单独研究。2026 年已用于诊断，后续改动需在新的未见区间检验。')
sub('指标口径与复核')
p('RankIC 为模型分数和下一持有期收益的逐日 Spearman 相关均值。ICIR 为逐日 Pearson 相关均值除以样本标准差，不年化。夏普用零无风险利率和 252 日年化。选模年化超额由组合和基准分别复合年化后相减。单边换手为买卖金额合计除以调仓前资产的两倍，剔除首次建仓日，费用仍计入。')
p('按成交明细重算 6,425 笔交易的费用与现金，并核对净值。重新推理时，2025 年单个分数最大绝对差为 0.000046，2026 年为零。两年均无任何一天改变前 10% 名单。')
table(['复查内容','相对研究报告所在目录的文件'],[
    ['训练、选择与单轮对照','full/trends/epochs_20.csv、decision.json、comparison.csv'],
    ['十组与账户核验','holdout/deciles/summary.csv、holdout/audit.json'],
    ['参数与扰动','interpret/parameter_blocks.csv、interpret/probes_2026.csv'],
    ['风格与交叉检验','interpret/style_controls.csv、interpret/interaction_tests.csv']],
    [1.82,4.66],left=(0,1),sz=10.2,pad=40)
small('表 19　单轮对照包含 12 组结构、7 组损失、7 组换手和 2 组时间检验。详细数据来源、训练与回测程序见同目录《实验方案.md》。')


from zipfile import ZipFile
from tempfile import TemporaryDirectory
from lxml import etree as ET
with TemporaryDirectory(dir=tmp) as td:
    src=Path(td)/'raw.docx'
    d.save(src)
    for i,(body,link,url) in enumerate(notes,1):
        dst=Path(td)/f'ref{i}.docx'
        insert_note(str(src),str(dst),'footnote',f'[[R{i}]]',body,link_text=link,link_url=url)
        src=dst
    with ZipFile(src) as z:
        assert z.testzip() is None
        xml=z.read('word/document.xml')
        assert b'[[R' not in xml
        tags=ET.fromstring(xml)
        assert len(list(tags.iter(qn('w:footnoteReference'))))==len(notes)
        assert len(list(ET.fromstring(z.read('word/footnotes.xml')).iter(qn('w:hyperlink'))))==sum(l is not None for _,l,u in notes)
    dest.write_bytes(src.read_bytes())
print(dest, dest.stat().st_size, 'bytes',len(d.tables),'tables',len(d.inline_shapes),'figures',len(notes),'notes')
