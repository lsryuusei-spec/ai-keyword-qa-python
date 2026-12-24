"""人工智能基础关键词问答。运行本脚本后，打开同目录中的 index.html。"""
from pathlib import Path
from html import escape
from inspect import getsourcelines
import json,sys,csv
here=Path(__file__).resolve().parent
data=here/'data'
out=here/'results'

def readcsv(f):
    with Path(f).open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))

def writecsv(path,header,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h)
        w.writerow(header)
        w.writerows(rows)

def view(title,lines,filename,source=False):
    """供 HTML 显示和报告导出的同一幅 SVG。文本来自当前函数源码或实时计算结果。"""
    font='Menlo,Consolas,Heiti SC,Microsoft Yahei,monospace' if source else 'PingFang SC,Heiti SC,Microsoft Yahei,sans-serif'
    width=1120
    height=86+len(lines)*33
    bg,ink,accent=('#182e3b','#f4faf9','#80dbc8') if source else ('#ebf4f1','#163e3b','#00685c')
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" xml:space="preserve">',
           f'<rect width="{width}" height="{height}" fill="{bg}"/>',
           f'<text x="24" y="39" font-family="PingFang SC,Heiti SC,sans-serif" font-size="24" fill="{accent}" font-weight="bold">{escape(title)}</text>']
    for i,line in enumerate(lines):
        parts.append(f'<text x="24" y="{80+i*33}" font-family="{font}" font-size="{21 if source else 23}" fill="{ink}">{escape(line)}</text>')
    parts.append('</svg>')
    screen=''.join(parts)
    (out/filename).write_text(screen,encoding='utf8')
    return screen

def screens(func,summary,payload):
    out.mkdir(parents=True,exist_ok=True)
    lines,start=getsourcelines(func)
    code=[f'{start+i:>3}  {s.rstrip()}' for i,s in enumerate(lines)]
    view('核心代码    /    '+func.__name__,code,'source.svg',True)
    view('运行结果    /    '+TITLE,summary,'result.svg')
    (out/'run.txt').write_text('\n'.join(summary)+'\n',encoding='utf-8')
    for item in summary:
        print(item)
    blob=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    page=PAGE.replace('DATA_HERE',blob)
    (here/'index.html').write_text(page,encoding='utf-8')
    print('离线界面已生成，可用浏览器打开 index.html。')


TITLE='人工智能基础关键词问答'

BANK=[
('基础','人工智能能做什么？','从数据和规则中获取信息，完成识别、预测、决策等任务。','人工智能 AI'),
('基础','机器学习是什么？','利用数据中的规律改善模型在特定任务上的表现。','机器学习 学习算法'),
('基础','如何区分监督学习？','训练样本给出目标标签，模型学习从输入到目标的映射。','监督学习 有标签 标签'),
('基础','无监督学习如何分组？','没有预先给出的目标标签时，可以按样本相似程度聚类。','无监督学习 聚类 无标签'),
('数据','训练集有什么用？','训练集提供拟合模型参数所用的样本。','训练集 拟合参数'),
('数据','验证集有什么用？','比较不同方案或超参数，辅助模型选择。','验证集 调参'),
('数据','为什么保留测试集？','用未参与模型选择的样本检验最后确定的模型。','测试集 检验'),
('数据','什么是数据泄漏？','把预测时不可能知道的信息用进训练或调参，令验证结果虚高。','数据泄漏 泄漏 未来信息'),
('方法','什么是分类？','从事先定义的类别中选出一个或多个适用标签。','分类 离散类别'),
('方法','回归有什么用途？','预测连续数量，例如某场演出的到场人数期望值。','回归 连续值'),
('训练','损失函数有什么用？','用数值衡量预测与目标之间的偏差，为训练提供优化目标。','损失 损失函数'),
('训练','什么是学习率？','控制每次根据梯度调整参数的步长。','学习率 步长'),
('训练','什么是过拟合？','模型在训练数据上表现很好，换到新数据时明显变差。','过拟合 泛化差'),
('训练','什么是欠拟合？','模型还没学到足够的规律，在训练集上表现也较差。','欠拟合'),
('评估','怎样计算准确率？','所有样本中预测正确的比例。','准确率 正确率 accuracy'),
('评估','怎样计算精确率？','预测为正的样本中，实际为正的比例。','精确率 查准率 precision'),
('评估','什么叫召回率？','实际为正的样本中，被模型找到的比例。现场求助漏分会降低召回率。','召回率 查全率 recall'),
('评估','什么是混淆矩阵？','按真实类别和预测类别交叉计数，能看到哪两类经常被混淆。','混淆矩阵 错分')]
MISSING='抱歉，未找到相关答案，请尝试其他问题'

def build():
    qa,tags,index={},{},{}
    for group,q,a,words in BANK:
        qa[q]=a
        tags[q]=set(words.split())
        for word in tags[q]:
            index.setdefault(word,[]).append(q)
    return qa,tags,set().union(*tags.values()),index

def extract(text,vocabulary):
    line=text.casefold()
    found={w for w in vocabulary if w.casefold() in line}
    # “无监督学习”中的“监督学习”不重复计分。若句中另有独立出现则保留。
    for word in found.copy():
        rest=line
        for larger in sorted(found,key=len,reverse=True):
            if len(larger)>len(word) and word.casefold() in larger.casefold():
                rest=rest.replace(larger.casefold(),'')
        if word.casefold() not in rest:
            found.discard(word)
    return found

def answer(text,qa,tags):
    recognized=extract(text,set().union(*tags.values()))
    score,reply=0,MISSING
    for q in qa:
        overlap=len(recognized & tags[q])
        if overlap>score:
            score,reply=overlap,qa[q]
    return reply

def session(lines,qa,tags):
    history,replies=[],[]
    for line in lines:
        if line.strip()=='退出':
            break
        history.append(line)
        replies.append(answer(line,qa,tags))
    return history,replies



def run():
    qa,tags,vocabulary,index=build()
    writecsv(data/'知识库.csv',['分类','问题','答案','关键词'],BANK)
    writecsv(out/'关键词索引.csv',['关键词','问题'],((w,'、'.join(index[w])) for w in sorted(index)))
    lines=['如何区分无监督学习？','准确率准确率怎么计算？','演出几点开始？','退出','测试集']
    if '--chat' in sys.argv:
        lines=[]
        while True:
            try:
                line=input('提问（输入退出结束）> ')
            except EOFError:
                break
            lines.append(line)
            if line.strip()=='退出':
                break
            print(answer(line,qa,tags))
    history,replies=session(lines,qa,tags)
    # 交互内容只在本地会话内保留，不把用户输入自动保存到演示文件。
    if '--chat' in sys.argv:
        print('提问次数',len(history))
        return
    writecsv(out/'对话记录.csv',['序号','问题','答案'],((i,q,a) for i,(q,a) in enumerate(zip(history,replies),1)))
    summary=[f'知识库    {len(qa)} 组问答    {len(set(item[0] for item in BANK))} 个分类    {len(vocabulary)} 个关键词']
    for q,a in zip(history,replies):
        summary.extend(['问    '+q,'答    '+a])
    summary.append(f'收到退出指令，历史中保留 {len(history)} 次提问，后续输入不再处理。')
    screens(answer,summary,{'bank':BANK,'absent':MISSING})



PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>人工智能基础关键词问答</title><style>
*{box-sizing:border-box}body{margin:0;color:#183331;background:#f4f5f0;font:16px/1.7 system-ui,"PingFang SC","Microsoft Yahei",sans-serif}header{background:#0e3936;color:white}main,.bound{max-width:1050px;margin:auto;padding:24px 28px}header .bound{padding-top:32px;padding-bottom:24px}header p{color:#d0e5dc;margin:5px 0}
h1{font-size:clamp(26px,4vw,39px);margin:4px 0 7px;line-height:1.35;letter-spacing:.02em}h2{margin:0 0 15px;font-size:24px}h3{font-size:18px;margin:18px 0 8px}p{margin:8px 0}small,.muted{color:#526960;font-size:14px}.k{color:#ffcf85;font-size:13px;letter-spacing:.09em;font-weight:700}
nav{background:white;border-bottom:1px solid #dde1db}nav .bound{display:flex;gap:5px;padding-top:9px;padding-bottom:9px;overflow:auto}
button,input,select{font:inherit;padding:7px 13px;color:inherit;border:1px solid #b3c6bf;border-radius:7px;background:white;max-width:100%}input[type=range]{padding:0;accent-color:#006a5c;flex-grow:1;min-width:70px}
button{cursor:pointer;font-weight:600;white-space:nowrap}button:hover{background:#ebf2ec}button:disabled{opacity:.55;cursor:default}nav button{border:0}button[aria-pressed=true],button.go{background:#006653;color:white;border-color:#006653}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #e49220}a{color:#006553;text-underline-offset:3px}
article,details{border:1px solid #dfe5dc;background:white;border-radius:13px;padding:22px 25px;margin:0 0 16px;overflow-wrap:anywhere}summary{cursor:pointer;font-weight:650}.tab[hidden]{display:none}table{width:100%;border-collapse:collapse;font-size:15px;text-align:left}th,td{padding:10px 9px;border-bottom:1px solid #e0e5de;vertical-align:top}th{background:#eef3ed;color:#34554b}td:first-child{font-weight:600}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.row{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin:10px 0}.stretch{flex:1;min-width:125px}.row label{font-size:14px}.call,.feedback{padding:13px 16px;font-size:15px;margin:14px 0;border-left:4px solid #068575;background:#eaf6ef}.feedback:empty{display:none}.warn{background:#fdf2e0;border-color:#d38327}.tag{font-size:13px;font-weight:650;color:#006957;padding:3px 8px;border-radius:4px;background:#e6f4eb}.num{font-size:24px;line-height:1.5;font-weight:700;color:#006653}.label{font-size:14px;color:#536761}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0}.metrics>div{background:#f0f5ef;border-radius:8px;padding:12px}
code,pre{background:#eef2ee;color:#16433e;font-family:ui-monospace,monospace;border-radius:6px;font-size:14px}code{padding:2px 5px}pre{padding:14px;overflow-wrap:anywhere;white-space:pre-wrap}.scroll{overflow:auto}.cell{display:inline-flex;align-items:center;justify-content:center;border:1px solid #a4c3b3;border-radius:7px;background:#eff7f5;min-width:42px;padding:7px 10px;font-weight:600;gap:5px}.cell em{font-size:11px;color:#6b7c74;font-weight:400}.list{display:flex;flex-wrap:wrap;gap:5px;margin:8px 0}.big{font-size:19px;font-weight:550}#splot{width:100%;height:180px;border-bottom:1px solid #adcabc;background:linear-gradient(#f3f6f1 1px,transparent 1px);background-size:100% 25%}.diagram{display:block;width:100%;max-height:185px;margin:auto}#chat{max-height:325px;overflow:auto}#chat div{padding:8px 0;border-bottom:1px solid #e0e5dd}ul,ol{padding-left:22px}li{margin:5px 0}footer{font-size:13px;color:#63766e;padding:16px 0 35px}.check label{display:block;cursor:pointer;margin:8px 0}.check input{accent-color:#006653}#qtext{min-height:55px}
@media(max-width:680px){.bound,main{padding:15px 12px}article,details{padding:16px 14px}.grid{grid-template-columns:1fr;gap:0}.metrics{grid-template-columns:1fr 1fr}.row{gap:6px}button,select,input{font-size:15px;padding:7px 9px}h2{font-size:21px}th,td{padding:9px 6px;font-size:14px}.scroll table{min-width:520px}}
@media print{.tab[hidden]{display:block}nav,button,footer{display:none}article,details{break-inside:avoid}header,body{color:black;background:white}header p,.k{color:black}}
img{width:100%;display:block;border-radius:8px;height:auto} details{margin-top:10px} </style>
<header><div class="bound"><div class="k">PYTHON　/　离线演示</div><h1>人工智能基础关键词问答</h1><p>人工智能基础问答　/　关键词、交集与多轮会话</p></div></header>
<main><article><h2>18 组知识的关键词问答</h2><p>输入两次“准确率”只计一个关键词。再试“无监督学习”和“监督学习”，观察较长的词如何避免被一并算入短词。</p>
<div id="examples" class="row"></div><div id="chat" aria-live="polite"></div>
<form id="ask" class="row"><input id="line" class="stretch" placeholder="输入问题或“退出”" aria-label="提问" required><button type="submit" class="go" id="send">提问</button><button type="button" id="new">新会话</button></form><div id="hcount" class="muted"></div>
<p>交集按集合大小比较。这里并列时取知识库中较早的一项，空交集返回指定原句。退出命令结束对话，历史保留此前提问，包括未命中的问题。</p></article>
<details><summary>查看关键词索引与问题</summary><div id="bank"></div></details>
<article><h2>运行记录</h2><img alt="本次运行结果" src="results/result.svg"><details><summary>核心代码</summary><img src="results/source.svg" alt="核心代码"></details></article><footer>本地运行，数据不外传。</footer></main><script id="data" type="application/json">DATA_HERE</script><script>
'use strict';
const $=id=>document.getElementById(id), D=JSON.parse($('data').textContent), escapeText=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const each=(q,f)=>Array.from(document.querySelectorAll(q)).forEach(f);
let historyList=[];
const words=[...new Set(D.bank.flatMap(b=>b[3].split(' ')))];
function ask(text){
 const q=text.trim();if(!q||$('send').disabled)return;
 let note,reply;
 if(q==='退出'){$('send').disabled=$('line').disabled=true;reply='会话结束。';note='此前的问题仍保留。'}
 else{
 historyList.push(q);
 const found=words.filter(w=>q.toLowerCase().includes(w.toLowerCase()));
 const hits=found.filter(w=>found.reduce((t,v)=>v.length>w.length&&v.toLowerCase().includes(w.toLowerCase())?t.replaceAll(v.toLowerCase(),''):t,q.toLowerCase()).includes(w.toLowerCase()));
 const scores=D.bank.map(r=>r[3].split(' ').filter(w=>hits.includes(w)).length),m=Math.max(...scores);
 reply=m?D.bank[scores.indexOf(m)][2]:D.absent;
 note='命中 '+(hits.join('、')||'无')+'　最高交集 '+m+(m&&scores.filter(x=>x===m).length>1?'　并列时取先出现项':'');
 }
 $('chat').insertAdjacentHTML('beforeend','<div><b>'+escapeText(q)+'</b><br>'+escapeText(reply)+'<br><small>'+escapeText(note)+'</small></div>');
 $('chat').scrollTop=$('chat').scrollHeight;$('line').value='';$('hcount').textContent='已记录 '+historyList.length+' 个提问。';
}
$('ask').onsubmit=e=>{e.preventDefault();ask($('line').value)};
$('new').onclick=()=>{historyList=[];$('chat').innerHTML='';$('send').disabled=$('line').disabled=false;$('line').value='';$('hcount').textContent='已记录 0 个提问。'};
$('new').onclick();$('examples').innerHTML=['准确率准确率','无监督学习','演出几点开始','退出'].map(t=>'<button>'+t+'</button>').join('');$('examples').onclick=e=>{if(e.target.tagName==='BUTTON')ask(e.target.textContent)};
$('bank').innerHTML='<table><tr><th>类别</th><th>问题</th><th>关键词</th></tr>'+D.bank.map(r=>'<tr><td>'+r[0]+'</td><td>'+r[1]+'</td><td>'+r[3]+'</td></tr>').join('')+'</table>';
</script></html>"""

if __name__=="__main__":
    run()
