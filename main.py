"""小型人工智能基础问答系统。

核心功能：
1. 知识库构建：预设 20 组人工智能基础问答，以字典存储（问题→答案），提取核心关键词
   存入去重集合，并构建关键词倒排索引与主题分类以优化查询效率。
2. 问答匹配：提取用户提问中的关键词集合（支持大小写统一与长词覆盖去重），通过关键词
   倒排索引缩小候选集后计算集合交集，返回交集最多的问题答案；零交集返回固定提示。
3. 用户交互与记录：提供可视化网页交互界面（index.html）及终端交互模式（--chat），
   支持连续提问与输入“退出”结束会话，并将所有用户提问记录存入列表。
"""

import csv
from html import escape
from inspect import getsourcelines
import json
from pathlib import Path
import sys

TITLE = "人工智能基础关键词问答"
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "results"
MISSING = "抱歉，未找到相关答案，请尝试其他问题"

# 20 组人工智能基础问答：(分类, 问题, 答案, 核心关键词列表)
BANK = [
    ("基础", "什么是人工智能？", "人工智能是让计算机模拟人类感知、推理、学习与决策能力的技术，常用于图像识别、自然语言处理与智能推荐。", "人工智能 AI 定义"),
    ("基础", "Python在人工智能中有什么作用？", "Python 语法简洁、生态完善，拥有 NumPy、PyTorch、scikit-learn 等丰富库，是人工智能开发与模型训练的首选语言。", "Python 编程语言 生态 作用"),
    ("基础", "机器学习是什么？", "机器学习让计算机从历史数据中自动归纳规律，无需显式编写全部规则即可持续改进预测或决策表现。", "机器学习 学习算法"),
    ("基础", "机器学习和深度学习有什么区别？", "深度学习是机器学习的子领域，通过多层神经网络自动提取高维特征；传统机器学习通常依赖人工特征工程。", "深度学习 神经网络 区别"),
    ("基础", "如何区分监督学习？", "监督学习的训练样本包含输入特征与目标标签，模型通过拟合输入到标签的映射来完成分类或回归任务。", "监督学习 有标签 标签"),
    ("基础", "无监督学习如何分组？", "无监督学习不依赖预先标注的目标标签，常通过聚类或降维发现样本内在的相似结构与分布规律。", "无监督学习 聚类 无标签"),
    ("数据", "训练集有什么用？", "训练集提供模型学习与拟合内部参数所用的历史样本数据。", "训练集 拟合参数"),
    ("数据", "验证集有什么用？", "验证集用于在训练过程中比较不同模型结构或超参数方案，辅助模型选择与调优。", "验证集 调参 超参数"),
    ("数据", "为什么保留测试集？", "测试集不参与训练与调参，专门用于客观评估最终模型在未知数据上的泛化能力。", "测试集 检验 泛化"),
    ("数据", "什么是数据泄漏？", "数据泄漏指预测阶段本不可知的信息混入训练或调参流程，导致评估指标虚高而线上表现下降。", "数据泄漏 泄漏 未来信息"),
    ("方法", "什么是分类？", "分类任务从预先定义的离散类别中为输入样本预测一个或多个标签，例如垃圾邮件识别。", "分类 离散类别"),
    ("方法", "回归有什么用途？", "回归任务用于预测连续数值，例如根据历史特征预测房价、气温或销量趋势。", "回归 连续值"),
    ("训练", "损失函数有什么用？", "损失函数用数值量化模型预测值与真实目标之间的偏差，为梯度下降等优化算法指明更新方向。", "损失 损失函数 偏差"),
    ("训练", "什么是学习率？", "学习率决定梯度下降中每次更新模型参数的步长；过大易震荡不收敛，过小则训练过慢。", "学习率 步长 梯度"),
    ("训练", "什么是过拟合？", "过拟合指模型过度记住训练集噪声，在训练集表现极好但换到新数据时效果明显变差。", "过拟合 泛化差"),
    ("训练", "什么是欠拟合？", "欠拟合指模型表达能力不足或训练不充分，尚未学到数据主要规律，在训练集上表现同样较差。", "欠拟合"),
    ("评估", "怎样计算准确率？", "准确率等于预测正确的样本数除以总样本数，适合类别分布较均衡的分类任务。", "准确率 正确率 accuracy"),
    ("评估", "怎样计算精确率？", "精确率指所有被模型预测为正类的样本中，实际确为正类的比例，又称查准率。", "精确率 查准率 precision"),
    ("评估", "什么叫召回率？", "召回率指所有实际为正类的样本中被模型成功检出的比例，又称查全率；漏报正样本会降低召回率。", "召回率 查全率 recall"),
    ("评估", "什么是混淆矩阵？", "混淆矩阵按真实类别与预测类别交叉统计样本数量，可直观定位模型最容易混淆的类别对。", "混淆矩阵 错分"),
]


# ==================== 基础文件与视图工具 ====================

def readcsv(path):
    """读取 UTF-8-SIG 编码的 CSV 文件并返回字典列表。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def writecsv(path, header, rows):
    """将表头与数据行写入 UTF-8-SIG 编码的 CSV 文件。"""
    target = Path(path)
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def view(title, lines, filename, source=False):
    """将核心代码或运行摘要渲染为 SVG 矢量图。"""
    font = (
        "Menlo,Consolas,Heiti SC,Microsoft Yahei,monospace"
        if source
        else "PingFang SC,Heiti SC,Microsoft Yahei,sans-serif"
    )
    width = 1120
    height = 88 + len(lines) * 32
    bg, ink, accent = (
        ("#182e3b", "#f4faf9", "#80dbc8")
        if source
        else ("#ebf4f1", "#163e3b", "#00685c")
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" xml:space="preserve">',
        f'<rect width="{width}" height="{height}" fill="{bg}"/>',
        f'<text x="24" y="40" font-family="PingFang SC,Heiti SC,sans-serif" '
        f'font-size="24" fill="{accent}" font-weight="bold">{escape(title)}</text>',
    ]
    font_size = 20 if source else 22
    for idx, line in enumerate(lines):
        parts.append(
            f'<text x="24" y="{80 + idx * 32}" font-family="{font}" '
            f'font-size="{font_size}" fill="{ink}">{escape(line)}</text>'
        )
    parts.append("</svg>")
    svg_text = "".join(parts)
    (OUT_DIR / filename).write_text(svg_text, encoding="utf-8")
    return svg_text


def screens(func, summary, payload):
    """生成 source.svg、result.svg 与可视化交互页面 index.html。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines, start = getsourcelines(func)
    code = [f"{start + i:>3}  {line.rstrip()}" for i, line in enumerate(lines)]
    view("核心代码    /    " + func.__name__, code, "source.svg", source=True)
    view("运行结果    /    " + TITLE, summary, "result.svg", source=False)
    for item in summary:
        print(item)
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (HERE / "index.html").write_text(PAGE.replace("DATA_HERE", blob), encoding="utf-8")


# ==================== 核心模块：知识库、关键词匹配与会话 ====================

def build(bank=None):
    """构建知识库核心结构：问答字典、逐题关键词集合、去重总词表与关键词倒排索引。"""
    source = BANK if bank is None else bank
    qa = {}
    tags = {}
    index = {}
    for _group, question, ans, words in source:
        qa[question] = ans
        kw_set = set(words.split())
        tags[question] = kw_set
        for word in kw_set:
            index.setdefault(word, []).append(question)
    vocabulary = set().union(*tags.values()) if tags else set()
    return qa, tags, vocabulary, index


def build_categories(bank=None):
    """按主题分类聚合知识库问题，便于界面分类浏览。"""
    source = BANK if bank is None else bank
    categories = {}
    for group, question, _ans, _words in source:
        categories.setdefault(group, []).append(question)
    return categories


def extract(text, vocabulary):
    """从用户输入文本中提取命中的核心关键词集合（统一大小写并执行长词覆盖去重）。

    例如输入“无监督学习”时，“监督学习”是其子串；先移除所有更长匹配词覆盖的片段，
    仅当短词在剩余文本中独立出现时才保留，避免短词误计分。
    """
    line = text.casefold()
    found = {word for word in vocabulary if word.casefold() in line}
    for word in found.copy():
        rest = line
        for larger in sorted(found, key=len, reverse=True):
            if len(larger) > len(word) and word.casefold() in larger.casefold():
                rest = rest.replace(larger.casefold(), "")
        if word.casefold() not in rest:
            found.discard(word)
    return found


def _build_index_from_tags(tags):
    """根据逐题关键词集合构建倒排索引（关键词 → 问题列表）。"""
    index = {}
    for question, kw_set in tags.items():
        for word in kw_set:
            index.setdefault(word, []).append(question)
    return index


def match_detail(text, qa, tags, index=None):
    """利用关键词倒排索引缩小候选问题集合，通过集合交集计算并返回详细匹配结果。"""
    vocabulary = set().union(*tags.values()) if tags else set()
    recognized = extract(text, vocabulary)
    if not recognized:
        return {
            "reply": MISSING,
            "matched_question": None,
            "hits": [],
            "score": 0,
            "candidates_checked": 0,
            "total_questions": len(qa),
            "ties": [],
        }

    # 使用关键词倒排索引仅提取包含至少一个命中词的候选问题，避免全库线性扫描
    inv = index if index is not None else _build_index_from_tags(tags)
    candidate_set = set()
    for word in recognized:
        candidate_set.update(inv.get(word, ()))
    # 按知识库录入顺序排列候选，保证交集得分并列时结果稳定可预测
    candidates = [q for q in qa if q in candidate_set]

    best_score = 0
    best_question = None
    ties = []
    for question in candidates:
        overlap = len(recognized & tags[question])
        if overlap > best_score:
            best_score = overlap
            best_question = question
            ties = [question]
        elif overlap == best_score and overlap > 0:
            ties.append(question)

    return {
        "reply": qa[best_question] if best_question is not None else MISSING,
        "matched_question": best_question,
        "hits": sorted(recognized),
        "score": best_score,
        "candidates_checked": len(candidates),
        "total_questions": len(qa),
        "ties": ties,
    }


def answer(text, qa, tags, index=None):
    """根据关键词集合交集返回最匹配答案；无匹配时返回固定提示语。"""
    return match_detail(text, qa, tags, index=index)["reply"]


def session(lines, qa, tags, index=None):
    """处理多轮用户输入直到遇到“退出”，忽略空白行并将所有有效提问存入列表。"""
    history = []
    replies = []
    for raw_line in lines:
        cleaned = raw_line.strip()
        if not cleaned:
            continue
        if cleaned == "退出":
            break
        history.append(cleaned)
        replies.append(answer(cleaned, qa, tags, index=index))
    return history, replies


class QAEngine:
    """面向对象封装的人工智能问答引擎，统一管理知识库、倒排索引与提问历史。"""

    def __init__(self, bank=None):
        self.qa, self.tags, self.vocabulary, self.index = build(bank)
        self.categories = build_categories(bank)
        self.history = []
        self.active = True

    def ask(self, text):
        """提交一条用户提问；收到“退出”即终止当前会话并保留历史记录。"""
        cleaned = text.strip()
        if not cleaned or not self.active:
            return None
        if cleaned == "退出":
            self.active = False
            return {"reply": "会话已结束，历史提问记录已保留。", "exited": True, "hits": [], "score": 0}
        self.history.append(cleaned)
        detail = match_detail(cleaned, self.qa, self.tags, index=self.index)
        detail["exited"] = False
        return detail

    def reset(self):
        """开启新会话并清空提问历史。"""
        self.history = []
        self.active = True


def run():
    """主入口：生成知识库/索引 CSV、运行示例或交互问答，并输出可视化页面。"""
    qa, tags, vocabulary, index = build()
    writecsv(DATA_DIR / "知识库.csv", ["分类", "问题", "答案", "关键词"], BANK)
    writecsv(
        OUT_DIR / "关键词索引.csv",
        ["关键词", "关联问题"],
        ((word, "、".join(index[word])) for word in sorted(index)),
    )

    if "--chat" in sys.argv:
        engine = QAEngine()
        print(f"已加载 {len(engine.qa)} 组 AI 知识库问答，输入问题开始提问，输入“退出”结束：")
        while engine.active:
            try:
                user_input = input("> ")
            except EOFError:
                break
            res = engine.ask(user_input)
            if res is None:
                continue
            print(res["reply"])
            if not res["exited"]:
                hits_str = "、".join(res["hits"]) if res["hits"] else "无"
                print(
                    f"  [命中词：{hits_str} | 交集得分：{res['score']} | "
                    f"倒排候选：{res['candidates_checked']}/{res['total_questions']}]"
                )
        print(f"会话结束，共记录 {len(engine.history)} 次有效提问：{engine.history}")
        return

    demo_lines = [
        "如何区分无监督学习？",
        "Python在人工智能中有什么作用？",
        "准确率准确率怎么计算？",
        "明天天气怎么样？",
        "退出",
        "测试集",
    ]
    history, replies = session(demo_lines, qa, tags, index=index)
    writecsv(
        OUT_DIR / "对话记录.csv",
        ["序号", "问题", "答案"],
        ((idx, q, a) for idx, (q, a) in enumerate(zip(history, replies), start=1)),
    )

    cat_count = len({item[0] for item in BANK})
    demo_records = [
        {"question": q, **match_detail(q, qa, tags, index=index)}
        for q in history
    ]
    summary = [
        f"知识库    共 {len(qa)} 组问答    {cat_count} 个分类    {len(vocabulary)} 个去重关键词（已建倒排索引）",
    ]
    for rec in demo_records:
        hits_str = "、".join(rec["hits"]) if rec["hits"] else "无"
        summary.append(
            f"问    {rec['question']}    [命中：{hits_str} | 候选 {rec['candidates_checked']}/{rec['total_questions']} | 得分 {rec['score']}]"
        )
        summary.append(f"答    {rec['reply']}")
    summary.append(f"会话结束  收到“退出”指令后立即停止，历史列表共保留 {len(history)} 条提问。")

    payload = {
        "bank": [list(item) for item in BANK],
        "vocabulary": sorted(vocabulary),
        "index": {k: index[k] for k in sorted(index)},
        "absent": MISSING,
        "demo": demo_records,
    }
    screens(match_detail, summary, payload)


# ==================== 交互式可视化前端 ====================

PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>人工智能基础关键词问答 · 可视化交互系统</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#183331;background:#f4f5f0;font:15px/1.65 system-ui,"PingFang SC","Microsoft Yahei",sans-serif}
header{background:linear-gradient(125deg,#0e3936 0%,#14544c 100%);color:#fff}
main,.bound{max-width:1100px;margin:auto;padding:22px 26px}
header .bound{padding:24px 26px}
header h1{font-size:28px;margin:0 0 4px;letter-spacing:.02em}
header p{color:#cfe6dd;margin:0;font-size:14px}
h2{margin:0 0 12px;font-size:20px;color:#0e3936;display:flex;align-items:center;gap:8px}
h2 .badge{font-size:12px;background:#006653;color:#fff;padding:2px 8px;border-radius:4px;font-weight:600}
h3{font-size:15px;margin:10px 0 8px;color:#16433e}
.card{border:1px solid #d9e2db;background:#fff;border-radius:12px;padding:18px 22px;margin:0 0 16px;box-shadow:0 2px 8px rgba(14,57,54,.04)}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:0 0 14px}
.metric{background:#f0f6f2;border:1px solid #d9e7de;border-radius:8px;padding:10px 12px;text-align:center}
.metric .k{font-size:12px;color:#4f6b63}
.metric .v{font-size:20px;font-weight:700;color:#006653;font-variant-numeric:tabular-nums;margin-top:2px}
.qa-grid{display:grid;grid-template-columns:2.15fr 1fr;gap:14px;align-items:start}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:8px 0}
.stretch{flex:1;min-width:160px}
button,input{font:inherit;font-size:13px;padding:7px 12px;color:inherit;border:1px solid #b3c6bf;border-radius:6px;background:#fff}
button{cursor:pointer;font-weight:600;white-space:nowrap}
button:hover{background:#e9f3ee}
button:disabled{opacity:.5;cursor:default}
button.primary{background:#006653;color:#fff;border-color:#006653}
button.primary:hover{background:#005344}
button.chip{padding:4px 9px;font-size:12px;background:#f2f7f4;border-color:#c6d8d0;font-weight:500}
button.chip.active{background:#006653;color:#fff;border-color:#006653}
#chat{border:1px solid #dce6df;border-radius:9px;background:#fbfdfb;padding:12px 14px;min-height:240px;max-height:360px;overflow:auto}
.msg{padding:9px 11px;border-radius:8px;margin-bottom:9px;background:#fff;border:1px solid #e1eae4}
.msg:last-child{margin-bottom:0}
.msg .q{font-weight:700;color:#0e3936;font-size:14px}
.msg .a{margin:4px 0;color:#1b3b37;font-size:13.5px}
.msg .meta{font-size:12px;color:#526e66;display:flex;gap:10px;flex-wrap:wrap}
.msg.miss{background:#fff9f5;border-color:#efd2be}
.msg.exit{background:#f1f6f3;border-style:dashed}
.tag-hit{background:#ddf3e8;color:#005f46;padding:1px 6px;border-radius:4px;font-weight:600}
.tag-zero{background:#fdebd7;color:#9a4c00;padding:1px 6px;border-radius:4px;font-weight:600}
.hist-box{border:1px solid #dce6df;border-radius:9px;background:#f7faf7;padding:12px 14px}
.hist-list{margin:8px 0 0;padding-left:20px;font-size:13px;color:#1d3f3a}
.hist-list li{margin:5px 0;word-break:break-all}
.vocab-wrap{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 12px}
.kw-pill{font-size:12px;background:#edf6f1;color:#0e473c;border:1px solid #cde0d7;padding:2px 8px;border-radius:12px}
table{width:100%;border-collapse:collapse;font-size:13px;text-align:left}
th,td{padding:7px 9px;border-bottom:1px solid #e1e8e2;vertical-align:top}
th{background:#edf4ef;color:#274a42;font-weight:700}
.cat-badge{display:inline-block;padding:1px 7px;border-radius:4px;background:#e4f3ec;color:#005f56;font-size:12px;font-weight:600}
img.summary-img{width:100%;display:block;border-radius:8px;height:auto}
details summary{cursor:pointer;font-weight:650;color:#0e3936;font-size:14px}
.muted{color:#5c746c;font-size:12px}
@media(max-width:780px){.qa-grid{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}}
</style>
</head>
<body>
<header id="page-header">
  <div class="bound">
    <h1>小型人工智能基础问答系统 · 交互式演示</h1>
    <p>学号：2680201200819　姓名：刘晟　|　字典知识库 + 关键词去重集合 + 倒排索引剪枝匹配 + 会话历史管理</p>
  </div>
</header>
<main>
  <!-- 问答交互区 -->
  <section class="card" id="sec-qa">
    <h2><span class="badge">核心交互</span>关键词集合匹配问答与提问历史</h2>
    <div class="metrics" id="qa-metrics"></div>
    <div class="row">
      <span class="muted">快捷体验：</span>
      <button class="chip" data-q="如何区分无监督学习？">无监督学习（长词防误判）</button>
      <button class="chip" data-q="Python在人工智能中有什么作用？">Python 的作用</button>
      <button class="chip" data-q="机器学习和深度学习有什么区别？">机器学习 vs 深度学习</button>
      <button class="chip" data-q="准确率准确率怎么计算？">重复词去重</button>
      <button class="chip" data-q="明天天气怎么样？">未命中测试</button>
    </div>
    <div class="qa-grid">
      <div>
        <div id="chat" aria-live="polite"></div>
        <form id="ask-form" class="row">
          <input id="q-input" class="stretch" placeholder="请输入人工智能基础问题，输入“退出”结束会话…" aria-label="输入问题" required>
          <button type="submit" class="primary" id="btn-send">发送提问</button>
          <button type="button" id="btn-exit">退出会话</button>
          <button type="button" id="btn-new">新会话</button>
        </form>
      </div>
      <div class="hist-box">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong style="color:#005f56;font-size:14px">用户提问历史列表</strong>
          <span id="hist-badge" class="cat-badge">0 条</span>
        </div>
        <div class="muted" style="margin-top:4px">所有有效提问按顺序存入列表；输入“退出”后锁定会话并保留记录。</div>
        <ol id="hist-list" class="hist-list"></ol>
      </div>
    </div>
  </section>

  <!-- 知识库与倒排索引区 -->
  <section class="card" id="sec-kb">
    <h2><span class="badge">知识库结构</span>分类问答词典与去重关键词索引</h2>
    <div class="row" id="cat-tabs"></div>
    <table>
      <thead><tr><th style="width:66px">分类</th><th style="width:210px">知识库问题（字典键）</th><th>标准答案（字典值）</th><th style="width:175px">核心关键词集合</th></tr></thead>
      <tbody id="kb-tbody"></tbody>
    </table>
    <details style="margin-top:12px">
      <summary>展开去重核心关键词总集合（<span id="vocab-cnt"></span> 个）与倒排索引</summary>
      <div class="vocab-wrap" id="vocab-pills"></div>
      <table>
        <thead><tr><th style="width:140px">关键词</th><th>关联候选问题（倒排索引优化检索）</th></tr></thead>
        <tbody id="idx-tbody"></tbody>
      </table>
    </details>
  </section>

  <!-- 运行摘要区 -->
  <section class="card" id="sec-summary">
    <h2>运行记录与核心源码</h2>
    <img class="summary-img" alt="本次运行结果" src="results/result.svg">
    <details style="margin-top:10px">
      <summary>展开核心匹配函数源码（results/source.svg）</summary>
      <img class="summary-img" src="results/source.svg" alt="核心代码" style="margin-top:8px">
    </details>
  </section>
</main>

<script id="data" type="application/json">DATA_HERE</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const D = JSON.parse($('data').textContent);
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');

// 构建前端倒排索引（关键词 → 知识库下标列表）
const invIndex = {};
const tagSets = D.bank.map((row, idx) => {
  const kws = row[3].split(' ');
  kws.forEach(w => { (invIndex[w] ||= []).push(idx); });
  return new Set(kws);
});
const vocab = D.vocabulary;
const categories = ['全部', ...new Set(D.bank.map(r => r[0]))];
let historyList = [];
let active = true;

function extractKeywords(text) {
  const lower = text.toLowerCase();
  const found = vocab.filter(w => lower.includes(w.toLowerCase()));
  return found.filter(w => {
    let rest = lower;
    for (const larger of [...found].sort((a, b) => b.length - a.length)) {
      if (larger.length > w.length && larger.toLowerCase().includes(w.toLowerCase())) {
        rest = rest.replaceAll(larger.toLowerCase(), '');
      }
    }
    return rest.includes(w.toLowerCase());
  });
}

function matchQuestion(text) {
  const hits = extractKeywords(text);
  if (!hits.length) {
    return { reply: D.absent, matchedQ: null, hits: [], score: 0, checked: 0, total: D.bank.length };
  }
  const candSet = new Set();
  hits.forEach(w => (invIndex[w] || []).forEach(i => candSet.add(i)));
  const candidates = [...candSet].sort((a, b) => a - b);
  let bestScore = 0, bestIdx = -1;
  for (const idx of candidates) {
    const overlap = hits.filter(w => tagSets[idx].has(w)).length;
    if (overlap > bestScore) { bestScore = overlap; bestIdx = idx; }
  }
  return {
    reply: bestIdx >= 0 ? D.bank[bestIdx][2] : D.absent,
    matchedQ: bestIdx >= 0 ? D.bank[bestIdx][1] : null,
    hits,
    score: bestScore,
    checked: candidates.length,
    total: D.bank.length,
  };
}

function renderMetrics() {
  const items = [
    ['知识库规模', `${D.bank.length} 组`],
    ['主题分类数', `${categories.length - 1} 类`],
    ['去重关键词集合', `${vocab.length} 个`],
    ['当前提问记录', `${historyList.length} 条`],
  ];
  $('qa-metrics').innerHTML = items.map(([k, v]) =>
    `<div class="metric"><div class="k">${k}</div><div class="v">${v}</div></div>`
  ).join('');
  $('hist-badge').textContent = `${historyList.length} 条`;
  $('hist-list').innerHTML = historyList.length
    ? historyList.map(q => `<li>${esc(q)}</li>`).join('')
    : '<li class="muted" style="list-style:none;margin-left:-16px">暂无提问记录</li>';
}

function appendMsg(q, res, isExit = false) {
  const cls = isExit ? 'msg exit' : (res.score === 0 ? 'msg miss' : 'msg');
  const meta = isExit
    ? `<span>会话已终止，历史记录保留 ${historyList.length} 条提问。</span>`
    : `<span class="${res.score ? 'tag-hit' : 'tag-zero'}">命中词：${res.hits.length ? esc(res.hits.join('、')) : '无'}</span>`
      + `<span>交集得分：${res.score}</span>`
      + `<span>倒排候选：${res.checked} / ${res.total} 题</span>`
      + (res.matchedQ ? `<span>匹配问题：${esc(res.matchedQ)}</span>` : '');
  $('chat').insertAdjacentHTML('beforeend',
    `<div class="${cls}"><div class="q">问：${esc(q)}</div><div class="a">答：${esc(res.reply)}</div><div class="meta">${meta}</div></div>`
  );
  $('chat').scrollTop = $('chat').scrollHeight;
}

function submitQuestion(raw) {
  const q = raw.trim();
  if (!q || !active) return;
  if (q === '退出') {
    active = false;
    $('btn-send').disabled = $('q-input').disabled = $('btn-exit').disabled = true;
    appendMsg('退出', { reply: '会话已结束，历史提问记录已保留。' }, true);
  } else {
    historyList.push(q);
    appendMsg(q, matchQuestion(q), false);
  }
  $('q-input').value = '';
  renderMetrics();
}

function startNewSession(withDemo = false) {
  historyList = [];
  active = true;
  $('chat').innerHTML = '';
  $('btn-send').disabled = $('q-input').disabled = $('btn-exit').disabled = false;
  $('q-input').value = '';
  if (withDemo) {
    D.demo.forEach(item => submitQuestion(item.question));
  } else {
    renderMetrics();
  }
}

$('ask-form').onsubmit = e => { e.preventDefault(); submitQuestion($('q-input').value); };
$('btn-exit').onclick = () => submitQuestion('退出');
$('btn-new').onclick = () => startNewSession(false);
document.querySelectorAll('.chip[data-q]').forEach(btn => {
  btn.onclick = () => submitQuestion(btn.dataset.q);
});

// 知识库分类筛选与倒排索引展示
let activeCat = '全部';
function renderKB() {
  $('cat-tabs').innerHTML = categories.map(c =>
    `<button type="button" class="chip ${c === activeCat ? 'active' : ''}" data-cat="${c}">${c}</button>`
  ).join('');
  document.querySelectorAll('#cat-tabs button').forEach(btn => {
    btn.onclick = () => { activeCat = btn.dataset.cat; renderKB(); };
  });
  const rows = activeCat === '全部' ? D.bank : D.bank.filter(r => r[0] === activeCat);
  $('kb-tbody').innerHTML = rows.map(r =>
    `<tr><td><span class="cat-badge">${esc(r[0])}</span></td><td><strong>${esc(r[1])}</strong></td><td>${esc(r[2])}</td><td>${esc(r[3])}</td></tr>`
  ).join('');
}
$('vocab-cnt').textContent = vocab.length;
$('vocab-pills').innerHTML = vocab.map(w => `<span class="kw-pill">${esc(w)}</span>`).join('');
$('idx-tbody').innerHTML = Object.entries(D.index).map(([w, qs]) =>
  `<tr><td><strong>${esc(w)}</strong></td><td>${esc(qs.join('、'))}</td></tr>`
).join('');

renderKB();
startNewSession(true);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    run()
