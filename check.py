"""小型人工智能基础问答系统 · 自动化单元测试套件。"""

import csv
from pathlib import Path
import main as p

ROOT = Path(__file__).resolve().parent
passed = 0
failed = 0


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def short(obj):
    text = str(obj)
    return text if len(text) < 120 else text[:95] + " … " + text[-15:]


def test(label, fn, expect):
    """执行单项断言并输出结果。"""
    global passed, failed
    try:
        got = fn()
        ok = expect(got) if callable(expect) else (got == expect)
        if not ok:
            msg = expect.__doc__ if callable(expect) else short(expect)
            raise ValueError(f"期望 {msg}，实际 {short(got)}")
    except Exception as exc:
        failed += 1
        print(f"× 失败  {label}: {type(exc).__name__} {exc}")
    else:
        passed += 1
        print(f"✓ 通过  {label}")


def valid_kb(result):
    """15 至 20 组非空问答、逐题关键词集合、去重总词表与倒排索引完全一致"""
    qa, tags, vocabulary, index = result
    all_indexed = {q for qs in index.values() for q in qs}
    return (
        15 <= len(qa) <= 20
        and all(k.strip() and v.strip() for k, v in qa.items())
        and set(qa) == set(tags)
        and all(isinstance(v, set) and v for v in tags.values())
        and isinstance(vocabulary, set)
        and vocabulary == set.union(*tags.values())
        and isinstance(index, dict)
        and set(index.keys()) == vocabulary
        and all_indexed == set(qa.keys())
    )


if __name__ == "__main__":
    full_qa, full_tags, full_vocab, full_index = p.build()
    print(f"单元测试 · 知识库 {len(full_qa)} 组问答，去重关键词 {len(full_vocab)} 个")

    # 1. 知识库与倒排索引构建
    test("知识库规模与三结构完整性", p.build, valid_kb)
    test("知识库包含 5 个主题分类", lambda: len(p.build_categories()), 5)
    test("知识库包含 Python 作用问题", lambda: any("Python" in q for q in full_qa), True)
    test("知识库包含机器学习与深度学习区别", lambda: any("深度学习" in q for q in full_qa), True)

    # 2. 关键词提取（中文连续文本、去重、大小写、长词覆盖）
    test("连续中文关键词提取与去重", lambda: p.extract("训练时什么是训练损失？", {"训练", "损失", "验证"}), {"训练", "损失"})
    test("长词覆盖：无监督学习不混入监督学习", lambda: p.extract("如何区分无监督学习？", full_vocab), {"无监督学习"})
    test("长词与短词同时独立出现均保留", lambda: p.extract("监督学习和无监督学习的区别", full_vocab), {"监督学习", "无监督学习", "区别"})
    test("英文关键词大小写不敏感（ai/ACCURACY）", lambda: p.extract("ai 的 ACCURACY 怎么算", full_vocab), {"AI", "accuracy"})
    test("重复词在集合中仅计一次", lambda: p.extract("准确率准确率准确率", full_vocab), {"准确率"})
    test("无关文本返回空集合", lambda: p.extract("今天午饭吃什么", full_vocab), set())

    # 3. 倒排索引剪枝与交集匹配
    mini_qa = {"甲": "解释训练", "乙": "说明损失", "丙": "解释测试"}
    mini_tags = {"甲": {"训练"}, "乙": {"训练", "损失"}, "丙": {"测试集"}}
    absent = "抱歉，未找到相关答案，请尝试其他问题"

    test("多词交集胜过重复单词", lambda: p.answer("训练训练训练损失", mini_qa, mini_tags), "说明损失")
    test("交集得分并列按录入顺序取首项", lambda: p.answer("如何训练", mini_qa, mini_tags), "解释训练")
    test("零交集返回固定未命中提示", lambda: p.answer("天气预报", mini_qa, mini_tags), absent)
    test(
        "倒排索引剪枝减少候选扫描量",
        lambda: p.match_detail("如何区分无监督学习？", full_qa, full_tags, full_index)["candidates_checked"] < len(full_qa),
        True,
    )
    test(
        "完整知识库命中 Python 作用",
        lambda: "PyTorch" in p.answer("Python在人工智能中有什么作用？", full_qa, full_tags, full_index),
        True,
    )
    test(
        "完整知识库命中深度学习区别",
        lambda: "神经网络" in p.answer("机器学习和深度学习有什么区别？", full_qa, full_tags, full_index),
        True,
    )
    test(
        "完整知识库命中无监督学习聚类",
        lambda: "聚类" in p.answer("如何区分无监督学习？", full_qa, full_tags, full_index),
        True,
    )
    test(
        "完整知识库零命中提示一致",
        lambda: p.answer("明天几点下雨？", full_qa, full_tags, full_index),
        absent,
    )

    # 4. 多轮会话、历史列表、退出与 QAEngine 封装
    test(
        "session 多轮提问与退出截断",
        lambda: p.session(["测试集", "天气预报", "退出", "训练"], mini_qa, mini_tags),
        (["测试集", "天气预报"], ["解释测试", absent]),
    )
    test("session 忽略空白输入行", lambda: p.session(["   ", "", "测试集", "退出"], mini_qa, mini_tags), (["测试集"], ["解释测试"]))
    test("session 开始即退出返回空历史", lambda: p.session(["退出"], mini_qa, mini_tags), ([], []))

    def check_engine_lifecycle():
        eng = p.QAEngine()
        r1 = eng.ask("什么是过拟合？")
        r2 = eng.ask("明天天气怎么样？")
        r_exit = eng.ask("退出")
        r_after = eng.ask("什么是分类？")
        ok_before_reset = (
            r1["score"] >= 1
            and r2["reply"] == absent
            and r_exit["exited"] is True
            and r_after is None
            and eng.history == ["什么是过拟合？", "明天天气怎么样？"]
            and eng.active is False
        )
        eng.reset()
        return ok_before_reset and eng.active is True and eng.history == []

    test("QAEngine 多轮对话、退出锁定与重置", check_engine_lifecycle, True)

    # 5. CSV 持久化产物一致性
    test("data/知识库.csv 记录数与 BANK 一致", lambda: len(read_csv(ROOT / "data" / "知识库.csv")), len(full_qa))
    test("results/关键词索引.csv 词条数与去重词表一致", lambda: len(read_csv(ROOT / "results" / "关键词索引.csv")), len(full_vocab))
    test("results/对话记录.csv 非空且字段完整", lambda: len(read_csv(ROOT / "results" / "对话记录.csv")) >= 4, True)

    print(f"\n总计通过 {passed} 项，失败 {failed} 项。")
    raise SystemExit(int(failed > 0))
