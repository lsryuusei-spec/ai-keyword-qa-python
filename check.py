"""用 python3 check.py 执行回归测试。"""
import csv
import math
import tempfile
from pathlib import Path
import main as p

root = Path(__file__).resolve().parent/"data"
passed = todo = failed = 0

def read(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def test(label, fn, expect):
    global passed, todo, failed
    try:
        got = fn()
        if callable(expect):
            ok = expect(got)
        else:
            ok = got == expect
        if not ok:
            message = expect.__doc__ if callable(expect) else short(expect)
            raise ValueError(f"期望 {message}，实际 {short(got)}")
    except NotImplementedError as e:
        todo += 1
        print("· 待写", label, "—", e)
    except Exception as e:
        failed += 1
        print("× 检查", label, type(e).__name__, e)
    else:
        passed += 1
        print("✓ 通过", label)

def short(obj):
    s = str(obj)
    return s if len(s) < 140 else s[:123] + " … " + s[-12:]

def summary():
    print(f"\n样例通过 {passed} 项，待写 {todo} 项，需排错 {failed} 项。")
    print("所有检查均在本地运行。")
    return 1 if failed else (2 if todo else 0)

def valid(result):
    """15 至 20 组非空问答、逐题集合、去重总词表和非空分类索引"""
    qa, tags, vocabulary, index = result
    return (15 <= len(qa) <= 20 and all(k.strip() and v.strip() for k,v in qa.items())
            and set(qa) == set(tags) and all(isinstance(v,set) and v for v in tags.values())
            and isinstance(vocabulary,set) and vocabulary == set.union(*tags.values())
            and isinstance(index,dict) and bool(index))

if __name__ == "__main__":
    print("关键词问答 · 小型词表和完整知识库")
    qa = {"甲":"解释训练","乙":"说明损失","丙":"解释测试"}
    words = {"甲":{"训练"},"乙":{"训练","损失"},"丙":{"测试集"}}
    absent = "抱歉，未找到相关答案，请尝试其他问题"
    test("连续中文与去重",lambda:p.extract("训练时什么是训练损失？",{"训练","损失","验证"}),{"训练","损失"})
    test("两词胜过一词",lambda:p.answer("训练训练训练损失",qa,words),"说明损失")
    test("并列策略",lambda:p.answer("如何训练",qa,words),"解释训练")
    test("零交集",lambda:p.answer("天气预报",qa,words),absent)
    test("退出与历史",lambda:p.session(["测试集","天气预报","退出","训练"],qa,words),(["测试集","天气预报"],["解释测试",absent]))
    test("开始即退出",lambda:p.session(["退出"],qa,words),([],[]))
    test("完整知识库",p.build,valid)
    raise SystemExit(summary())
