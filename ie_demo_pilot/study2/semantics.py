"""Study 2 text-only interpretation. Never rewrite a sensor distribution."""
from dataclasses import dataclass
import re

_POSITIVE = "开心|高兴|快乐|愉快|喜悦|舒服|轻松|满意|幸福|美滋滋|好"
_DISTRESS = ("难过|伤心|烦躁|崩溃|委屈|心累|好累|太累|很累|疲惫|低落|受挫|倒霉|摔了|坏了|糟心|"
             "焦虑|没底|无助|受不了|难受|郁闷|压力大|无语|悲伤|生气|愤怒|害怕|恐惧|厌恶|失落")
_EMOTION = re.compile(rf"(?P<negative>{_DISTRESS})|(?P<positive>{_POSITIVE})|惊讶|中性")
_OTHER = "他|她|室友|朋友|老板|导师|同事|同学|别人|家人|妈妈|爸爸|弟弟|妹妹|哥哥|姐姐"
_SUBJECT = re.compile(rf"我|你|{_OTHER}")
_REPORTED = re.compile(rf"(?:{_OTHER})(?:跟我|对我|刚才|今天|昨天)*(?:告诉我|说|讲|觉得|认为)")
_NEGATOR = r"(?:不|没(?:有)?|并非)(?:怎么|太|算|是|觉得|感到|感觉|认为|见得|显得|有多|那么|很|特别|超级|真|挺|好|非常|的)*"
_NEGATED = re.compile(_NEGATOR + "$")
_DOUBLE = re.compile(r"(?:不是|并非|没(?:有)?说)" + _NEGATOR + "$")
_QUESTION = re.compile(r"哪[里儿]?有|哪来|怎么可能|怎么会|难道|谁(?:说|跟你说|觉得)")
_MILD_REFUSAL = re.compile(
    r"(?:不用|别|不要|不必|不需要|不想让)你?再?(?:管我(?!的|妈|爸|家|弟|妹|哥|姐|朋友|同学)|理我|操心|问我|"
    r"安慰(?:安慰)?我|陪陪?我|抱抱我|哄哄我)|让我(?:自己)?一个人(?:待|静)"
)
_COMPANION_ASK = re.compile(r"安慰(?:安慰)?我|陪(?:陪)?我|抱抱我|哄哄我|别走|跟我说说话")
_SETTLED = re.compile(
    r"(?:好受|好过|舒服|轻松|缓过来|好)(?:多|一些|一点|不少)了|谢谢你(?:陪|安慰|听)|我(?:先)?(?:自己)?缓(?:一缓|一下)"
)
_INDIRECT_CLAUSE = re.compile(
    r"(?:不知道|不清楚|不明白|不了解|不管|无论|不论|别管|不用管|不必说|不用说)"
    r"[^，。！!？?、；;\n]{0,6}"
    r"(?:是不是|好不好|行不行|对不对|愿不愿意|能不能|可不可以|要不要|"
    r"发生(?:了)?什么(?:事)?|出了什么事|遇到(?:了)?什么(?:事)?|怎么回事|为什么)"
)
_UNMARKED_Q = re.compile(
    r"吗(?:[。！!，,、；;\s]|$)|"
    r"(?:是不是|好不好|行不行|对不对|愿不愿意|能不能|可不可以|要不要)|"
    r"怎么了(?:[呀啊呢嘛。！!，,\s]|$)|"
    r"(?:发生(?:了)?什么|出了什么事|遇到(?:了)?什么(?:事)?|怎么回事|为什么(?:不|会|这么|那么))|"
    r"哪(?:一件|件事|一部分|儿|里)(?:最)?让你"
)


def has_unmarked_question(text: str) -> bool:
    if not text:
        return False
    compact = re.sub(r"\s+", "", text)
    # Polite invitations still ask for an answer, even after “不知道”.
    if re.search(r"你(?:还|现在)?(?:愿不愿意|能不能|可不可以|要不要)(?:跟我|和我)?(?:说|聊|讲|谈)", compact):
        return True
    compact = _INDIRECT_CLAUSE.sub("", compact)
    return bool(_UNMARKED_Q.search(compact))


def contains_question(text: str | None) -> bool:
    return bool(text and (re.search(r"[?？]", text) or has_unmarked_question(text)))


def count_questions(text: str | None) -> int:
    if not text:
        return 0
    # Count each clause once, including clauses with both 吗 and a question mark.
    return sum(
        bool(mark) or has_unmarked_question(clause)
        for clause, mark in re.findall(r"([^。！!？?，,；;\n]*)([?？]?)", text)
        if clause or mark
    )


@dataclass(frozen=True)
class Semantics:
    direction: str
    self_words: frozenset[str]
    denied_positive: bool
    distress: bool
    mild_refusal: bool = False
    companion_request: bool = False
    settled: bool = False


def interpret(text: str) -> Semantics:
    raw = re.sub(r"[ \t]", "", text or "")
    words = set()
    denied = distress = positive = False
    # Keep a quoted first person with its reporting clause.
    cleaned = re.sub(r"(说|讲|告诉我)[，,:：][“「]?", r"\1", raw)
    requests = [clause for clause in re.split(r"[，。？！,.!?、；;]+", cleaned)
                if not _REPORTED.search(clause) and not re.search(r"没(?:有)?说|不是(?:说|让)", clause)]
    mild_refusal = any(_MILD_REFUSAL.search(clause) for clause in requests)
    thanked = bool(re.search(r"谢谢|多谢|感谢", raw))
    companion_req = (not mild_refusal and not thanked
                     and any(_COMPANION_ASK.search(clause) for clause in requests))
    for clause in re.split(r"[，。？！,.!?、；;：:\n]+", re.sub(r"[ \t]", "", cleaned)):
        for match in _EMOTION.finditer(clause):
            word = match.group()
            prefix = clause[:match.start()]
            if word == "好" and re.match(r"[看吃听玩用多少像]", clause[match.end():]):
                continue
            # “好” is also an intensifier, greeting and part of many unrelated words.
            if word == "好" and (not prefix.endswith(("心情", "状态", "感觉", "特别", "很", "挺", "真", "太"))
                               and not _NEGATED.search(prefix)):
                continue
            if _QUESTION.search(prefix):
                denied |= bool(match["positive"])
                continue
            subjects = _SUBJECT.findall(prefix)
            if (subjects and subjects[-1] != "我") or prefix.startswith(("如果", "假如", "要是")):
                continue
            if _REPORTED.search(re.split("但是|不过|可是", prefix)[-1]):
                continue
            if _NEGATED.search(prefix) and not _DOUBLE.search(prefix):
                denied |= bool(match["positive"])
                continue
            if clause.endswith("吗") or re.search("是不是|有没有|希望|想要", prefix):
                continue
            if re.search(r"没(?:有)?说(?:我)?(?:很|特别|挺)?$", prefix):
                continue
            words.add(word)
            positive |= bool(match["positive"])
            distress |= bool(match["negative"])
    settled = not distress and not denied and any(
        _SETTLED.search(clause) and not re.search(_OTHER, clause) for clause in requests
    )
    direction = "negative" if distress or (denied and not positive) else "positive" if positive else "neutral"
    return Semantics(
        direction,
        frozenset(words),
        denied and not positive,
        distress,
        mild_refusal=mild_refusal,
        companion_request=companion_req,
        settled=settled,
    )
