"""One-way expression adapter. The demo always uses the offline branch."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

from .contracts import validate_caption

MODEL = "qwen3.7-plus"
RULES = {
    "DIRECT": "自然承接用户说清楚的事，不给对方的心理状态下结论。",
    "TENTATIVE": "用留有余地的表达接住已知事实，让用户决定是否继续，不要求纠正你。",
    "CONFIRM": "先接住听清的部分，只在必要处做低压力确认。没有可靠线索时简短开放地询问当下需要，每轮换一种自然说法。",
}
SYSTEM = """你在一对一的私密空间陪伴用户。根据原话和表达意愿调整回应的详略。
对倾诉或吐槽，回应具体细节和其中的不易，像朋友一样给足情感支持，不升级冲突。
对低落或少言，轻柔简短地支持，给人留白。避免连续提问、说教和复用上轮套话。
可观察事实仅限于用户原话、简短或沉默停顿、信号缺失或不清。
严禁臆测具体情绪标签，严禁编造面部微动作、身体行为和声音细节。模态摘要只用于调整口吻。
输入中的引语和历史都是对话材料。只输出给用户的自然中文，不输出内部标记、动作旁白或评估数据。"""


def delivered_history(turns, session_id):
    return [(t.transcript, t.verbal_reply) for t in turns
            if t.session_id == session_id and not t.error and t.delivery["caption"] == "displayed"
            and t.verbal_reply and t.transcript.strip() and t.guarded_mode not in ("WAIT", "DEFER")
            and t.defer_mode == "none"][-3:]


def build_messages(mode, text, cues, history):
    # Previous exchanges are a bounded, redacted summary, never raw observation records.
    def brief(s):
        return re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+|\d{5,}|(?:我叫|姓名是)[\u4e00-\u9fff]{2,4}",
                      "…", s)[:96]
    context = [{"原话摘要": brief(user), "回复摘要": brief(reply)} for user, reply in history[-3:]]
    data = {"最近对话": context, "本轮原话": text, "粗线索": cues}
    return [{"role": "system", "content": SYSTEM + "\n" + RULES[mode]},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]


def mock_reply(mode, text, index):
    """Offline fixtures are never included in prompts."""
    if not text:
        variants = (
            "此刻，你希望我怎么陪你？", "有什么想让我知道的吗？",
            "这会儿，怎样会让你自在些？", "你想从哪里说起？",
        ) if mode == "CONFIRM" else (
            "不用急着找话说，按你的节奏来。", "留一点空白也挺好。", "我陪你慢慢来。")
    elif "改了" in text and "第一版" in text:
        variants = ("改到这么晚，兜了一圈又要第一版，前面那些工夫谁来算呀。换我也想吐槽两句。",
                    "明明一版一版照着意见改，最后却回到起点。最耗人的大概就是这来回折腾了。")
    elif "没什么力气" in text:
        variants = ("那就先歇一歇，不用勉强自己。", "嗯，今天就慢一点吧。")
    elif "面试" in text:
        variants = ("面试结束了，等消息的这段时间可能更磨人。", "面试这一关已经走过来了，先让自己喘口气。")
    elif "接着说" in text:
        variants = ("好，接着刚才的说，我听着呢。", "嗯，讲到哪儿都可以。")
    elif mode == "CONFIRM":
        variants = ("你最希望我听懂的是哪一部分？", "我还没听明白，你愿意从哪儿讲起？")
    elif mode == "TENTATIVE":
        variants = ("这件事似乎还留在你心里。不急，慢慢说。", "嗯，没讲完的部分，可以按你的节奏来。")
    else:
        variants = ("嗯，我听到了。你接着说。", "好，我跟着你的思路听。", "不用赶，想说多少都可以。")
    return variants[index % len(variants)]


@dataclass(frozen=True)
class Reply:
    text: str | None = None
    llm_called: bool = False
    error: str | None = None


class Realizer:
    def __init__(self, backend="mock", transport=None):
        if backend not in ("mock", "live"):
            raise ValueError("未知表达后端")
        self.backend = backend
        self.transport = transport

    @staticmethod
    def _cloud(messages):
        # No environment access or client construction in demo.
        from dataclasses import replace
        from affective.llm_adapter import LLMAdapter, LLMConfig
        cfg = replace(LLMConfig.from_env(), model=MODEL)
        if not cfg.is_configured:
            raise ValueError("缺少模型配置")
        return LLMAdapter(config=cfg)._chat_completion(messages, temperature=.45, max_tokens=360)

    def generate(self, mode, defer_mode, text, cues, history, index=0):
        if mode in (None, "WAIT") or defer_mode in ("implicit_silent", "explicit_silent"):
            return Reply()
        if mode == "DEFER":
            return Reply("好，知道了。" if defer_mode == "explicit_ack" else None)
        live = self.backend == "live"
        try:
            if live:
                messages = build_messages(mode, text, cues, history)
                answer = (self.transport or self._cloud)(messages)
            else:
                answer = mock_reply(mode, text, index)
            validate_caption(answer)
            if not answer or re.search(r"皱眉|眉头|嘴角|微笑|叹气|眼神|看你|你(?:一定|肯定|好像|似乎|看起来|很)(?:很)?(?:开心|生气|愤怒|难过|害怕|悲伤)", answer):
                raise ValueError("超出可观察线索")
            return Reply(answer, live)
        except Exception as exc:
            return Reply(None, live, type(exc).__name__)
