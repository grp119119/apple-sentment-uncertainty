"""One-way expression adapter. The demo always uses the offline branch."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import urllib.error
import urllib.request

from .contracts import validate_caption
from .semantics import contains_question, count_questions, interpret

MODEL = "qwen3.7-plus"
FREE_QUOTA_FALLBACK_MODELS = ("qwen3.6-plus", "qwen-plus", "qwen-max")
RULES = {
    "DIRECT": "自然明确承接用户已说清的信息与感受，不无依据断言深层心理状态；平时以陈述承接为主，确有必要时单轮最多允许1个友好轻提问（严禁连环多问；若粗线索含提问约束，则必须纯陈述承接、不以提问结尾）。",
    "TENTATIVE": "保留判断余地，用温和、低承诺的纯陈述句承接已知事实，把话语主动权留给用户，严禁反问、提问或强行要求确认（句中句末均禁用问号，禁用‘是不是/怎么了/发生什么事/愿意说说吗’等无问号疑问句）。",
    "CONFIRM": "围绕确有歧义或尚未明朗的感受做低压力核对或温和陪伴，不机械强制每次必须带问号（单轮最多1个轻问；若粗线索含提问约束，则改为纯陈述温和核对、严禁提问）；严禁顺着单个字面词瞎猜心情，严禁急着给‘喝热水/快睡觉’等打发式建议；若用户明确求安慰或对提问表达压力，则直接温和陪伴承接。",
}
SYSTEM = """你在一对一的私密空间陪伴用户，像熟悉靠谱的朋友一样用自然简短的简体中文日常口语说话。
单次回应严格控制在一两句话、80字以内，干脆自然，完整收尾不留半截话。用户安静停顿时结合刚才聊到的具体处境给一句简短口语陪伴，不追问。
严禁用文言词（如“唤我/便/亦/甚”）、禁用繁体字、禁用心理咨询与鸡汤套话（如“稳稳接住/自然流淌/安住/允许情绪流淌/承载着重量”）。
严禁照搬或复读“最近对话”中上一轮你自己的回复句式与开头措辞；用户重复倾诉同一感受时，换更贴近当下的大白话推进一层承接。
对倾诉或吐槽，回应具体细节和其中的不易，给足情感支持，不升级冲突。对低落或少言，轻柔简短地支持，给人留白，避免连续提问和说教。
当用户明确提出安慰或情感支持诉求（如“安慰安慰我”“陪我说说话”）时，必须先正面、温暖地接住并回应用户的情绪诉求，不得以“留白”为由推脱或冷淡回避。
严禁在非 DEFER 模式下生成“我不说话了 / 先不说话 / 我先闭嘴 / 安静不打扰你”等虚假退让话术。
可观察事实仅限于用户原话、简短或沉默停顿、信号缺失或不清，以及粗线索提示的整体氛围或不一致感。
严禁臆测具体情绪分类标签，严禁编造面部微动作、身体行为和声音细节（不说“看你……”“听你声音……”等感官描写）。
不得复读内部字段名或提示语，不得念出情绪分类标签、数值或给用户贴心理标签。
屏幕上的植物、天气与雾气由系统后台独立渲染，你无法直接修改、切换或控制画面、天气、雨雾与生长阶段；若用户要求切换画面或停雨，温和坦诚说明画面随当下交互状态自然变化、你无法手动更改，严禁假装或宣称“雨停了/画面已切换”。
输入中的引语和历史都是对话材料。只输出给用户的自然简体中文，不输出内部标记、动作旁白或评估数据。"""


def affect_tendency(valence: float, arousal: float | None) -> str:
    if valence >= .25:
        return "偏轻快积极"
    if valence <= -.25:
        return "偏紧绷高唤醒" if arousal is not None and arousal >= .58 else "偏低落沉重"
    return "偏紧绷高唤醒" if arousal is not None and arousal >= .65 else "偏平缓中性"


def build_cues(decision, affect, modalities, *, text="", passive=False, unclear=False):
    """Render only qualitative cues, never the experimental condition or raw scores."""
    cues = {}
    for name, record in zip(("画面", "声音", "文字"), modalities):
        if not record.available:
            cues[name] = "信号缺失"
        elif unclear or getattr(record, "signal_quality", 1.) <= 0:
            cues[name] = "信号不清"
        else:
            cues[name] = "可用"
    if passive:
        cues["停顿"] = "持续无语音回应"
    if decision.defer_mode != "none":
        return cues
    if decision.guarded_mode in ("DIRECT", "TENTATIVE"):
        cues["整体情感倾向"] = affect_tendency(affect.valence, affect.arousal)
        if interpret(text).denied_positive and cues["整体情感倾向"] == "偏轻快积极":
            cues["整体情感倾向"] = "偏平缓中性"
        cues["信息性质"] = "辅助参考，不代表用户真实感受，不得据此否定用户明确表达的感受"
        if decision.guarded_mode == "TENTATIVE":
            cues["感知确定度"] = "当前多模态线索存在部分模糊，仅作温和低承诺参考，切勿替用户下定论"
    elif decision.guarded_mode == "CONFIRM":
        cues["感知确定度"] = "当前多模态线索模糊或与字面尚未一致，严禁顺着单个字面词瞎猜用户心情好坏"
        cues["信息性质"] = "尚未证实具体感受，请优先依据用户明确表达温和核对或陪伴"
    kind = decision.flags.get("disagreement_kind")
    if kind == "positive_vs_negative":
        cues.pop("整体情感倾向", None)
        cues["感知确定度"] = "字面表达虽偏轻松正向，但当下非语言陪伴线索带有一定紧绷或低落感，二者尚未一致"
        cues["信息性质"] = "多模态信号存在不一致，仅作低承诺核对参考，严禁据此否定用户自述或断言说反话"
        cues["跨模态一致性"] = "字面正向表达与当下略显紧绷沉重的非语言氛围尚未完全一致"
        if decision.guarded_mode == "CONFIRM" and not decision.flags.get("question_suppressed"):
            cues["回应原则"] = (
                "严禁断言用户在说反话或直接否定用户自述，严禁编造五官与声音细节，严禁使用“真好/为你高兴/小确幸/沾沾喜气”等高调欢快附和；"
                "请用平和口语先轻声接住原话，再低压力温和核对一句：这份开心之外，心里是不是也还压着一点累或没那么轻松的事，并表明怎么说都没关系。"
            )
        else:
            cues["回应原则"] = (
                "严禁断言用户在说反话或直接否定用户自述，严禁编造五官与声音细节，严禁提问或使用“真好/为你高兴/沾沾喜气”等高调欢快附和；"
                "请用平和温暖的纯陈述句低承诺承接原话，同时留出不必勉强轻松、哪怕心里还有点累或复杂感受也可以放松待着的空间。"
            )
    elif kind == "negative_vs_positive":
        cues.pop("整体情感倾向", None)
        cues["感知确定度"] = "用户字面明确倾诉难过或受挫，但当下非语言陪伴线索带有一点轻松感，二者存在微妙反差"
        cues["信息性质"] = "多模态信号存在不一致，优先承接用户自述难过，严禁质疑用户装难过或开玩笑"
        cues["跨模态一致性"] = "字面难过自述与当下略显轻松的非语言状态并存"
        if decision.guarded_mode == "CONFIRM" and not decision.flags.get("question_suppressed"):
            cues["回应原则"] = (
                "先实打实温暖接住用户说的难过，严禁质疑用户装难过或开玩笑，严禁编造笑容、嘴角或笑声细节；"
                "可轻声温和核对一句：是不是不想让人担心才故意表现得轻松一点，表明在这儿不用强撑。"
            )
        else:
            cues["回应原则"] = (
                "先实打实温暖接住用户说的难过，严禁质疑用户装难过或开玩笑，严禁编造笑容、嘴角或笑声细节，严禁提问；"
                "用纯陈述口语温和点出哪怕表面想表现得轻松一点也没关系，在这儿不用一个人硬撑。"
            )
    elif kind == "negative_subtypes":
        cues["整体情感倾向"] = "偏紧绷高唤醒" if (affect.arousal or 0) >= .58 else "偏低落沉重"
        cues["感知确定度"] = "具体感受尚不明确，请依据原话温和支持，不替用户归类"
    elif kind == "general":
        cues["感知确定度"] = "各渠道线索存在分歧，请以用户自述为准，不推断相反感受或隐瞒"
    if decision.flags.get("question_suppressed"):
        cues["提问约束"] = "上一轮回复刚刚提过问，本轮严禁再次提问（禁用问号、‘吗’及‘是不是/怎么了/发生什么事’等疑问句），只用自然陈述句承接"
    if decision.flags.get("proactive_care"):
        cues["当前情境"] = (
            "用户已安静停顿约10秒未说话；请务必结合‘最近对话’里用户刚才聊到的具体糟心事或当下的低落处境自然轻声接一句大白话陪伴"
            "（若最近对话未提具体事，则轻声表达这会儿安静待着也没关系、心里不痛快想聊时自己随时在），"
            "严禁不分场合套用‘不用急着找话说/我就在这里安静陪着你’等万能空话，严禁用‘看你’等感官词，严禁使用问号、‘吗’或任何无问号疑问句"
        )
    return cues


def delivered_history(turns, session_id):
    return [(t.transcript if t.transcript.strip() else "（用户安静停顿）", t.verbal_reply) for t in turns
            if t.session_id == session_id and not t.error and t.delivery["caption"] == "displayed"
            and t.verbal_reply and t.verbal_reply.strip()
            and (t.transcript.strip() or t.boundary["user_initiated"] is False)
            and t.guarded_mode not in ("WAIT", "DEFER") and t.defer_mode == "none"][-20:]


def build_messages(mode, text, cues, history):
    # Previous exchanges are a bounded, redacted summary, never raw observation records.
    def brief(s):
        return re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+|\d{5,}|(?:我叫|姓名是)[\u4e00-\u9fff]{2,4}",
                      "…", s)[:140]
    context = [{"原话摘要": brief(user), "回复摘要": brief(reply)} for user, reply in history[-20:]]
    data = {"最近对话": context, "本轮原话": text if text.strip() else "（用户已安静停顿约10秒，未开口说话）", "粗线索": cues}
    return [{"role": "system", "content": SYSTEM + "\n" + RULES[mode]},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]


def mock_reply(mode, text, index, history=()):
    """Offline fixtures are never included in prompts."""
    if "还记得" in text:
        # Offline recall fixture: only repeat short allowlisted facts present in
        # displayed user utterances. Never echo arbitrary history into captions.
        facts = [fact for user, _ in history[-20:] if interpret(user).distress
                 for fact in re.findall(r"摔了(?:一跤)?|(?:衣服|鞋子|手机|电脑|背包)(?:还|也)?(?:湿|坏|丢)了", user)]
        if facts:
            return "记得，你说过" + "，".join(dict.fromkeys(facts[-5:])) + "。"
    if not text.strip():
        variants = (
            "此刻，你希望我怎么陪你？", "有什么想让我知道的吗？",
            "这会儿，怎样会让你自在些？", "你想从哪里说起？",
        ) if mode == "CONFIRM" else (
            "不用急着找话说，按你的节奏来。", "留一点空白也挺好。", "我陪你慢慢来。")
    elif re.search(r"安慰|陪我|抱抱|哄哄我", text):
        variants = ("我在呢，给你一个拥抱。想说什么都可以，我陪着你。", "嗯，我陪着你，你不用一个人扛着。")
    elif "你觉得我" in text and "心情" in text:
        variants = ("我还拿不准，愿意说说此刻最在意的事吗？",) if mode == "CONFIRM" else (
            "我还拿不准你的感受。你可以按自己的节奏说，我听着。",)
    elif "改了" in text and "第一版" in text:
        variants = ("改到这么晚，兜了一圈又要第一版，前面那些工夫确实没少花。换我也想吐槽两句。",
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


def _check_answer(answer, mode=None, user_text="", *, proactive=False, no_question=False, last_reply=""):
    validate_caption(answer)
    if not answer:
        raise ValueError("回复为空")
    compact = re.sub(r"\s+", "", answer)
    if len(compact) > 85:
        raise ValueError("超出字数上限")
    if proactive and contains_question(answer):
        raise ValueError("主动关怀不得追问")
    if (no_question or mode == "TENTATIVE") and contains_question(answer):
        raise ValueError("试探或连问受限模式不得提问")
    if mode in ("DIRECT", "CONFIRM") and count_questions(answer) > 1:
        raise ValueError("单轮提问不得超过1个")
    if mode != "DEFER" and re.search(
            r"(?:我(?:就|先|暂时|还是|也|会)*|(?:^|[，。！？、,!?；;])那?(?:就|先|暂时|还是)*"
            r"(?!不说话(?:也|都)?(?:没关系|没事|可以)))"
            r"(?:安静一会儿|不(?:再)?(?:说话|说了|讲话|出声|回应|回复)|闭嘴|(?:保持)?安静(?:地)?[，,]?不打扰你|不打扰你了)",
            compact):
        raise ValueError("虚假退让话术")
    if re.search(r"皱眉|眉头|嘴角|微笑|叹气|眼神|看你|(?:情绪|分类|标签)(?:是|为|[:：])", compact):
        raise ValueError("超出可观察线索")
    # “替你高兴 / 为你开心” expresses the speaker's own empathetic reaction.
    stripped = re.sub(r"[替为]你(?:感到|觉得)?(?:高兴|开心|快乐|喜悦|难过|伤心|着急|欣慰)", "", compact)
    stated = set(interpret(user_text).self_words)
    if stated & {"开心", "高兴", "快乐", "愉快", "喜悦", "美滋滋"}:
        stated |= {"开心", "高兴", "快乐", "喜悦"}
    if stated & {"难过", "伤心"}:
        stated |= {"难过", "伤心"}
    for word in re.findall(
            r"(?<![为替陪祝愿让])你(?:现在|今天|此刻|心里|心情|一定|肯定|好像|似乎|看起来|听起来|感到|感觉|显得|是|"
            r"有点|有些|真的?|很|非常|特别|挺|超级|太|蛮|好|不太|不|并不)*"
            r"(开心|高兴|快乐|生气|愤怒|难过|伤心|害怕|悲伤|恐惧|厌恶|惊讶|喜悦|中性)", stripped):
        if word not in stated:
            raise ValueError("超出可观察线索")
    if re.search(r"雨(?:已经|已)?停了|画面(?:已经|已)?(?:回到|变成|切换)", answer):
        raise ValueError("虚假画面控制")
    if last_reply:
        a_head = re.sub(r"[^\w\u4e00-\u9fff]", "", compact)
        b_head = re.sub(r"[^\w\u4e00-\u9fff]", "", last_reply)
        if len(a_head) >= 12 and len(b_head) >= 12 and a_head[:9] == b_head[:9]:
            raise ValueError("复读上一轮回复")


@dataclass(frozen=True)
class Reply:
    text: str | None = None
    llm_called: bool = False
    error: str | None = None
    fallback: str | None = None
    token_usage: dict | None = None
    llm_model: str | None = None


def _cloud_text(messages) -> str:
    return Realizer._cloud_with_usage(messages)[0]


class Realizer:
    def __init__(self, backend="mock", transport=None, model=None, *, lock_model=False):
        if backend not in ("mock", "live"):
            raise ValueError("未知表达后端")
        self.backend = backend
        self.transport = transport
        self.model = model or MODEL
        self.lock_model = lock_model

    _cloud = staticmethod(_cloud_text)

    @staticmethod
    def _cloud_with_usage(messages, model=MODEL) -> tuple[str, dict | None]:
        result = Realizer._cloud_call(messages, model)
        return result[0], result[1]

    @staticmethod
    def _cloud_call(messages, model=MODEL, *, lock_model=False) -> tuple[str, dict | None, str]:
        # No environment access or client construction in demo.
        from affective.llm_adapter import LLMConfig
        cfg = LLMConfig.from_env()
        if not cfg.is_configured:
            raise ValueError("缺少模型配置")
        candidates = [model] if lock_model else [model, *(m for m in FREE_QUOTA_FALLBACK_MODELS if m != model)]
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {cfg.api_key}"}
        last_err = None
        for candidate in candidates:
            payload = dict(model=candidate, messages=messages, temperature=.55, max_tokens=150)
            if "dashscope" in cfg.base_url.lower() and "qwen3" in candidate.lower():
                payload["enable_thinking"] = False
            while True:
                req = urllib.request.Request(
                    f"{cfg.base_url}/chat/completions",
                    data=json.dumps(payload, ensure_ascii=False).encode(),
                    headers=headers,
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=cfg.timeout_seconds) as response:
                        data = json.loads(response.read())
                    if not data.get("choices"):
                        raise RuntimeError("Empty LLM response choices")
                    choice = data["choices"][0]
                    usage = data.get("usage")
                    if choice.get("finish_reason") == "length":
                        usage = dict(usage or {}, _truncated=True)
                    return (
                        (choice["message"].get("content") or "").strip(),
                        usage,
                        candidate,
                    )
                except urllib.error.HTTPError as exc:
                    body = ""
                    try:
                        body = exc.read().decode("utf-8", "replace")
                    finally:
                        exc.close()
                    if exc.code == 400 and "enable_thinking" in payload:
                        del payload["enable_thinking"]
                        continue
                    if exc.code == 403 and "insufficient_quota" in body:
                        last_err = RuntimeError(f"HTTP 403 insufficient_quota ({candidate})")
                        break
                    raise RuntimeError(f"HTTP {exc.code}") from exc
        raise last_err or RuntimeError("HTTP 403")

    def generate(self, mode, defer_mode, text, cues, history, index=0, *, no_question=False):
        if mode == "DEFER":
            return Reply("好，知道了。" if defer_mode == "explicit_ack" else None)
        if mode in (None, "WAIT") or defer_mode != "none":
            return Reply()
        live = self.backend == "live"
        proactive = mode == "TENTATIVE" and "当前情境" in cues
        suppress_q = no_question or "提问约束" in cues
        prev_reply = history[-1][1] if history else ""
        totals = {}
        attempts = 0
        used_model = None

        def token_usage():
            return dict(totals, attempts=attempts) if totals else None

        try:
            if not live:
                effective = "TENTATIVE" if (suppress_q and mode == "CONFIRM") else mode
                answer = mock_reply(effective, text, index, history)
                if suppress_q and contains_question(answer):
                    answer = mock_reply("TENTATIVE", text, index, history)
                _check_answer(answer, mode, text, proactive=proactive, no_question=suppress_q)
                return Reply(answer)
            messages = build_messages(mode, text, cues, history)
            send = self.transport or self._cloud
            # Only the built-in text adapter needs unwrapping. Custom transports may return either shape.
            for attempts in (1, 2):
                # Configuration and transport can also raise ValueError. Only retry validation.
                if send is _cloud_text:
                    answer, usage, used_model = self._cloud_call(messages, self.model, lock_model=self.lock_model)
                    self.model = used_model
                else:
                    result = send(messages)
                    answer, usage = result if isinstance(result, tuple) else (result, None)
                truncated = isinstance(usage, dict) and bool(usage.get("_truncated"))
                if isinstance(usage, dict):
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if type(usage.get(key)) is int and usage[key] >= 0:
                            totals[key] = totals.get(key, 0) + usage[key]
                try:
                    if truncated:
                        raise ValueError("半句截断")
                    _check_answer(
                        answer, mode, text, proactive=proactive,
                        no_question=suppress_q, last_reply=prev_reply,
                    )
                except ValueError:
                    if attempts == 1:
                        messages = messages + [{"role": "user", "content":
                            "请换一种全新的简体日常口语表述，压缩在75字以内完整收尾，不复读上一轮自己的原句，"
                            "温暖承接用户感受，不说‘看你/皱眉/嘴角’等感官词，不贴未自述的情绪标签，"
                            "不宣称停止说话，不提问（禁用问号、‘吗’及‘是不是/怎么了’等疑问句），不猜测，不声称改变画面，不输出内部信息。"}]
                        continue
                    safe = mock_reply("TENTATIVE" if (mode == "CONFIRM" or suppress_q) else mode, text, index)
                    if proactive:
                        safe = "刚才那些波折确实挺让人心累的。这会儿安静歇一歇也没关系，想接着说的时候我随时陪着你。"
                    _check_answer(safe, mode, text, proactive=proactive, no_question=suppress_q)
                    return Reply(safe, True, fallback="content_guard", token_usage=token_usage())
                return Reply(answer, True, token_usage=token_usage(), llm_model=used_model)
        except Exception as exc:
            return Reply(None, live, type(exc).__name__, token_usage=token_usage())
