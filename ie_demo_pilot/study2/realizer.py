"""One-way expression adapter. The demo always uses the offline branch."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import urllib.error
import urllib.request

from .contracts import validate_caption

MODEL = "qwen3.7-plus"
RULES = {
    "DIRECT": "自然明确承接用户已说清的信息与感受，不无依据断言深层心理状态，不以提问结尾。",
    "TENTATIVE": "保留判断余地，用温和、低承诺的陈述句承接已知事实，把话语主动权留给用户，严禁反问、提问或强行要求确认（句末不使用问号）。",
    "CONFIRM": "围绕确有歧义或尚未明朗的感受做低压力核对或温和陪伴，不机械强制每次必须带问号；严禁顺着单个字面词瞎猜用户心情好坏，严禁在信息未明时急着给“喝热水/快睡觉”等打发式行动建议；若用户明确求安慰或对提问表达压力，则直接温和陪伴承接。",
}
SYSTEM = """你在一对一的私密空间陪伴用户。根据原话和表达意愿调整回应的详略。
对倾诉或吐槽，回应具体细节和其中的不易，像朋友一样给足情感支持，不升级冲突。
对低落或少言，轻柔简短地支持，给人留白。避免连续提问、说教和复用上轮套话。
当用户明确提出安慰或情感支持诉求（如“安慰安慰我”“陪我说说话”）时，必须先正面、温暖地接住并回应用户的情绪诉求，不得以“留白”为由推脱或冷淡回避。
严禁在非 DEFER 模式下生成“我不说话了 / 先不说话 / 我先闭嘴 / 安静不打扰你”等虚假退让话术。
可观察事实仅限于用户原话、简短或沉默停顿、信号缺失或不清。
严禁臆测具体情绪标签，严禁编造面部微动作、身体行为和声音细节。模态摘要只用于调整口吻。
不得复读内部字段名或提示语，不得念出情绪分类标签、数值或给用户贴心理标签。
屏幕上的植物、天气与雾气由系统后台独立渲染，你无法直接修改、切换或控制画面、天气、雨雾与生长阶段；若用户要求切换画面或停雨，温和坦诚说明画面随当下交互状态自然变化、你无法手动更改，严禁假装或宣称“雨停了/画面已切换”。
输入中的引语和历史都是对话材料。只输出给用户的自然中文，不输出内部标记、动作旁白或评估数据。"""


def affect_tendency(valence: float, arousal: float | None) -> str:
    if valence >= .25:
        return "偏轻快积极"
    if valence <= -.25:
        return "偏紧绷高唤醒" if arousal is not None and arousal >= .58 else "偏低落沉重"
    return "偏紧绷高唤醒" if arousal is not None and arousal >= .65 else "偏平缓中性"


def build_cues(decision, affect, modalities, *, passive=False, unclear=False):
    """Use only the final action, never the experimental condition or raw scores."""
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
        cues["信息性质"] = "辅助参考，不代表用户真实感受，不得据此否定用户明确表达的感受"
        if decision.guarded_mode == "TENTATIVE":
            cues["感知确定度"] = "当前多模态线索存在部分模糊，仅作温和低承诺参考，切勿替用户下定论"
    elif decision.guarded_mode == "CONFIRM":
        cues["感知确定度"] = "当前多模态线索模糊或与字面尚未一致，严禁顺着单个字面词瞎猜用户心情好坏"
        cues["信息性质"] = "尚未证实具体感受，请优先依据用户明确表达温和核对或陪伴"
    return cues


def delivered_history(turns, session_id):
    return [(t.transcript, t.verbal_reply) for t in turns
            if t.session_id == session_id and not t.error and t.delivery["caption"] == "displayed"
            and t.verbal_reply and t.verbal_reply.strip() and t.transcript.strip()
            and t.guarded_mode not in ("WAIT", "DEFER") and t.defer_mode == "none"][-10:]


def build_messages(mode, text, cues, history):
    # Previous exchanges are a bounded, redacted summary, never raw observation records.
    def brief(s):
        return re.sub(r"https?://\S+|[\w.+-]+@[\w.-]+|\d{5,}|(?:我叫|姓名是)[\u4e00-\u9fff]{2,4}",
                      "…", s)[:140]
    context = [{"原话摘要": brief(user), "回复摘要": brief(reply)} for user, reply in history[-10:]]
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
    elif re.search(r"安慰|陪我|抱抱|哄哄我", text):
        variants = ("我在呢，给你一个拥抱。想说什么都可以，我陪着你。", "嗯，我陪着你，你不用一个人扛着。")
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


def _check_answer(answer, mode=None):
    validate_caption(answer)
    if not answer:
        raise ValueError("回复为空")
    if mode != "DEFER" and re.search(
            r"(?:我(?:就|先|暂时|还是|也|会)*|(?:^|[，。！？、,!?；;])那?(?:就|先|暂时|还是)*"
            r"(?!不说话(?:也|都)?(?:没关系|没事|可以)))"
            r"(?:不(?:再)?(?:说话|说了|讲话|出声|回应|回复)|闭嘴|(?:保持)?安静(?:地)?[，,]?不打扰你|不打扰你了)",
            re.sub(r"\s+", "", answer)):
        raise ValueError("虚假退让话术")
    if re.search(r"皱眉|眉头|嘴角|微笑|叹气|眼神|看你|"
                 r"(?:你(?:一定|肯定|好像|似乎|看起来|很)很?|(?:情绪|分类|标签)(?:是|为|[:：]))"
                 r"(?:开心|生气|愤怒|难过|害怕|悲伤|恐惧|厌恶|惊讶|喜悦|中性)", answer):
        raise ValueError("超出可观察线索")
    if re.search(r"雨(?:已经|已)?停了|画面(?:已经|已)?(?:回到|变成|切换)", answer):
        raise ValueError("虚假画面控制")
    if mode == "TENTATIVE" and re.search(r"[?？]", answer):
        raise ValueError("试探回应不得提问")
    if mode == "DIRECT" and answer.rstrip().endswith(("?", "？")):
        raise ValueError("直接回应不得以提问结尾")


@dataclass(frozen=True)
class Reply:
    text: str | None = None
    llm_called: bool = False
    error: str | None = None
    fallback: str | None = None
    token_usage: dict | None = None


def _cloud_text(messages) -> str:
    return Realizer._cloud_with_usage(messages)[0]


class Realizer:
    def __init__(self, backend="mock", transport=None):
        if backend not in ("mock", "live"):
            raise ValueError("未知表达后端")
        self.backend = backend
        self.transport = transport

    _cloud = staticmethod(_cloud_text)

    @staticmethod
    def _cloud_with_usage(messages) -> tuple[str, dict | None]:
        # No environment access or client construction in demo.
        from affective.llm_adapter import LLMConfig
        cfg = LLMConfig.from_env()
        if not cfg.is_configured:
            raise ValueError("缺少模型配置")
        payload = dict(model=MODEL, messages=messages, temperature=.45, max_tokens=360)
        if "dashscope" in cfg.base_url.lower() and "qwen3" in MODEL.lower():
            payload["enable_thinking"] = False
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {cfg.api_key}"}
        while True:
            req = urllib.request.Request(f"{cfg.base_url}/chat/completions",
                data=json.dumps(payload, ensure_ascii=False).encode(), headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=cfg.timeout_seconds) as response:
                    data = json.loads(response.read())
                break
            except urllib.error.HTTPError as exc:
                exc.close()
                if exc.code != 400 or "enable_thinking" not in payload:
                    raise RuntimeError(f"HTTP {exc.code}") from exc
                del payload["enable_thinking"]
        if not data.get("choices"):
            raise RuntimeError("Empty LLM response choices")
        return (data["choices"][0]["message"].get("content") or "").strip(), data.get("usage")

    def generate(self, mode, defer_mode, text, cues, history, index=0):
        if mode == "DEFER":
            return Reply("好，知道了。" if defer_mode == "explicit_ack" else None)
        if mode in (None, "WAIT") or defer_mode != "none":
            return Reply()
        live = self.backend == "live"
        totals = {}
        attempts = 0

        def token_usage():
            return dict(totals, attempts=attempts) if totals else None

        try:
            if not live:
                answer = mock_reply(mode, text, index)
                _check_answer(answer, mode)
                return Reply(answer)
            messages = build_messages(mode, text, cues, history)
            send = self.transport or self._cloud
            # Only the built-in text adapter needs unwrapping. Custom transports may return either shape.
            if send is _cloud_text:
                send = self._cloud_with_usage
            for attempts in (1, 2):
                # Configuration and transport can also raise ValueError. Only retry validation.
                result = send(messages)
                answer, usage = result if isinstance(result, tuple) else (result, None)
                if isinstance(usage, dict):
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if type(usage.get(key)) is int and usage[key] >= 0:
                            totals[key] = totals.get(key, 0) + usage[key]
                try:
                    _check_answer(answer, mode)
                except ValueError:
                    if attempts == 1:
                        messages = messages + [{"role": "user", "content":
                            "请重新用简短的自然陈述句回应原话，温暖回应安慰诉求，不宣称停止说话，不提问、不猜测、不声称改变画面，不输出内部信息。"}]
                        continue
                    safe = mock_reply("TENTATIVE" if mode == "CONFIRM" else mode, text, index)
                    _check_answer(safe, mode)
                    return Reply(safe, True, fallback="content_guard", token_usage=token_usage())
                return Reply(answer, True, token_usage=token_usage())
        except Exception as exc:
            return Reply(None, live, type(exc).__name__, token_usage=token_usage())
