import json
import os
from pathlib import Path


MAX_TOOL_CHARS = 4000          # 单个工具结果最多保留的字符数
KEEP_RECENT_TOOL_RESULTS = 3   # 清理时，保留最近几条工具结果
KEEP_LAST_TURNS = 2            # 压缩时，原样保留最近几轮用户对话

# agent程序自己的状态（会话记录、后面的定时任务）放在工作区之外，Agent 的文件工具碰不到
#STATE_DIR = Path(os.environ.get("NAMI_STATE_DIR", Path.home() / ".nami-agent"))
STATE_DIR = Path(os.environ.get("NAMI_STATE_DIR", Path(__file__).resolve().parents[0] / ".nami-agent"))
SESSION_DIR = STATE_DIR / "sessions"

PLACEHOLDER = "[旧工具结果已清理，如需要请重新调用工具]"
KEEP_PREFIXES = ("[skill]",)   # 以这些前缀开头的工具结果不清理

SUMMARY_PROMPT = """你是对话摘要器。把下面这段 Agent 的历史对话压缩成摘要，要求：
1. 保留：用户的目标、已完成的步骤、关键结论、重要的文件路径和参数、尚未解决的问题
2. 丢弃：寒暄、重复内容、工具返回的大段原文
3. 用简洁的条目写，不要超过 500 字
只输出摘要本身。"""

# 第四课：上下文管理。解决上下文超过窗口，堆满无用旧内容的问题。
# 最容易撑爆上下文的是工具结果
# 简单分为三层处理：1.工具结果入库前截断 2.清理旧的工具结果 3.把早期对话压缩成摘要（切分新旧对话，旧对话提取后走llm压缩后再和最近对话拼接）
# 再增加会话持久化
# 注意：频繁改动前面的内容会让KV缓存失效，变贵，只在 token 数逼近上限时才动手。
# 第四节课局限（不同厂商不同的策略）：1.摘要是有损的 2.只能在user消息处切，用户指令后的agent执行回合内没可切边界，只能靠1、2层兜底 3.上下文大小阈值是经验值 4.摘要会被反复摘要，信息会逐轮衰减。

# 大文件、长命令输出，最好在进入 messages 之前就截断。保留头和尾，因为报错信息、命令结果通常在末尾。
# tools的excute函数已经把结果截到 8000 字、只留开头。这里是进入 messages 前的第二道，更短，并且头尾都留。
def truncate_tool_result(text, limit=MAX_TOOL_CHARS):
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n...[中间省略 {len(text) - limit} 字符]...\n{text[-half:]}"

# 把旧的 tool 消息内容替换成占位符。只改 content，不要删消息。API 要求每个 tool_call_id 都有对应的 tool 消息，删掉会直接报错。
def clear_old_tool_results(messages, keep=KEEP_RECENT_TOOL_RESULTS):
    tool_idx = [i for i, m in enumerate(messages) 
                if m["role"] == "tool" and not m["content"].startswith(KEEP_PREFIXES)]
    old = tool_idx[:-keep] if keep > 0 else tool_idx
    for i in old:
        messages[i]["content"] = PLACEHOLDER

# 前两层都不够用，把早期对话交给模型压成一段摘要
# 这里有一个必须处理的坑：不能随便从中间切，切在assistant的tool_calls和对应的tool消息之间，就会产生孤立的tool消息，API会报错。
# 最稳的切法是只在user消息处切，因为user消息一定是一个完整回合的开头。
# 压缩已经包含了"丢掉旧内容"的效果
def split_for_compact(messages, keep_turns=KEEP_LAST_TURNS):
    """返回 (要被压缩的旧消息, 原样保留的新消息)；没有可压缩的内容返回 None。
    约定 messages[0] 是 system。"""
    user_idx = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(user_idx) <= keep_turns:
        return None
    cut = user_idx[-keep_turns]
    return messages[1:cut], messages[cut:]

def render_for_summary(msgs):
    lines = []
    for m in msgs:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = ", ".join(
                f'{c["function"]["name"]}({c["function"]["arguments"]})'
                for c in m["tool_calls"]
            )
            if m.get("content"):
                lines.append(f'[assistant] {m["content"]}')
            lines.append(f"[assistant 调用工具] {calls}")
        else:
            lines.append(f'[{m["role"]}] {m.get("content") or ""}')
    return "\n".join(lines)

def compact(client, model, messages):
    parts = split_for_compact(messages)
    if parts is None:
        return messages
    old, recent = parts
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": render_for_summary(old)},
        ],
    )
    summary = resp.choices[0].message.content
    return [
        messages[0],
        {"role": "user", "content": f"[以下是此前对话的摘要]\n{summary}"},
        {"role": "assistant", "content": "好的，我已了解之前的进展，继续。"},
        *recent,
    ] #system + 摘要（user/assistant 成对）+ 最近几轮原文

#region 对话持久层
# 会话记录不放在工作区，避免被agent用工具读改，原则是：程序自己的状态，不和 Agent 能碰的文件放在一起。
def save_session(name, messages):
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    (SESSION_DIR / f"{name}.json").write_text(
        json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")


def load_session(name):
    path = SESSION_DIR / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

#endregion