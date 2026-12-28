#!/usr/bin/python
import json
import os


from openai import OpenAI
from tools import get_schemas, execute
from permissions import PermissionManager
from context import (truncate_tool_result, clear_old_tool_results, compact,
                     save_session, load_session)
import skills # 导入即注册 load_skill，@tool 装饰器是在模块被导入时执行注册的, 不导入，load_skill 就不会出现在工具列表里。

client = OpenAI(
    api_key=os.environ["API_KEY"],
    base_url=os.environ.get("BASE_URL", "https://api.deepseek.com"),
)
MODEL = os.environ.get("MODEL", "deepseek-flash")
MAX_STEPS = 20  # 防止死循环：Agent 最多转 20 圈

# 这两个是演示用的小值，方便你复现。实际按模型窗口的比例来设。
SOFT_LIMIT = 16000   # 超过：清理旧工具结果
HARD_LIMIT = 24000   # 超过：摘要压缩

usage = {"prompt_tokens": 0}   # 上一次调用的真实 token 数（第 6 课会收进 Session）


BASE_SYSTEM = ("你是一个能使用工具的助手，在用户的工作区内完成任务。"
               "必要时调用工具，完成后用简洁的语言汇报结果。")

def build_system():
    return BASE_SYSTEM + skills.project_notes() + skills.skills_section()

#region (第一课内容，已优化为单独tools工具)
# # 三大基础工具 read\write\run 
# def read_file(path: str, content: str) -> str:
#     "读文件的工具"
#     with open(str, encoding="utf-8") as f:
#         return f.read(content)

# def write_file(path: str, content: str):
#     "写文件的工具"
#     with open(str, encoding="utf-8") as f:
#         f.write(content)
#     return f"已写入 {path}（{len(content)} 字符）"

# def run_shell(command: str)-> str:
#     "执行命令的工具"
#     # 第 1 课先用最朴素的权限控制：每条命令人工确认
#     if input(f"\n[需要确认] 执行命令：{command}\n允许？(y/n) ").strip().lower() != "y":
#         return "用户拒绝执行该命令"
#     try:
#         p = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=60)
#     except subprocess.TimeoutExpired:
#         return "命令超时（60 秒）"
#     return (p.stdout + p.stderr)[-4000:] or "(无输出)"  # 截断，避免撑爆上下文

# TOOL_FUNCS = {"read_file": read_file, "write_file": write_file, "run_shell": run_shell}

# def _tool(name, desc, props):
#     return {
#         "type": "function",
#         "function": {
#             "name": name,
#             "description": desc,
#             "parameters": {
#                 "type": "object",
#                 "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
#                 "required": list(props),
#             },
#         }
#     }

# TOOLS = [
#     _tool("read_file", "读文件内容", {"path": "文件路径"}),
#     _tool("write_file", "写入文件（覆盖）", {"path": "文件路径", "content": "完整文件内容"}),
#     _tool("run_shell", "执行 shell 命令并返回输出", {"command": "要执行的命令"})
# ]
#endregion

def handle_call(call, perms):
    """解析参数 → 权限检查 → 执行。永远返回字符串。"""
    name = call.function.name
    try:
        args = json.loads(call.function.arguments or "{}")
    except json.JSONDecodeError:
        return "Error: 参数不是合法的 JSON"
    decision = perms.check(name, args)
    if not decision.allowed:
        return f"[权限拒绝] {decision.reason}"   # 拒绝也要回传，让模型换条路
    return execute(name, args)

# 主循环
#region (第一课内容，为单轮用户对话，一轮内可存在多轮信息，但没有多轮对话。第二课已改为可多轮对话，且把工具的错误处理从主循环放到工具内部。)
# def run(task: str) -> None:
#     messages = [
#         {"role": "system", "content": SYSTEM},
#         {"role": "user", "content": task},
#     ]
# 第三课内容是：在工具调用之后到第二课工具执行之前，增加了权限检查。
#endregion
def _send_messages(messages):
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=get_schemas(),
        extra_body={"thinking": {"type": "disabled"}},
    )
    return response

def run(user_input, messages, perms):
    messages.append({"role": "user", "content": user_input})
    for _ in range(MAX_STEPS):
        # 用上一次调用的真实 token 数，决定这一轮要不要处理
        if usage["prompt_tokens"] > HARD_LIMIT:
            messages[:] = compact(client, MODEL, messages) #上下文第 3 层
        elif usage["prompt_tokens"] > SOFT_LIMIT:
            clear_old_tool_results(messages) #上下文第 2 层

        resp = _send_messages(messages)
        usage["prompt_tokens"] = resp.usage.prompt_tokens if resp.usage else 0
        print(f"   [prompt_tokens={usage['prompt_tokens']}]")
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        # 模型没有要调用工具 = 它认为任务做完了，循环结束
        if not msg.tool_calls:
            return msg.content or ""

        # 模型要调用工具：执行，并把结果作为 tool 消息喂回去
        for call in msg.tool_calls:
            print(f"\n\n{call.function.name}({call.function.arguments[:80]})")
            result = handle_call(call, perms)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": truncate_tool_result(result)}) #上下文第 1 层

    return "（达到最大步数，已停止）"

# 入口函数，从第一课的一次性调用（带上任务参数，才执行一次），第二课变成了多轮对话（手动退出才结束程序）
def main():
    messages = load_session("default") or [{"role": "system", "content": ""}]
    messages[0] = {"role": "system", "content": build_system()}   # 加载会话后，每次用最新的技能列表（非实时），避免加了新技能后模型看到的还是旧的技能列表
    perms = PermissionManager()
    while True:
        q = input("你> ").strip()
        if q in ("exit", "quit"):
            break
        print("\n" + run(q, messages, perms) + "\n")
        save_session("default", messages)


if __name__ == "__main__":
    main()