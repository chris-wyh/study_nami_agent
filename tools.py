import subprocess
import urllib.request
from pathlib import Path


from permissions import WORKSPACE, resolve_in_workspace

MAX_OUTPUT = 8000   # 工具返回给模型的最大字符数
TOOLS = {}          # 注册表：name -> {"schema": ..., "func": ...}

# 利用装饰器实现注册表。装饰器（在创建函数体时，外层包其他操作，装饰器里多层def只是为了传参，最后return的函数是最终将执行的函数）
# 第一课：是把工具分为三部分，函数体、大模型需要的工具说明列表、工具登记。这样做有两个明显问题：
#       1.每加一个工具会导致三个地方都要同步改，很容易出错 2.出错处理散落在主循环里
# 第二课：为了不再影响主循环，且加一个工具只需增加函数。添加了工具组件，主要做了如下修改：
#       1.原来工具登记只包含函数体，现在还包含对应工具说明。避免改函数的时候忘记改说明
#       2.利用装饰器，使在添加工具函数时就填好工具信息，以同步完成工具登记，把原来需改三个部分的操作合并为一步的操作
#       3.不再主循环里暴露任何工具函数的实际定义名字，只做分发
def tool(name, description, parameters):
    "装饰器：把一个函数注册为工具"
    def decorator(func):
        TOOLS[name] = {
            "schema": {"type": "function", "function": {
                "name": name, "description": description, "parameters": parameters}},
            "func": func
        }
        return func #等价于 func(*args, **kwargs)
    return decorator

# 拿工具说明列表
def get_schemas():
    "返回工具schema参数给模型"
    return [t["schema"] for t in TOOLS.values()]

# 把不定参数转化为工具schema里param需要的结构
def _params(**props):
    "简写：所有参数都是必填的字符串"
    return {"type": "object",
            "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
            "required": list(props)}

#region --- 工具函数定义区域 ---
#这里工具函数本身不处理异常，把异常处理放在工具调用处。
@tool("list_dir", "列出某个目录下的文件和子目录。", _params(path="目录路径，当前目录写 ."))
def list_dir(path="."):
    p = resolve_in_workspace(path)
    if p is None:
            return "[错误] 路径在工作区之外"
    return "\n".join(sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir())) or "(空目录)"


@tool("read_file", "读取一个文本文件的内容。", _params(path="文件路径"))
def read_file(path):
    p = resolve_in_workspace(path)
    if p is None:                      # 双保险：即使有人绕过了 perms，这里还会拦
        return "[错误] 路径在工作区之外"
    return p.read_text(encoding="utf-8")


@tool("write_file", "把内容写入文件，已存在则覆盖，目录不存在会自动创建。",
      _params(path="文件路径", content="要写入的完整内容"))
def write_file(path, content):
    p = resolve_in_workspace(path)
    if p is None:
        return "[错误] 路径在工作区之外"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"已写入 {p.relative_to(WORKSPACE)}（{len(content)} 字符）"


@tool("edit_file", "对文件做精确的局部替换：old 必须在文件中恰好出现一次才会被替换为 new。",
      _params(path="文件路径",
              old="要被替换的原文，必须与文件内容逐字符一致，且在文件中恰好出现一次",
              new="替换后的新文本"))
def edit_file(path, old, new):
    p = resolve_in_workspace(path)
    if p is None:
            return "[错误] 路径在工作区之外"

    if not old:
        return "错误：old 不能为空，请给出需要替换的原文片段。"

    if not p.exists():
        return f"错误：文件不存在 {path}。"

    text = p.read_text(encoding="utf-8")

    count = text.count(old)

    if count == 0:
        return (f"错误：未在 {path} 中找到 old。\n"
                f"请先读取文件确认原文（注意缩进、空白、换行需完全一致），"
                f"并给出更长的原文片段（带上前后更多上下文）后重试。")

    if count > 1:
        return (f"错误：old 在 {path} 中出现了 {count} 次，无法唯一定位。\n"
                f"请给出更长的原文片段（包含前后更多上下文），使其在文件中恰好出现一次后重试。")

    updated = text.replace(old, new, 1)
    p.write_text(updated, encoding="utf-8")
    return f"已修改 {path}（-{len(old)} 字符 / +{len(new)} 字符）"

#第三课：run_shell的工作目录固定为工作区，超时后返回提示而不是抛异常，超时异常处理放工具内
@tool("run_shell", "在当前目录执行一条 shell 命令，返回退出码、标准输出和错误输出。",
      _params(command="要执行的命令"))
def run_shell(command, timeout=30):
    try:
        p = subprocess.run(command, shell=True, cwd=WORKSPACE,
                           capture_output=True, text=True, errors="replace", timeout=timeout) # 遇到无法解码的字节用 � 替换，而不是直接崩溃
    except subprocess.TimeoutExpired:
        return f"[超时] 命令执行超过 {timeout} 秒，已终止。"
    return f"[exit {p.returncode}]\n{p.stdout}{p.stderr}"


@tool("fetch_url", "抓取一个网页或接口的文本内容。url 必须以 http 或 https 开头。",
      _params(url="完整的 URL"))
def fetch_url(url):
    req = urllib.request.Request(url, headers={"User-Agent": "nami-agent"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", errors="replace")
#endregion

def execute(name, args):
    """执行工具，永远返回字符串，永远不抛异常，这里把成果结果或者报错信息都给大模型来处理"""
    if name not in TOOLS:
        return f"Error: 不存在工具 '{name}'，可用工具：{', '.join(TOOLS)}"
    try:
        result = str(TOOLS[name]["func"](**args))
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"
    if len(result) > MAX_OUTPUT:
        result = result[:MAX_OUTPUT] + f"\n...（已截断，共 {len(result)} 字符）"
    return result







