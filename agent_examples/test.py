"""
ReAct Agent 调用范式示例 (独立实现)
======================================
本文件是一个完全独立的 ReAct Agent 实现，不依赖 react.py。
展示:
  1. 如何定义和注册自定义工具
  2. Thought → Action → Observation 循环
  3. 多种工具类型 (计算 / Mock / 真实 / 网络请求)
"""

import logging
import os
import random
import re
import urllib.request
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ──────────────────── LLM 调用 ────────────────────

client = OpenAI(
    api_key=os.getenv("ALIYUN_API_KEY"),
    base_url=os.getenv("DASH_SCOPE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
)


def call_llm(messages: list[dict]) -> str:
    """发送消息列表给 LLM，返回助手的回复文本。"""
    completion = client.chat.completions.create(
        model="qwen3-max",
        messages=messages,
    )
    return completion.choices[0].message.content


# ──────────────────── 工具定义 ────────────────────


def calculator(expr: str) -> str:
    """计算数学表达式 (仅支持 +, -, *, /, 括号, %)。"""
    if re.search(r"[^0-9+\-*/().%\s]", expr):
        return "Error: 表达式包含不允许的字符"
    try:
        return str(eval(expr))  # noqa: S307 — 已做正则过滤，教学用途
    except Exception as e:
        return f"Error: {e}"


def search_weather(city: str) -> str:
    """查询城市天气 (Mock 数据)。"""
    mock_db = {
        "北京": "晴天，25°C",
        "上海": "多云，22°C",
        "广州": "雨天，28°C",
        "深圳": "晴天，30°C",
        "成都": "阴天，20°C",
        "杭州": "多云，24°C",
        "南京": "晴天，23°C",
        "武汉": "多云，26°C",
        "重庆": "阴天，27°C",
        "西安": "晴天，21°C",
    }
    weather = mock_db.get(city, f"未知城市 {city}，无法查询天气")
    return f"{city}的天气: {weather}"


def get_current_time(_unused: str = "") -> str:
    """获取当前系统时间。不需要参数。"""
    now = datetime.now()
    return f"当前时间: {now.strftime('%Y-%m-%d %H:%M:%S')}"


def random_joke(_unused: str = "") -> str:
    """随机返回一个笑话。不需要参数。"""
    jokes = [
        "为什么程序员喜欢暗色模式？因为光会吸引 bugs。",
        "一个 SQL 语句走进酒吧，看到两张桌子 (tables)，走过去问: '可以 join 吗？'",
        "世界上有 10 种人：懂二进制的和不懂的。",
        "测试工程师走进一家酒吧，点了一杯啤酒，点了0杯啤酒，点了999999999杯啤酒，点了一只蜥蜴，点了一杯-1杯啤酒。",
        "Python 程序员的健康秘诀: import antigravity",
    ]
    return random.choice(jokes)


def fetch_page_title(url: str) -> str:
    """获取网页的 title 标签内容。"""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        title_match = re.search(r"<title>(.*?)</title>", html, re.IGNORECASE)
        if title_match:
            return f"网页标题: {title_match.group(1)}"
        return "未找到 <title> 标签"
    except Exception as e:
        return f"抓取失败: {e}"


# ──────────────────── 工具注册 ────────────────────
# 范式: name -> {description: "...", fn: callable}
# 添加新工具只需在此字典中注册

TOOLS = {
    "calculator": {
        "description": "计算数学表达式，例如 calculator: 3 * (4 + 2)",
        "fn": calculator,
    },
    "search_weather": {
        "description": "查询城市天气，例如 search_weather: 北京",
        "fn": search_weather,
    },
    "get_current_time": {
        "description": "获取当前时间，不需要参数，例如 get_current_time:",
        "fn": get_current_time,
    },
    "random_joke": {
        "description": "随机返回一个笑话，不需要参数，例如 random_joke:",
        "fn": random_joke,
    },
    "fetch_page_title": {
        "description": "获取网页标题，例如 fetch_page_title: https://www.example.com",
        "fn": fetch_page_title,
    },
}


# ──────────────────── ReAct Agent 核心 ────────────────────


def react_agent(question: str, max_turns: int = 5) -> str:
    """
    ReAct Agent: Thought → Action → Observation 循环

    参数:
      question:  用户的问题
      max_turns: 最大推理轮次，防止无限循环

    返回:
      最终答案
    """
    tool_desc = "\n".join(
        f"  - {name}: {t['description']}" for name, t in TOOLS.items()
    )

    system_msg = (
        "你是一个会逐步推理并可以使用工具的助手。\n"
        f"你可以使用以下工具:\n{tool_desc}\n\n"
        "每轮请按以下格式输出:\n"
        "Thought: 你的思考\n"
        "Action: tool_name: tool_input  (或 finished: 你的最终答案)\n"
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": f"问题: {question}"},
    ]

    for turn in range(1, max_turns + 1):
        response = call_llm(messages)
        logger.info(f"[ReAct Turn {turn}]\n{response}\n")

        # 解析 Action
        action_match = re.search(r"Action:\s*(.+)", response)
        if not action_match:
            return response

        action_line = action_match.group(1).strip()

        if action_line.lower().startswith("finished"):
            final = re.sub(r"^finished:\s*", "", action_line, flags=re.IGNORECASE)
            return final.strip() or response

        # 解析 tool_name: tool_input
        if ":" in action_line:
            tool_name, tool_input = action_line.split(":", 1)
            tool_name = tool_name.strip()
            tool_input = tool_input.strip()
        else:
            tool_name = action_line
            tool_input = ""

        # 执行工具
        if tool_name in TOOLS:
            obs = TOOLS[tool_name]["fn"](tool_input)
        else:
            obs = f"Unknown tool: {tool_name}"

        logger.info(f"  -> Action: {tool_name}({tool_input!r})\n  -> Observation: {obs}\n")

        messages.append({"role": "assistant", "content": response})
        messages.append({"role": "user", "content": f"Observation: {obs}"})

    return "达到最大轮次，未能完成推理"


# ──────────────────── 演示 ────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("ReAct Agent 调用范式演示")
    print("=" * 60)

    demos = [
        {
            "title": "场景 1: 单工具调用 — 查询天气",
            "question": "今天北京天气怎么样？",
        },
        {
            "title": "场景 2: 真实工具 — 获取当前时间",
            "question": "现在是几点？",
        },
        {
            "title": "场景 3: 多工具组合 — 计算 + 笑话",
            "question": "计算 42 * 17 等于多少，然后给我讲个笑话",
        },
    ]

    for demo in demos:
        print(f"\n{'=' * 60}")
        print(demo["title"])
        print(f"问题: {demo['question']}")
        print(f"{'=' * 60}")
        result = react_agent(demo["question"])
        print(f"\n最终结果: {result}")
        print()
