"""
ReAct Agent 教学示例 (CoT + Tool Use)
======================================
核心范式: Thought(思考) → Action(行动) → Observation(观察) → 循环

每一轮:
  Thought:  模型思考当前该做什么
  Action:   模型选择调用一个工具 (或决定 finished)
  Obs:      执行工具，将结果反馈给模型
当模型输出 finished 时循环结束，输出最终答案
"""

import logging
import re

from dotenv import load_dotenv

from qwen import (call_llm)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
load_dotenv()


# ──────────────────── 可用工具 ────────────────────

def calculator(expr: str) -> str:
    """安全计算数学表达式 (仅支持 +, -, *, /, 括号)。"""
    if re.search(r"[^0-9+\-*/().%\s]", expr):
        return "Error: 表达式包含不允许的字符"
    try:
        return str(eval(expr))  # noqa: S307 — 已做正则过滤，教学用途
    except Exception as e:
        return f"Error: {e}"


def query_grade(student_name: str) -> str:
    """ 查询学生成绩"""
    mock_grade = {
        '浩天':'0分',
        '思锦':'100分'
    }
    grade = mock_grade.get(student_name,'60分')
    return f"{student_name}的成绩是{grade}"

def query_weather(city: str) -> str:
    """查询天气"""
    mock_db = {
        '北京':'晴天',
        '上海':'多云',
        '广州':'雨天',
        '深圳':'晴天',
        '成都':'晴天',
        '杭州':'多云',
        '南京':'晴天',
        '武汉':'多云',
        '重庆':'晴天',
        '天津':'晴天',
        '青岛':'晴天',
        '济南':'晴天',
        '沈阳':'晴天',
        '大连':'晴天',
        '长春':'晴天',
        '哈尔滨':'晴天',
        '呼和浩特':'晴天',
        '乌鲁木齐':'晴天',
        '拉萨':'晴天',
        '西宁':'晴天',
        '银川':'晴天',
        '兰州':'晴天',
        '太原':'晴天',
        '西安':'晴天',
        '石家庄':'晴天',
        '郑州':'晴天',
    }
    return f"{city}的天气是{mock_db[city]}"

TOOLS = {
    "calculator": {
        "description": "计算数学表达式，例如 calculator: 3 * (4 + 2)",
        "fn": calculator,
    },
    "query_weather": {
        "description": "查询天气，例如 query_weather: 北京",
        "fn": query_weather,
    },
    "query_grade": {
    "description": "查询学生成绩，例如 query_grade: 家胤",
        "fn": query_grade,
    }
}


def react_agent(question: str, max_turns: int = 5) -> str:
    """
    ReAct Agent: Thought → Action → Observation 循环

    参数:
      question:  用户的问题
      max_turns: 最大推理轮次，防止无限循环

    返回:
      最终答案
    """
    # 工具描述写入 system prompt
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
            # 没有 Action，直接返回
            return response

        action_line = action_match.group(1).strip()


        if action_line.lower().startswith("finished"):
            # 模型认为可以结束了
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

        # 将本轮对话加入 messages
        messages.append({"role": "assistant", "content": response})
        messages.append({"role": "user", "content": f"Observation: {obs}"})

    return "达到最大轮次，未能完成推理"


if __name__ == "__main__":
    print("=" * 60)
    print("ReAct Agent 演示 (CoT + 工具)")
    print("=" * 60)
    q = "思锦和浩天还有 罗岚 的成绩分别是多少，今天深圳天气如何"
    result = react_agent(q)
    print(f"问题: {q}")
    print(f"最终结果: {result}")
