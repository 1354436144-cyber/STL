"""
Reflexion Agent 教学示例 (反思与迭代优化)
=========================================
背景: 《Reflexion: Language Agents with Verbal Reinforcement Learning》(2023)

核心思想:
  Agent 具备自我纠错的能力。每次尝试后，会评估自己的结果是否正确；
  如果失败了，会总结"哪里错了、为什么错"，带着反思再试一次。

流程:
  1. 尝试完成任务 (Attempt)
  2. 自我评估结果 (Self-Reflect)
  3. 如果失败，生成反思 (Reflection)
  4. 将反思加入上下文，重新尝试 (Retry with Reflection)
  5. 循环直到成功或达到最大次数

适合场景:
  代码生成 (第一次写错 → 读报错信息 → 反思 → 修正)
  逻辑推理 (答案不对 → 反思哪里想错了 → 重试)
  流程执行 (步骤遗漏 → 反思漏了什么 → 补全)
"""

import logging
import re

from dotenv import load_dotenv

from agent_examples.qwen import call_llm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
load_dotenv()


# ──────────────────── Reflexion Agent ────────────────────

SYSTEM_PROMPT_ATTEMPT = """\
请完成以下具体任务，给出你最好的尝试。
要仔细认真，先输出你的推理过程，最后用"最终答案："明确标记你的最终结果。
"""

SYSTEM_PROMPT_REFLECT = """\
你是一位专业的评审员。给定一个任务、Agent 的尝试结果，以及（如果有的话）之前的反思，
你的工作是：
1. 指出哪里做错了或不完整。
2. 解释为什么会出错。
3. 给出具体的改进建议。

要具体且可操作。不要重写整个答案——指出问题所在，引导 Agent 改进。

请按以下格式输出你的反思：
问题：<哪里出了问题>
原因：<为什么会出现这个问题>
建议：<如何修正>
"""

SYSTEM_PROMPT_RETRY = """\
你之前已经尝试过这个任务。评审员提供了反馈意见。
请根据下面的反思修改你的答案，给出改进版本。
同样，先输出推理过程，最后用"最终答案："明确标记你的最终结果。
"""


def self_reflect(question: str, attempt: str, previous_reflections: str = "") -> str:
    """
    对一次尝试进行反思，找出问题并给出改进建议

    参数:
      question:             原始问题/任务
      attempt:              Agent 的尝试结果
      previous_reflections: 之前累积的反思 (可选)

    返回:
      反思文本 (问题 / 原因 / 建议 格式)
    """
    context = f"任务：{question}\n\nAgent 的尝试：\n{attempt}"
    if previous_reflections:
        context += f"\n\n之前的反思：\n{previous_reflections}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_REFLECT},
        {"role": "user", "content": context},
    ]
    return call_llm(messages)


def reflexion_agent(
    question: str,
    max_attempts: int = 3,
) -> dict[str, str]:
    """
    Reflexion Agent: 尝试 → 自我评估 → 反思 → 重试

    流程:
      1. Agent 尝试回答问题
      2. 自我评估: 回答是否正确/完整?
      3. 如果否，生成反思并重新尝试
      4. 重复直到回答满意，或达到最大次数

    参数:
      question:      问题/任务
      max_attempts:  最大尝试次数

    返回:
      {
        "attempts":     所有尝试的内容 (用分隔符连接)
        "reflections":  所有反思的内容 (用分隔符连接)
        "final_answer": 最终回答
        "succeeded":    是否在第 N 次尝试中成功
      }
    """
    all_attempts = []
    all_reflections = []
    accumulated_reflections = ""

    for attempt_num in range(1, max_attempts + 1):
        # ── Step 1: 尝试回答 ──
        if attempt_num == 1:
            sys_prompt = SYSTEM_PROMPT_ATTEMPT
        else:
            sys_prompt = SYSTEM_PROMPT_RETRY

        user_content = f"任务：{question}"
        if accumulated_reflections:
            user_content += f"\n\n上次尝试的反思：\n{accumulated_reflections}"

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]

        attempt = call_llm(messages)
        all_attempts.append(attempt)
        logger.info(f"[Reflexion Attempt {attempt_num}/{max_attempts}]\n{attempt}\n")

        # ── Step 2: 自我评估 ──
        # 让 LLM 自己判断结果是否正确 (Self-Evaluation) AI-judgment
        eval_prompt = (
            f"任务：{question}\n\n"
            f"Agent 的回答：\n{attempt}\n\n"
            f"Agent 的回答是否正确且完整地完成了任务？"
            '请只回答"是"或"否"。'
        )
        eval_response = call_llm([
            {"role": "system", "content": "你是一位严格的评审员，请简洁回答。"},
            {"role": "user", "content": eval_prompt},
        ]).strip().upper()

        # 提取 是/否
        is_correct = "是" in eval_response
        logger.info(f"[Self-Evaluation] {eval_response} -> {'正确' if is_correct else '不正确'}\n")

        if is_correct:
            # 提取 最终答案： 后面的内容
            answer_match = re.search(r"最终答案：\s*(.+)", attempt, re.DOTALL)
            final_answer = answer_match.group(1).strip() if answer_match else attempt.strip()
            return {
                "attempts": "\n---\n".join(f"第 {i+1} 次尝试：\n{a}" for i, a in enumerate(all_attempts)),
                "reflections": "\n---\n".join(f"第 {i+1} 次反思：\n{r}" for i, r in enumerate(all_reflections)) if all_reflections else "无（首次尝试即成功）",
                "final_answer": final_answer,
                "succeeded": True,
            }

        # ── Step 3: 生成反思 ──
        reflection = self_reflect(question, attempt, accumulated_reflections)
        all_reflections.append(reflection)
        accumulated_reflections += f"\n{reflection}" if accumulated_reflections else reflection
        logger.info(f"[Reflection]\n{reflection}\n")

    # ── 所有尝试均失败 ──
    # 返回最后一次尝试的结果
    answer_match = re.search(r"最终答案：\s*(.+)", all_attempts[-1], re.DOTALL)
    final_answer = answer_match.group(1).strip() if answer_match else all_attempts[-1].strip()

    return {
        "attempts": "\n---\n".join(f"第 {i+1} 次尝试：\n{a}" for i, a in enumerate(all_attempts)),
        "reflections": "\n---\n".join(f"第 {i+1} 次反思：\n{r}" for i, r in enumerate(all_reflections)),
        "final_answer": final_answer,
        "succeeded": False,
    }


# ──────────────────── 教学演示 ────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Reflexion Agent 演示 (尝试 → 反思 → 重试)")
    print("=" * 60)

    # 示例 1: 代码生成 — 故意选一个容易出错的问题
    q1 = "用 Python 写一个函数 fibonacci(n)，返回前 n 个斐波那契数。要求 n=0 返回空列表，n=1 返回 [0]，n=2 返回 [0, 1]。"
    print(f"\n问题: {q1}")
    result = reflexion_agent(q1, max_attempts=3)
    print(f"\n最终答案: {result['final_answer']}")
    print(f"是否成功: {'是' if result['succeeded'] else '否'}")
    if result['reflections']:
        print(f"\n反思记录:\n{result['reflections']}")

    # 示例 2: 逻辑推理
    print("\n" + "=" * 60)
    q2 = "一个农场有鸡和兔子共35个头，94只脚。鸡和兔子各有多少只？请列出计算过程。"
    print(f"\n问题: {q2}")
    result2 = reflexion_agent(q2, max_attempts=3)
    print(f"\n最终答案: {result2['final_answer']}")
    print(f"是否成功: {'是' if result2['succeeded'] else '否'}")
