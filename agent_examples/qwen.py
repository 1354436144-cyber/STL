import os
from dotenv import load_dotenv

from openai import OpenAI

load_dotenv()
name = 'haotian'

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url=os.getenv(
        "ALIYUN_BASE_URL", "https://ws-2jgs8b4lcagan8z5.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
    ),
)

name = 'sijin'
name = 'zhangsan'
name = 'lisi'
# ──────────────────── 基础 LLM 调用 ────────────────────

def call_llm(messages: list[dict]) -> str:
    """发送消息列表给 LLM，返回助手的回复文本。"""
    completion = client.chat.completions.create(
        model="qwen3-max",
        messages=messages,
        # extra_body={"enable_search": True},
    )
    name = 'shaohang'
    return completion.choices[0].message.content

if __name__ == "__main__":
    print(call_llm([{"role": "user", "content": "你好"}]))