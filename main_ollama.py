# =========================
# 1. 导入依赖
# =========================

# os 用来读取 .env 里的环境变量
import os

# json 用来解析 Ollama 返回的一行一行 JSON 数据
import json

# requests 用来请求 Ollama 本地接口
import requests

# FastAPI 用来创建后端接口
from fastapi import FastAPI

# StreamingResponse 用来实现流式返回
from fastapi.responses import StreamingResponse

# BaseModel 用来定义请求体格式
from pydantic import BaseModel

# load_dotenv 用来加载 .env 文件
from dotenv import load_dotenv


# =========================
# 2. 加载 .env 配置
# =========================

load_dotenv()


# =========================
# 3. 创建 FastAPI 应用
# =========================

app = FastAPI(title="FastAPI Ollama Stream API")


# =========================
# 4. 读取 Ollama 配置
# =========================

# Ollama 默认本地地址是 http://127.0.0.1:11434
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

# 默认模型，如果 .env 没写，就用 qwen3:4b
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")


# =========================
# 5. 定义请求体
# =========================

class ChatRequest(BaseModel):
    # 用户输入的问题
    message: str


# =========================
# 6. 健康检查接口
# =========================

@app.get("/")
def root():
    """
    用来检查 FastAPI 服务是否启动成功。
    """

    return {
        "status": "ok",
        "provider": "ollama",
        "model": OLLAMA_MODEL,
        "base_url": OLLAMA_BASE_URL,
    }


# =========================
# 7. 非流式聊天接口
# =========================

@app.post("/chat")
def chat(req: ChatRequest):
    """
    非流式接口：
    后端等 Ollama 完整生成答案后，再一次性返回给前端。
    """

    # Ollama chat 接口地址
    url = f"{OLLAMA_BASE_URL}/api/chat"

    # 请求 Ollama 的数据
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": "你是一个有帮助的 AI 助手。"},
            {"role": "user", "content": req.message},
        ],
        "stream": False,
    }

    # 向 Ollama 发送 POST 请求
    response = requests.post(url, json=payload)

    # 如果请求失败，主动抛出错误
    response.raise_for_status()

    # 把 Ollama 返回的 JSON 转成 Python 字典
    data = response.json()

    # Ollama 的回答在 message.content 里
    answer = data["message"]["content"]

    # 返回结果给前端
    return {
        "model": OLLAMA_MODEL,
        "answer": answer,
    }


# =========================
# 8. 流式聊天接口
# =========================

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """
    流式接口：
    Ollama 每生成一小段内容，FastAPI 就立刻 yield 给前端。
    """

    # Ollama chat 接口地址
    url = f"{OLLAMA_BASE_URL}/api/chat"

    # 请求 Ollama 的数据
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": "你是一个有帮助的 AI 助手。"},
            {"role": "user", "content": req.message},
        ],
        "stream": True,
    }

    def generate():
        """
        生成器函数：
        接收 Ollama 一行一行返回的 JSON，
        取出里面的 message.content，
        再一段一段 yield 给前端。
        """

        # stream=True 表示 requests 不要等完整响应结束，而是边接收边处理
        with requests.post(url, json=payload, stream=True) as response:
            # 如果 Ollama 请求失败，直接抛出异常
            response.raise_for_status()

            # iter_lines() 会一行一行读取 Ollama 返回的数据
            for line in response.iter_lines():
                # 跳过空行
                if not line:
                    continue

                # Ollama 每一行都是一个 JSON，需要先解析
                data = json.loads(line.decode("utf-8"))

                # 如果这一行里有 message.content，说明有新生成的文本
                content = data.get("message", {}).get("content", "")

                # 如果 content 有内容，就立刻返回给前端
                if content:
                    print(content, end="", flush=True)
                    yield content

                # done=True 表示模型本次回答结束
                if data.get("done"):
                    break

    # StreamingResponse 会持续读取 generate() 产生的内容
    return StreamingResponse(
        generate(),
        media_type="text/plain; charset=utf-8",
    )


# =========================
# 9. 直接运行 main.py 时启动服务
# =========================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app="main_ollama:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )