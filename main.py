# =========================
# 1. 导入项目需要的依赖
# =========================
import json
# os 用来读取环境变量，比如 API_KEY、BASE_URL、MODEL
import os

import uvicorn
# FastAPI 用来创建后端接口服务
from fastapi import FastAPI, HTTPException

# StreamingResponse 用来实现流式输出，也就是边生成边返回
from fastapi.responses import StreamingResponse

# BaseModel 用来定义请求体的数据结构
from pydantic import BaseModel

# load_dotenv 用来加载 .env 文件
from dotenv import load_dotenv

# OpenAI SDK 用来调用 OpenAI 兼容接口
# DeepSeek 和阿里云百炼都支持 OpenAI 兼容格式，所以可以共用这个客户端
from openai import OpenAI


# =========================
# 2. 加载 .env 配置
# =========================

# 从当前运行目录读取 .env 文件
# 例如你在 /workspace 运行 uvicorn main:app --reload，就会优先读取 /workspace/.env
load_dotenv()


# =========================
# 3. 创建 FastAPI 应用
# =========================

# app 是整个 FastAPI 后端应用对象
# 后面的接口都会挂载到这个 app 上
app = FastAPI(title="LLM Chat API")


# =========================
# 4. 定义前端请求的数据格式
# =========================

class ChatRequest(BaseModel):
    # message 表示用户输入的问题
    # 请求示例：{"message": "什么是RAG？"}
    message: str


# =========================
# 5. 读取并选择大模型配置
# =========================

def get_required_env(name: str) -> str:
    """
    这个函数的作用：
    从环境变量中读取必填配置。
    如果配置不存在，就主动报错，方便你快速定位 .env 哪里没写。
    """

    # 根据变量名读取对应的环境变量
    value = os.getenv(name)

    # 如果值为空，说明 .env 里没有配置，或者变量名写错了
    if not value:
        raise HTTPException(
            status_code=500,
            detail=f"缺少环境变量：{name}，请检查 .env 文件",
        )

    # 返回读取到的环境变量值
    return value


def get_llm_config() -> dict:
    """
    这个函数的作用：
    根据 .env 里的 LLM_PROVIDER 选择当前使用 DeepSeek 还是阿里云百炼。

    选择规则：
    LLM_PROVIDER=deepseek -> 使用 DeepSeek 配置
    LLM_PROVIDER=aliyun   -> 使用阿里云百炼配置
    """

    # 读取当前供应商配置
    # 如果 .env 里没写 LLM_PROVIDER，默认使用 deepseek
    provider = os.getenv("LLM_PROVIDER", "deepseek").lower()

    # 如果选择 DeepSeek，就读取 DeepSeek 这一组配置
    if provider == "deepseek":
        return {
            # provider 用来记录当前使用哪个供应商
            "provider": "deepseek",

            # API Key 是访问 DeepSeek 的身份凭证，必须配置
            "api_key": get_required_env("DEEPSEEK_API_KEY"),

            # base_url 是 DeepSeek 的 OpenAI 兼容接口地址
            "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),

            # model 是本次要调用的 DeepSeek 模型
            "model": os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"),
        }

    # 如果选择阿里云百炼，就读取阿里云这一组配置
    if provider == "aliyun":
        return {
            # provider 用来记录当前使用哪个供应商
            "provider": "aliyun",

            # API Key 是访问阿里云百炼的身份凭证，必须配置
            "api_key": get_required_env("DASHSCOPE_API_KEY"),

            # base_url 是阿里云百炼的 OpenAI 兼容接口地址
            # 如果你使用新版业务空间专属域名，建议在 .env 中明确配置 ALIYUN_BASE_URL
            "base_url": os.getenv(
                "ALIYUN_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),

            # model 是本次要调用的阿里云百炼模型
            "model": os.getenv("ALIYUN_MODEL", "qwen-plus"),
        }

    # 如果 LLM_PROVIDER 写错，就主动报错
    raise HTTPException(
        status_code=500,
        detail="LLM_PROVIDER 只能配置为 deepseek 或 aliyun",
    )


# =========================
# 6. 创建 OpenAI 兼容客户端
# =========================

def get_client() -> OpenAI:
    """
    这个函数的作用：
    根据当前供应商配置创建客户端。
    这里虽然类名叫 OpenAI，但请求会发给 config['base_url'] 指向的平台。
    """

    # 获取当前大模型供应商配置
    config = get_llm_config()

    # 创建 OpenAI 兼容客户端
    client = OpenAI(
        # 设置 API Key，用于平台鉴权
        api_key=config["api_key"],

        # 设置接口地址，决定请求发给 DeepSeek 还是阿里云
        base_url=config["base_url"],
    )

    # 返回客户端对象，后续接口会用它调用模型
    return client


# =========================
# 7. 健康检查接口
# =========================

@app.get("/")
def root():
    """
    这个接口的作用：
    快速确认 FastAPI 服务是否启动成功。
    浏览器访问 http://127.0.0.1:8000/ 可以看到返回结果。
    """

    # 获取当前模型配置，用来告诉你现在选择的是哪个平台和模型
    config = get_llm_config()

    # 返回服务状态和当前模型信息
    return {
        "status": "ok",
        "provider": config["provider"],
        "model": config["model"],
    }


# =========================
# 8. 非流式聊天接口
# =========================

@app.post("/chat")
def chat(req: ChatRequest):
    """
    这个接口的作用：
    用户发送问题后，后端等待模型完整生成答案，再一次性返回。
    """

    # 获取当前模型配置
    config = get_llm_config()

    # 创建模型客户端
    client = get_client()

    # 调用大模型的 Chat Completions 接口
    completion = client.chat.completions.create(
        # 指定模型名称
        model=config["model"],

        # messages 表示本轮对话上下文
        messages=[
            # system 设置 AI 的角色和回答风格
            {"role": "system", "content": "你是一个有帮助的 AI 助手。"},

            # user 是用户输入的问题
            {"role": "user", "content": req.message},
        ],
    )

    # 从第一个候选答案中取出完整文本
    answer = completion.choices[0].message.content

    # 返回 JSON 给前端
    return {
        "provider": config["provider"],
        "model": config["model"],
        "answer": answer,
    }


# =========================
# 9. 流式聊天接口
# =========================

@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """
    这个接口的作用：
    用户发送问题后，模型每生成一小段，后端就立刻返回一小段。
    前端可以用它实现类似 ChatGPT 的逐字输出效果。
    """

    # 获取当前模型配置
    config = get_llm_config()

    # 创建模型客户端
    client = get_client()

    # 定义生成器函数，StreamingResponse 会不断读取它 yield 出来的内容
    def generate():
        # 调用大模型接口，并开启 stream=True
        completion = client.chat.completions.create(
            # 指定模型名称
            model=config["model"],

            # messages 表示本轮对话上下文
            messages=[
                # system 设置 AI 的角色和回答风格
                {"role": "system", "content": "你是一个有帮助的 AI 助手。"},

                # user 是用户输入的问题
                {"role": "user", "content": req.message},
            ],

            # 开启流式输出
            stream=True,
        )

        # 遍历模型持续返回的数据块
        for chunk in completion:
            # 有些数据块可能不包含 choices，例如只包含统计信息
            if not chunk.choices:
                continue

            # 取出第一个候选答案的增量内容
            delta = chunk.choices[0].delta

            # 从 delta 中取出本次新生成的文本片段
            content = delta.content

            # 如果本次有文本，就立刻返回给前端
            if content:
                print(content, end="", flush=True)
                yield content
            # if content:
            #     yield f"data: {json.dumps({'content': content}, ensure_ascii=False)}\n\n"

    # 返回流式响应
    return StreamingResponse(
        # generate() 是真正不断产生文本的生成器
        generate(),

        # text/plain 表示返回普通文本流
        media_type="text/plain; charset=utf-8",
    )

if __name__ == '__main__':
    uvicorn.run(app="main:app", host="127.0.0.1", port=8000)