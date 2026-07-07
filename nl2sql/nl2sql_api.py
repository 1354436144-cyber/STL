"""
NL2SQL FastAPI 接口层。

这个文件只负责“接口封装”，不重写 NL2SQL 核心逻辑：
- generate_sql(): 自然语言问题 -> SQL 列表
- execute_sql(): SQL 列表 -> MySQL 执行结果
- polish_result(): 查询结果 -> 自然语言回答

这样拆分的好处：
1. nl2sql4.py 继续保留为命令行学习脚本。
2. nl2sql_api.py 专门处理 HTTP 请求和 JSON 响应。
3. 以后排错时，可以区分是“核心逻辑错”还是“接口封装错”。
"""

from fastapi import FastAPI, HTTPException
from openai import APIConnectionError, APITimeoutError
from pydantic import BaseModel

from nl2sql4 import execute_sql, generate_sql, polish_result
import uvicorn

# app 是 FastAPI 应用对象。
# title 会显示在 http://127.0.0.1:8000/docs 的接口文档顶部。
app = FastAPI(title="NL2SQL API")


class Nl2SqlRequest(BaseModel):
    """
    定义 POST /nl2sql/query 接口需要接收的 JSON 格式。

    前端或接口工具应该传：
    {
        "question": "张三的数学成绩是多少？"
    }
    """

    # question 表示用户输入的自然语言问题。
    question: str


@app.get("/")
def root():
    """
    健康检查接口。

    作用：
    先确认 FastAPI 服务是否启动成功，再去测试 NL2SQL 核心接口。
    """

    return {
        "status": "ok",
        "message": "NL2SQL API is running",
    }


def get_sql_type(sql: str) -> str:
    """
    获取一条 SQL 的第一个关键字。

    示例：
    "select * from students" -> "SELECT"
    " DELETE FROM students" -> "DELETE"
    """

    # strip() 去掉 SQL 前后的空格和换行，避免 " SELECT" 这种情况判断失败。
    sql = sql.strip()

    # 如果 SQL 是空字符串，直接返回空字符串，避免 split()[0] 报错。
    if not sql:
        return ""

    # split() 按空格切分，取第一个单词；upper() 转大写，方便统一判断。
    return sql.split()[0].upper()


def validate_select_only(sql_list: list[str]) -> None:
    """
    SQL 安全校验：当前接口只允许 SELECT 查询。

    为什么要拦截：
    NL2SQL 是让大模型生成 SQL，大模型可能生成 DELETE、UPDATE、DROP 等危险语句。
    学习阶段先只开放查询，避免误删或误改 MySQL 数据。
    """

    if not sql_list:
        raise HTTPException(
            status_code=400,
            detail="大模型没有生成 SQL，请换一种问法再试。",
        )

    for sql in sql_list:
        sql_type = get_sql_type(sql)

        if sql_type != "SELECT":
            raise HTTPException(
                status_code=400,
                detail=f"当前接口只允许 SELECT 查询，不允许执行 {sql_type} 操作",
            )


def format_rows(result, columns: list[str]) -> list[dict]:
    """
    把 pymysql 查询结果转换成前端更容易使用的字典列表。

    原始结果通常长这样：
    (("张三", 95), ("李四", 88))

    转换后长这样：
    [
        {"name": "张三", "score": 95},
        {"name": "李四", "score": 88}
    ]
    """

    # 如果没有列名，说明没有可格式化的查询结果。
    if not columns or result is None:
        return []

    rows = []
    for row in result:
        # zip(columns, row) 会把字段名和一行数据配对：
        # ["name", "score"] + ("张三", 95) -> ("name", "张三"), ("score", 95)
        row_dict = dict(zip(columns, row))
        rows.append(row_dict)

    return rows


@app.post("/nl2sql/query")
def query_nl2sql(req: Nl2SqlRequest):
    """
    核心 NL2SQL 查询接口。

    请求流：
    用户问题 -> 生成 SQL -> 安全校验 -> 执行 MySQL -> 润色回答 -> 返回 JSON
    """

    # strip() 去掉用户输入前后的空格，避免空字符串或全空格问题。
    question = req.question.strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="question 不能为空",
        )

    try:
        # Step 1: 让大模型根据自然语言问题生成 SQL 列表。
        sql_list = generate_sql(question)

        # Step 2: 先检查 SQL 是否安全，确认只包含 SELECT。
        validate_select_only(sql_list)

        # Step 3: 执行 SQL，拿到查询结果和列名。
        result, columns = execute_sql(sql_list)

        # Step 4: 取最后一条 SQL，用于判断 SQL 类型和生成自然语言回答。
        last_sql = sql_list[-1]
        rows = format_rows(result, columns)

        # Step 5: 让大模型把查询结果润色成用户更容易读懂的中文回答。
        answer = polish_result(
            question,
            last_sql,
            result,
            columns,
        )

        # Step 6: 返回结构化 JSON，方便前端展示，也方便你调试。
        return {
            "question": question,
            "sql_list": sql_list,
            "sql_type": get_sql_type(last_sql),
            "columns": columns,
            "rows": rows,
            "answer": answer,
        }

    except HTTPException:
        # 如果是我们主动抛出的接口错误，比如危险 SQL，直接原样返回。
        raise

    except APITimeoutError:
        # 大模型接口响应太慢时返回 504，表示“上游服务超时”。
        raise HTTPException(
            status_code=504,
            detail="大模型请求超时，请稍后重试，或在 .env 中调大 LLM_TIMEOUT_SECONDS。",
        )

    except APIConnectionError as e:
        # 网络、代理、SSL 等连接层问题统一归到大模型连接失败。
        raise HTTPException(
            status_code=502,
            detail=f"大模型连接失败，请检查网络、代理、base_url 和 API Key：{e}",
        )

    except Exception as e:
        # 其他错误统一转成 500，常见原因包括：
        # 1. 大模型没有返回合法 JSON
        # 2. MySQL 没启动、账号密码错误、表不存在
        # 3. SQL 语法错误
        raise HTTPException(
            status_code=500,
            detail=f"NL2SQL 执行失败：{e}",
        )
if __name__ == '__main__':
    uvicorn.run(app='nl2sql_api:app', host='127.0.0.1', port=8000, reload=True)
