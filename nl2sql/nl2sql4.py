"""
NL2SQL V4：支持完整的增删改查操作
改进：支持 SELECT / INSERT / UPDATE / DELETE 所有 SQL 操作
"""
import os
import json
from pathlib import Path

import pymysql
from openai import APIConnectionError, APITimeoutError, DefaultHttpxClient, OpenAI
from dotenv import load_dotenv
# ========== 加载 .env ==========
# 当前 py 文件所在目录：.../agent_examples/nl2sql
# CURRENT_DIR = Path(__file__).resolve().parent
# # 上一级目录：.../agent_examples
# PARENT_DIR = CURRENT_DIR.parent
# # .env 文件路径：.../agent_examples/.env
# ENV_PATH = PARENT_DIR / ".env"
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"  #可以直接这样写
load_dotenv(ENV_PATH)


def get_llm_timeout() -> float:
    """
    读取大模型请求超时时间。

    默认给 120 秒，是因为 qwen3.7-plus 在长 Prompt 场景下可能超过 30 秒。
    如果 .env 里配置 LLM_TIMEOUT_SECONDS，就优先使用 .env 的值。
    """

    raw_timeout = os.getenv("LLM_TIMEOUT_SECONDS", "120")
    try:
        timeout = float(raw_timeout)
    except ValueError:
        return 120.0

    return max(timeout, 30.0)


def create_llm_client() -> OpenAI:
    """
    创建 OpenAI 兼容客户端。

    trust_env=False 的作用：
    不读取 Windows 系统代理，避免本地代理导致请求超时或 SSL 异常。
    """

    return OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
        base_url=os.getenv("ALIYUN_BASE_URL"),
        timeout=get_llm_timeout(),
        max_retries=0,
        http_client=DefaultHttpxClient(trust_env=False),
    )


# ========== LLM 配置 ==========
client = create_llm_client()
MODEL = os.getenv("ALIYUN_MODEL")


def call_llm(prompt: str) -> str:
    """调用 LLM 并返回纯文本"""
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return completion.choices[0].message.content


# ========== 数据库配置 ==========
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '123456',
    'database': 'student_info_management_system',
    'charset': 'utf8mb4',
    # 本地 MySQL 不需要 SSL；显式关闭，避免 Python/Windows 证书异常。
    'ssl_disabled': True
}

SCHEMA = """
数据库中有两张表：

1. -- student_info_management_system.student 定义123

CREATE TABLE `student` (
  `id` int NOT NULL AUTO_INCREMENT COMMENT '自增主键',
  `student_id` varchar(20) COLLATE utf8mb4_general_ci NOT NULL COMMENT '学生编号',
  `class_id` int DEFAULT NULL COMMENT '班级编号',
  `student_name` varchar(50) COLLATE utf8mb4_general_ci DEFAULT NULL COMMENT '学生姓名',
  `hometown` varchar(50) COLLATE utf8mb4_general_ci DEFAULT NULL COMMENT '籍贯',
  `graduate_school` varchar(50) COLLATE utf8mb4_general_ci DEFAULT NULL COMMENT '毕业院校',
  `major` varchar(50) COLLATE utf8mb4_general_ci DEFAULT NULL COMMENT '专业',
  `enrollment_date` date DEFAULT NULL COMMENT '入学时间',
  `graduation_date` date DEFAULT NULL COMMENT '毕业时间',
  `education` varchar(50) COLLATE utf8mb4_general_ci DEFAULT NULL COMMENT '学历',
  `consult_id` varchar(20) COLLATE utf8mb4_general_ci DEFAULT NULL COMMENT '顾问编号',
  `age` int DEFAULT NULL COMMENT '年龄',
  `sex` varchar(8) COLLATE utf8mb4_general_ci DEFAULT NULL COMMENT '性别',
  `status` int DEFAULT NULL COMMENT '是否逻辑删除 0正常 1删除',
  PRIMARY KEY (`id`),
  UNIQUE KEY `student_id` (`student_id`),
  KEY `class_id` (`class_id`),
  CONSTRAINT `student_ibfk_1` FOREIGN KEY (`class_id`) REFERENCES `classes` (`id`)
) ENGINE=InnoDB AUTO_INCREMENT=3051 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;

2. -- student_info_management_system.score 定义

CREATE TABLE `score` (
  `id` int NOT NULL AUTO_INCREMENT COMMENT '自增主键',
  `student_id` varchar(20) COLLATE utf8mb4_general_ci NOT NULL COMMENT '学生编号',
  `exam_round` int NOT NULL COMMENT '考试序次',
  `score` int DEFAULT NULL COMMENT '分数',
  `status` int DEFAULT NULL,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB AUTO_INCREMENT=7151 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general

关系：一个学生有多条成绩记录（一对多）
查询时需要用 student_id 关联两张表。
"""

EXAMPLES = """
示例 1：
问题：查询成绩为 0 的学生和考试信息
SQL：SELECT st.student_id, st.student_name, st.class_id, st.age, st.sex, sc.exam_round, sc.score FROM student st JOIN score sc ON st.student_id = sc.student_id WHERE sc.score = 0 AND st.status = 0

示例 2：
问题：查询学生编号为 S001 的所有成绩
SQL：SELECT st.student_id, st.student_name, sc.exam_round, sc.score FROM student st JOIN score sc ON st.student_id = sc.student_id WHERE st.student_id = 'S001' AND st.status = 0

示例 3：
问题：查询成绩最高的 10 名学生
SQL：SELECT st.student_id, st.student_name, sc.exam_round, sc.score FROM student st JOIN score sc ON st.student_id = sc.student_id WHERE st.status = 0 ORDER BY sc.score DESC LIMIT 10

示例 4：
问题：统计每个学生的平均成绩
SQL：SELECT st.student_id, st.student_name, AVG(sc.score) AS avg_score FROM student st JOIN score sc ON st.student_id = sc.student_id WHERE st.status = 0 GROUP BY st.student_id, st.student_name
"""


def parse_sql_list(raw: str) -> list[str]:
    """
    解析大模型返回的 SQL JSON 数组。

    大模型有时会返回：
    ```json
    ["SELECT ..."]
    ```

    也可能在 JSON 前后加解释文字。
    这里统一抽取第一个 JSON 数组再解析。
    """

    cleaned = raw.strip()
    cleaned = cleaned.replace("```json", "").replace("```", "").strip()

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"大模型没有返回 JSON 数组：{raw}")

    json_text = cleaned[start : end + 1]
    sql_list = json.loads(json_text)

    if isinstance(sql_list, str):
        return [sql_list]
    if not isinstance(sql_list, list):
        raise ValueError("大模型返回的 JSON 不是数组")

    return sql_list


def generate_sql(question: str) -> list[str]:
    prompt = f"""
你是一个 MYSQL 专家。根据用户的问题、数据库表结构和示例，生成对应的 SQL 语句。

数据库表结构：
{SCHEMA}

示例：
{EXAMPLES}

用户问题：{question}

要求：
1. 只返回 JSON 格式的 SQL 字符串数组，不要其他解释
2. 根据意图生成合适的 SQL（SELECT 查询、INSERT 插入、UPDATE 更新、DELETE 删除）
3. 如果涉及多步操作，在数组中放多条 SQL
4. 只能使用 student 和 score 表，不要使用 students、scores 或不存在的字段
5. 如果需要关联表，使用 student.student_id = score.student_id

示例（返回 JSON 数组）：
["SELECT st.student_id, st.student_name, sc.exam_round, sc.score FROM student st JOIN score sc ON st.student_id = sc.student_id WHERE sc.score = 0 AND st.status = 0"]

["SELECT st.student_id, st.student_name, AVG(sc.score) AS avg_score FROM student st JOIN score sc ON st.student_id = sc.student_id WHERE st.status = 0 GROUP BY st.student_id, st.student_name"]
"""

    raw = call_llm(prompt).strip()
    return parse_sql_list(raw)


def execute_sql(sql_list: list[str]):
    """
    遍历执行 SQL 数组
    - SELECT: 返回最后一条查询的结果和列名
    - INSERT/UPDATE/DELETE: 返回受影响的行数并自动提交
    """
    conn = pymysql.connect(**DB_CONFIG)
    try:
        last_results, last_columns = None, []

        for s in sql_list:
            with conn.cursor() as cursor:
                cursor.execute(s)
                sql_type = s.strip().upper().split()[0]

                if sql_type == 'SELECT':
                    last_results = cursor.fetchall()
                    last_columns = [desc[0] for desc in cursor.description] if cursor.description else []
                else:
                    conn.commit()
                    affected = cursor.rowcount
                    last_results = affected
                    last_columns = None

        return last_results, last_columns
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ========== 新增：结果润色 ==========
def polish_result(question: str, sql: str, results: tuple, columns: list) -> str:

    prompt = f"""
你是一个友好的助手。根据用户的问题、执行的 SQL 和查询结果，尝试对结果进一步分析或总结。

用户问题：{question}
执行的 SQL：{sql}
列名：{columns}
查询结果：{results}

要求：
1. 500字以内简洁、自然的中文回答
2. 不要解释 SQL 或技术细节
3. 直接告诉用户答案

"""
    return call_llm(prompt).strip()


def nl2sql(question: str):
    try:
        print(f"用户问题：{question}")

        sql_list = generate_sql(question)
        print(f"生成的 SQL：{sql_list}")

        result, columns = execute_sql(sql_list)

        # 以最后一条 SQL 的类型决定如何展示结果
        last_sql = sql_list[-1]
        sql_type = last_sql.strip().upper().split()[0]

        if sql_type == 'SELECT':
            print(f"查询结果：{result}")
            answer = polish_result(question, last_sql, result, columns)
            print(f"AI 回答：{answer}")
        else:
            affected_rows = result
            op_names = {'INSERT': '插入', 'UPDATE': '更新', 'DELETE': '删除'}
            op_name = op_names.get(sql_type, '执行')
            print(f"成功{op_name}，影响 {affected_rows} 行数据")
            answer = f"已成功{op_name} {affected_rows} 行数据。"
            print(f"AI 回答：{answer}")

        return result
    except (APITimeoutError, APIConnectionError) as e:
        print(f"大模型调用失败：{e}")
        return None
    except ValueError as e:
        print(f"SQL 校验失败：{e}")
        return None
    except Exception as e:
        print(f"执行失败：{e}")
        return None


if __name__ == '__main__':
    # 正常查询
    # nl2sql("浩天和思锦谁的数学成绩更好，差多少分他们？")
    #
    # print("\n" + "=" * 50 + "\n")
    #
    # # 复杂查询（润色效果更明显）
    # nl2sql("数学成绩最高和最低的学生是谁？")
    #
    # print("\n" + "=" * 50 + "\n")

    # 测试危险操作（会被拦截）
    nl2sql("帮我查询一下考试作弊导致成绩归0 的同学的相关考试信息和个人信息")
