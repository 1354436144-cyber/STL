import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
import httpx
from openai import APITimeoutError

import nl2sql_api
from nl2sql_api import format_rows, get_sql_type, validate_select_only


class TestNl2SqlApiHelpers(unittest.TestCase):
    def test_get_sql_type_returns_first_keyword_uppercase(self):
        self.assertEqual(get_sql_type("  select * from students"), "SELECT")

    def test_format_rows_converts_tuple_rows_to_dict_rows(self):
        result = (("张三", 95), ("李四", 88))
        columns = ["name", "score"]

        rows = format_rows(result, columns)

        self.assertEqual(
            rows,
            [
                {"name": "张三", "score": 95},
                {"name": "李四", "score": 88},
            ],
        )

    def test_validate_select_only_rejects_delete_sql(self):
        with self.assertRaises(HTTPException) as context:
            validate_select_only(["DELETE FROM students WHERE name = '张三'"])

        self.assertEqual(context.exception.status_code, 400)
        self.assertIn("DELETE", context.exception.detail)

    def test_query_returns_504_when_llm_times_out(self):
        request = httpx.Request("POST", "https://example.com/chat/completions")
        timeout_error = APITimeoutError(request=request)
        client = TestClient(nl2sql_api.app)

        with patch("nl2sql_api.generate_sql", side_effect=timeout_error):
            response = client.post(
                "/nl2sql/query",
                json={"question": "查询成绩为 0 的学生"},
            )

        self.assertEqual(response.status_code, 504)
        self.assertIn("大模型请求超时", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
