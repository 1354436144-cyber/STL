import os
import unittest
from unittest.mock import patch

import nl2sql4


class TestNl2Sql4(unittest.TestCase):
    def test_nl2sql_returns_none_when_generate_sql_fails(self):
        with patch("nl2sql4.generate_sql", side_effect=RuntimeError("llm timeout")):
            result = nl2sql4.nl2sql("随便问一个问题")

        self.assertIsNone(result)

    def test_get_llm_timeout_uses_safe_default(self):
        with patch.dict(os.environ, {}, clear=True):
            timeout = nl2sql4.get_llm_timeout()

        self.assertGreaterEqual(timeout, 90.0)

    def test_db_config_disables_local_mysql_ssl(self):
        self.assertTrue(nl2sql4.DB_CONFIG.get("ssl_disabled"))
        self.assertNotIn("ssl", nl2sql4.DB_CONFIG)

    def test_parse_sql_list_accepts_markdown_json_block(self):
        raw = """```json
["SELECT * FROM student WHERE status = 0"]
```"""

        sql_list = nl2sql4.parse_sql_list(raw)

        self.assertEqual(sql_list, ["SELECT * FROM student WHERE status = 0"])

    def test_parse_sql_list_accepts_text_around_json_array(self):
        raw = """下面是 SQL：
["SELECT * FROM score WHERE score = 0"]
请执行。"""

        sql_list = nl2sql4.parse_sql_list(raw)

        self.assertEqual(sql_list, ["SELECT * FROM score WHERE score = 0"])


if __name__ == "__main__":
    unittest.main()
