import pymysql

DB_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': '123456',
    'database': 'student_info_management_system',
    'charset': 'utf8mb4',
    'ssl': None
}

try:
    conn = pymysql.connect(**DB_CONFIG)
    print("✅ 数据库连接成功")
    cursor = conn.cursor()
    cursor.execute("SELECT 1")
    print("测试查询结果:", cursor.fetchone())
    conn.close()
except Exception as e:
    print("❌ 连接失败:", e)