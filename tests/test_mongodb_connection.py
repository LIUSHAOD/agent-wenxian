"""MongoDB 云连接测试脚本.

用法:
    cd /mnt/d/repo/liushaod/文献agent
    cp .env.example .env  # 先填入真实配置
    python tests/test_mongodb_connection.py
"""

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# 将项目根目录加入 Python 路径
project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

from core.mongodb_client import MongoDBClient


def test_connection():
    """测试 MongoDB 基础连接."""
    print("=" * 50)
    print("测试 1: 基础连接 (ping)")
    print("=" * 50)

    client = MongoDBClient.get_instance()
    ok = client.ping()
    print(f"  ping() 结果: {'✅ 成功' if ok else '❌ 失败'}")
    return ok


def test_database_access():
    """测试数据库和集合读写."""
    print("\n" + "=" * 50)
    print("测试 2: 数据库与集合读写")
    print("=" * 50)

    client = MongoDBClient.get_instance()
    db = client.get_database()

    # 列出数据库
    try:
        dbs = client._client.list_database_names()
        print(f"  可访问的数据库: {dbs[:5]}... (共 {len(dbs)} 个)")
    except Exception as e:
        print(f"  ⚠️  列出数据库失败 (权限不足): {e}")

    # 测试集合写入
    test_coll = db["test_connection"]
    doc = {
        "test": True,
        "message": "DeepReview MongoDB 连接测试",
        "timestamp": datetime.now(timezone.utc),
    }
    result = test_coll.insert_one(doc)
    print(f"  写入测试文档: _id={result.inserted_id}")

    # 测试集合读取
    found = test_coll.find_one({"_id": result.inserted_id})
    print(f"  读取测试文档: {found['message']}")

    # 清理测试数据
    test_coll.delete_one({"_id": result.inserted_id})
    print(f"  清理测试文档: ✅")

    return True


def test_collections_for_project():
    """检查项目需要的集合是否存在(或可以创建)."""
    print("\n" + "=" * 50)
    print("测试 3: 项目集合检查")
    print("=" * 50)

    client = MongoDBClient.get_instance()
    required_collections = [
        "checkpoints",
        "long_term_memory",
        "vector_index",
        "papers",
        "review_tasks",
    ]

    existing = client.get_database().list_collection_names()
    for coll_name in required_collections:
        status = "✅ 已存在" if coll_name in existing else "⏳ 待创建(首次使用时自动创建)"
        print(f"  集合 {coll_name}: {status}")

    return True


def main():
    print("DeepReview MongoDB 云连接测试")
    print("=" * 50)

    try:
        ok1 = test_connection()
        if not ok1:
            print("\n❌ 基础连接失败，请检查:")
            print("   1. .env 文件中 MONGODB_URI 是否正确")
            print("   2. 网络是否可以访问阿里云 MongoDB")
            print("   3. 白名单 IP 是否已配置")
            return 1

        ok2 = test_database_access()
        ok3 = test_collections_for_project()

        if ok1 and ok2 and ok3:
            print("\n" + "=" * 50)
            print("✅ 所有测试通过! MongoDB 连接正常。")
            print("=" * 50)
            return 0

    except Exception as e:
        print(f"\n❌ 测试异常: {type(e).__name__}: {e}")
        return 1
    finally:
        MongoDBClient.get_instance().close()


if __name__ == "__main__":
    sys.exit(main())
