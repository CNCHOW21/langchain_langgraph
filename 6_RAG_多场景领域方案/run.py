from rag_engine import MultiSceneRAG
from logger import logger
if __name__ == "__main__":
    rag = MultiSceneRAG()

    while True:
        query = input("\n请输入您的问题（输入 'quit' 退出）: ")
        if query.lower() == 'quit':
            break
        answer = rag.query(query)
        logger.info(f"✅ 答案:\n{answer}\n")