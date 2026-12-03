import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,  # 输出级别：DEBUG < INFO < WARNING < ERROR < CRITICAL
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger(__name__)

# 打印不同等级日志
# logger.debug("调试信息")
# logger.info("普通信息")
# logger.warning("警告")
# logger.error("错误")
# logger.critical("严重错误")
