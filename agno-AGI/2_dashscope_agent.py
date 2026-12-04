from agno.agent import Agent
from agno.models.dashscope import DashScope
from dotenv import load_dotenv
load_dotenv()
agent = Agent(
    name="agent-one",
    model=DashScope(id="qwen-plus",
                    temperature=0.5,
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"),
                    markdown=True)
if __name__ == "__main__":
    # --- Sync ---
    agent.print_response("武汉有什么特色的餐馆？")
