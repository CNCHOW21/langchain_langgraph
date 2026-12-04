from pathlib import Path

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.workspace import Workspace
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

folder = Path(__file__).parent

sorting_hat = Agent(
    name="Sorting Hat",
    # model="openai:gpt-5.5" # 国内无法调通
    model=OpenAIChat(id="gpt-5.5",base_url="https://api.openai-hk.com/v1"), # 官网https://openai-hk.com/v3似乎打不开了，提示积分不足
    tools=[Workspace(root=str(folder), allowed=["read", "list", "search"])],
    instructions=(
        # "Walk the folder, figure out what's there, and propose a clean organization. "
        "Decide the categories yourself. Return a tidy summary, a category breakdown, "
        "and a folder tree."
    ),
    markdown=True,
)

sorting_hat.print_response(f"Inventory and organize {folder}", stream=True)