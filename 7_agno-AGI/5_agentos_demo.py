from turtledemo.sorting_animate import instructions1

from agno.agent import Agent
from agno.models.dashscope import DashScope
from agno.os import AgentOS
from agno.team import Team
from dotenv import load_dotenv

load_dotenv()

father_agent = Agent(
    name="刘舟",
    role="father",
    model=DashScope(id="qwen-plus",
                    temperature=0.5,
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"),
    markdown=True)

daughter_agent = Agent(
    name="蛇巳",
    role="daughter",
    model=DashScope(id="qwen-plus",
                    temperature=0.5,
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"),
    markdown=True)

multiply_agent = Team(
                name="多智能体",
                model=DashScope(id="qwen-plus",
                                temperature=0.5,
                                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"),
                members=[father_agent, daughter_agent],
                markdown=True,
                description="爸爸和女儿的智能体",
                instructions=["请严格按照父女关系进行对话"],
                respond_directly=True,
                determine_input_for_members=False,
                show_members_responses=True,
)

agent_os = AgentOS(
    id="agent-os",
    description="agentOS测试",
    teams=[multiply_agent]
)
app = agent_os.get_app()

if __name__ == '__main__':
    agent_os.serve(app="5_agentos_demo:app", reload=True)