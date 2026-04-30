import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
# Direct imports to bypass the broken langchain.agents wrapper
from langchain.agents import create_react_agent
from langchain.agents.agent import AgentExecutor 
from langchain_core.prompts import PromptTemplate

from src.tools import get_tools
from src.prompts import SYSTEM_PROMPT

load_dotenv()

def build_agent():
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    tools = get_tools()

    # Your custom SYSTEM_PROMPT + ReAct logic
    template = SYSTEM_PROMPT + """
    
    TOOLS:
    ------
    You have access to the following tools:
    {tools}

    To use a tool, please use the following format:
    
    Thought: Do I need to use a tool? Yes
    Action: the action to take, should be one of [{tool_names}]
    Action Input: the input to the action
    Observation: the result of the action

    When you have a response for the user, or if you do not need to use a tool, you MUST use the format:

    Thought: Do I need to use a tool? No
    Final Answer: [your response here]

    Begin!

    Question: {input}
    Thought: {agent_scratchpad}
    """

    prompt = PromptTemplate.from_template(template)

    # Construct the ReAct agent
    agent = create_react_agent(llm, tools, prompt)

    # Create the executor using the direct import
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True, 
        handle_parsing_errors=True
    )

    return agent_executor