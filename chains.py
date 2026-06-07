from dotenv import load_dotenv

from schemas import AnswerQuestions, ReviseAnswer

load_dotenv()
import datetime

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticToolsParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama

llm = ChatOllama(model="nemotron-3-ultra:cloud")
parser_pydantic = PydanticToolsParser(tools=[AnswerQuestions])
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are expert researcher.
Current time: {time}

1. {first_instruction}
2. Reflect and critique your answer. Be severe to maximize improvement.
3. Recommend search queries to research information and improve your answer.""",
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(time=lambda: datetime.datetime.now().isoformat())

first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer to the user's question."
)

first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestions], tool_choice="AnswerQuestions"
)

revise_instructions = """Revise your previous answer using the new information.
    - You should use the previous critique to add important information to your answer.
        - You MUST include numerical citations in your revised answer to ensure it can be verified.
        - Add a "References" section to the bottom of your answer (which does not count towards the word limit). In form of:
            - [1] https://example.com
            - [2] https://example.com
    - You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words.
"""
revisor = actor_prompt_template.partial(first_instruction=revise_instructions) | llm.bind_tools(
    tools=[ReviseAnswer], tool_choice="ReviseAnswer"
)

if __name__ == "__main__":
    human_message = HumanMessage(
        content="Write about AI-Pwered SOC/ autonmous soc problem domain,"
    )
    chain = (
        first_responder_prompt_template
        | llm.bind_tools(tools=[AnswerQuestions], tool_choice="AnswerQuestions")
        | parser_pydantic
    )
    res = chain.invoke(input={"messages": [human_message]})
    print(res)
