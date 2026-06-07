from typing import Literal
from langchain_core.messages import AIMessage,ToolMessage,HumanMessage
from langgraph.graph import END,START,StateGraph,MessagesState
from chains import first_responder, revisor
from tool_executor import execute_tools
MAX_ITERATIONS = 2
def draft_node(state:MessagesState):
    response=first_responder.invoke(input={"messages": state["messages"]})
    return {"messages":[response]}

def revise_node(state:MessagesState):
    response=revisor.invoke(input={"messages": state["messages"]})
    return {"messages":[response]}

def event_loop(state:MessagesState)->Literal["execute_tools", END]:
    count_tool_visits = sum(
        isinstance(item,ToolMessage) for item in state["messages"]
    )
    if count_tool_visits<MAX_ITERATIONS:
        return "execute_tools"
    else:
        return END
graph = StateGraph(MessagesState)
graph.add_node("draft", draft_node) 
graph.add_node("revise",revise_node)
graph.add_node("execute_tools", execute_tools)   
graph.add_edge(START, "draft")
graph.add_edge("draft","execute_tools")
graph.add_edge("execute_tools","revise")
graph.add_conditional_edges("revise", event_loop, {"execute_tools": "execute_tools", END: END})

builder_graph = graph.compile()

if __name__ == "__main__":
    print("hello world")
    res = builder_graph.invoke(input={"messages":[HumanMessage(content="Write about AI-Powered SOC/ autonomous soc problem domain,")]})
    print(res["messages"][-1])