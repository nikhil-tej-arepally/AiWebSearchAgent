from serpapi import GoogleSearch
from datetime import datetime
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langchain.agents import create_agent


API_KEY="093fc1990d8a61a0448d14d7c95297a5f8cd4ebd4fe498cf9e18402c14520780"

@tool
def search_web(query: str) -> str:
    """
    searching internet for latest information
    """
    params={
        "engine":"google",
        "q":query,
        "api_key":API_KEY
    }
    results=GoogleSearch(params)
    res=results.get_dict()
    organic_results=res.get("organic_results", [])
    final_results=[]
    for i in organic_results[:3]:
        title=i.get("title", "no title")
        snippet=i.get("snippet", "no snippet")

        final_results.append(
            f"Title: {title}\nSnippet: {snippet}"
        )
    return "\n\n".join(final_results)

@tool
def calculator(expression: str) -> str:
    """
    Evaluate mathematical expression

    """
    try:
        result=eval(expression)
        return f"result: {result}"
    except Exception as e:
        return f"error: {str(e)}"

@tool
def curr_datetime(dummy: str) -> str:
    """
    get current date and time

    """
    return str(datetime.now())

llm=ChatOllama(model="qwen2.5:7b", temperature=0)

agent = create_agent(
    model=llm,
    tools=[search_web, calculator, curr_datetime],
    system_prompt="""
    You are a smart AI assistant with access to multiple tools.

Rules:
- Use calculator for math.
- Use search_web for current events and internet information.
- Use weather_tool for weather questions.
- Use current_date for date/time questions.
- Always answer in English.
- Be concise and accurate.
    """
)
chat_history=[]

print("Type 'quit' to exit from the chat")
while True:

    query = input("You: ")
    if query.lower()=="quit":
        break

    chat_history.append({
        "role":"user",
        "content":query
    })
    response=agent.invoke({
        "messages": chat_history
    })
    final_response=response["messages"][-1].content
    print(f"AI: {final_response}")

    chat_history.append({
        "role": "assistant",
        "content": final_response
    })
