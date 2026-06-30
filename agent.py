import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain.agents import create_agent
import requests

load_dotenv()


@tool
def calculator(expression: str) -> str:
    """Evaluates a math expression. Use this for any calculation."""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for information about a topic. Returns a summary."""
    try:
        url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": 1
        }
        response = requests.get(url, params=params)
        data = response.json()
        
        if not data["query"]["search"]:
            return "No results found."
        
        page_title = data["query"]["search"][0]["title"]
        
        # Get the summary of that page
        summary_params = {
            "action": "query",
            "prop": "extracts",
            "exintro": True,
            "explaintext": True,
            "titles": page_title,
            "format": "json"
        }
        summary_response = requests.get(url, params=summary_params)
        summary_data = summary_response.json()
        
        pages = summary_data["query"]["pages"]
        page = list(pages.values())[0]
        extract = page.get("extract", "No summary available.")
        
        return f"Wikipedia summary for '{page_title}': {extract[:800]}"
        
    except Exception as e:
        return f"Error searching Wikipedia: {e}"


llm = ChatAnthropic(
    model="claude-sonnet-4-6",
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

tools = [calculator, search_wikipedia]
agent = create_agent(llm, tools)


def ask_agent(question: str):
    print(f"\nQuestion: {question}")
    print("="*50)
    
    response = agent.invoke({
        "messages": [{"role": "user", "content": question}]
    })
    
    final_message = response["messages"][-1]
    print(f"\nFinal Answer: {final_message.content}")


if __name__ == "__main__":
    print("Research Agent — ask me anything (type 'quit' to exit)")
    while True:
        question = input("\nYour question: ")
        if question.lower() == "quit":
            break
        ask_agent(question)