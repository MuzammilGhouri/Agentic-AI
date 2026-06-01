import ast
import operator
import os
from datetime import datetime
from typing import Annotated, TypedDict

import gradio as gr
import requests
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


load_dotenv()


SYSTEM_PROMPT = """You are a practical travel planning assistant.
You help users plan trips by combining destination research, weather, currency
conversion, and basic budgeting. Use tools whenever current facts, calculations,
or outside data would make the answer better. After using tools, produce a clear
final response and briefly mention which tools helped."""

REQUEST_HEADERS = {
    "User-Agent": "AgenticTravelAssistant/1.0 (student-project; contact@example.com)"
}


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for concise background information about a place or topic."""
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + query.strip().replace(" ", "_")
    try:
        response = requests.get(url, headers=REQUEST_HEADERS, timeout=10)
        if response.status_code == 404:
            return f"No Wikipedia summary found for {query}."
        response.raise_for_status()
        data = response.json()
        title = data.get("title", query)
        extract = data.get("extract", "No summary available.")
        link = data.get("content_urls", {}).get("desktop", {}).get("page", "")
        return f"{title}: {extract}\nSource: {link}"
    except requests.RequestException as error:
        return f"Wikipedia search failed for {query}: {error}"


@tool
def get_weather(city: str) -> str:
    """Get current weather for a city using the wttr.in external weather API."""
    url = f"https://wttr.in/{city}"
    params = {"format": "j1"}
    try:
        response = requests.get(url, params=params, headers=REQUEST_HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
        current = data["current_condition"][0]
        area = data["nearest_area"][0]["areaName"][0]["value"]
        country = data["nearest_area"][0]["country"][0]["value"]
        temp_c = current["temp_C"]
        feels_c = current["FeelsLikeC"]
        condition = current["weatherDesc"][0]["value"]
        humidity = current["humidity"]
        wind = current["windspeedKmph"]
        return (
            f"Weather in {area}, {country}: {condition}, {temp_c} C "
            f"(feels like {feels_c} C), humidity {humidity}%, wind {wind} km/h."
        )
    except (requests.RequestException, KeyError, IndexError) as error:
        return f"Weather lookup failed for {city}: {error}"


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert money using the Frankfurter external exchange-rate API."""
    base = from_currency.upper().strip()
    target = to_currency.upper().strip()
    if base == target:
        return f"{amount:.2f} {base} = {amount:.2f} {target}"
    url = "https://api.frankfurter.app/latest"
    params = {"amount": amount, "from": base, "to": target}
    try:
        response = requests.get(url, params=params, headers=REQUEST_HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
        converted = data["rates"][target]
        date = data["date"]
        return f"{amount:.2f} {base} = {converted:.2f} {target} using rates dated {date}."
    except (requests.RequestException, KeyError) as error:
        return f"Currency conversion failed for {base} to {target}: {error}"


SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_math(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPERATORS:
        return SAFE_OPERATORS[type(node.op)](_eval_math(node.left), _eval_math(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPERATORS:
        return SAFE_OPERATORS[type(node.op)](_eval_math(node.operand))
    raise ValueError("Only arithmetic expressions are allowed.")


@tool
def budget_calculator(expression: str) -> str:
    """Custom Python tool for safe arithmetic budget calculations."""
    try:
        parsed = ast.parse(expression, mode="eval")
        result = _eval_math(parsed)
        return f"{expression} = {result:.2f}"
    except (SyntaxError, ValueError, ZeroDivisionError) as error:
        return f"Budget calculation failed for {expression}: {error}"


TOOLS = [wikipedia_search, get_weather, convert_currency, budget_calculator]


def build_graph():
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.2,
    ).bind_tools(TOOLS)

    def assistant_node(state: AgentState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = llm.invoke(messages)
        return {"messages": [response]}

    def route_tools(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("assistant", assistant_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.set_entry_point("assistant")
    graph.add_conditional_edges("assistant", route_tools, {"tools": "tools", END: END})
    graph.add_edge("tools", "assistant")
    return graph.compile(checkpointer=MemorySaver())


APP_GRAPH = build_graph()


def message_to_text(message: BaseMessage) -> str:
    if isinstance(message.content, list):
        return "\n".join(str(item) for item in message.content)
    return str(message.content)


def chat(user_message: str, history: list[dict], thread_id: str):
    if not user_message.strip():
        return history, ""

    config = {"configurable": {"thread_id": thread_id or "default"}}
    result = APP_GRAPH.invoke(
        {"messages": [HumanMessage(content=user_message)]},
        config=config,
    )

    messages = result["messages"]
    last_user_index = max(
        index
        for index, message in enumerate(messages)
        if message.type == "human" and message.content == user_message
    )
    current_turn = messages[last_user_index + 1 :]

    tool_outputs = []
    for message in current_turn:
        if message.type == "tool":
            tool_outputs.append(f"Tool used: {message.name}\n{message_to_text(message)}")

    final_answer = next(
        message_to_text(message)
        for message in reversed(current_turn)
        if message.type == "ai" and not getattr(message, "tool_calls", None)
    )
    assistant_message = final_answer
    if tool_outputs:
        assistant_message = "\n\n".join([*tool_outputs, final_answer])
    history = [
        *history,
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": assistant_message},
    ]
    return history, ""


def clear_chat():
    return [], f"session-{datetime.now().strftime('%Y%m%d-%H%M%S')}"


with gr.Blocks(title="Agentic Travel Assistant") as demo:
    gr.Markdown("# Agentic Travel Assistant")
    gr.Markdown(
        "Ask about destinations, weather, exchange rates, or budgets. "
        "The LangGraph workflow routes to tools when needed and remembers the session."
    )
    thread_id = gr.Textbox(value="demo-session", label="Thread / session id")
    chatbot = gr.Chatbot(label="Conversation", height=520)
    prompt = gr.Textbox(
        label="Prompt",
        placeholder="Example: Plan a 3-day trip to Tokyo. Check weather and convert 500 USD to JPY.",
    )
    with gr.Row():
        send = gr.Button("Send", variant="primary")
        clear = gr.Button("New session")

    prompt.submit(chat, [prompt, chatbot, thread_id], [chatbot, prompt])
    send.click(chat, [prompt, chatbot, thread_id], [chatbot, prompt])
    clear.click(clear_chat, outputs=[chatbot, thread_id])


if __name__ == "__main__":
    demo.launch()
