# Agentic Travel Assistant

This project implements a minimal agentic AI application for the assignment using LangChain, LangGraph, external tools/APIs, checkpointed memory, and Gradio.

## Use case

The assistant helps users make travel decisions. It can research a destination, check current weather, convert currencies, and calculate simple budgets during a multi-turn conversation.

## Tools

| Tool | Type | Purpose |
| --- | --- | --- |
| `wikipedia_search` | External API | Destination/topic background through Wikipedia REST API |
| `get_weather` | External API | Current weather through wttr.in |
| `convert_currency` | External API | Exchange rates through Frankfurter API |
| `budget_calculator` | Custom Python tool | Safe arithmetic for trip budgets |

This exceeds the minimum requirement of 3 tools, includes at least 2 external API tools, and includes 1 custom Python tool.

## LangGraph workflow

The graph has:

- `AgentState`: stores the message list as graph state.
- `assistant` node: calls the LLM with tool bindings.
- `tools` node: executes selected tools through LangGraph `ToolNode`.
- Conditional routing: if the LLM returns tool calls, the graph routes to `tools`; otherwise it ends.
- Final response flow: tool results return to `assistant`, which generates the final answer.
- Memory/checkpointing: `MemorySaver` stores checkpoints by `thread_id`.

## Graph state vs memory

Graph state is the data passed between nodes during a run. In this project, the state is the conversation message list.

Memory is persisted checkpoint data across runs. LangGraph checkpointing stores the state under a session/thread id, so later prompts in the same Gradio session can continue from earlier context.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Add your OpenAI API key to `.env`.

## Run

```bash
python app.py
```

Open the local Gradio URL printed in the terminal.

## Example interactions

Try these prompts in the same session:

1. `I want to visit Paris next week. Give me quick background and current weather.`
2. `Convert 800 USD to EUR and estimate a 4-day budget if hotel is 120 EUR per night and food is 45 EUR per day.`
3. `Based on what we discussed, summarize my plan and mention any weather advice.`

The third prompt demonstrates memory because it depends on previous turns.

## Files

- `app.py`: complete Gradio + LangGraph application
- `requirements.txt`: Python dependencies
- `.env.example`: environment variable template
- `workflow_diagram.md`: Mermaid workflow diagram
