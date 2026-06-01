# Workflow Diagram

```mermaid
flowchart TD
    User["User"] --> UI["Gradio Interface"]
    UI --> Input["User Prompt"]
    Input --> State["LangGraph State: messages"]
    State --> Assistant["Assistant Node: LLM + bound tools"]
    Assistant --> Decision{"Tool calls needed?"}
    Decision -- "Yes" --> ToolNode["ToolNode"]
    ToolNode --> Wiki["Wikipedia API Tool"]
    ToolNode --> Weather["Weather API Tool"]
    ToolNode --> Currency["Currency API Tool"]
    ToolNode --> Calculator["Custom Python Budget Calculator"]
    Wiki --> ToolResults["Tool Results"]
    Weather --> ToolResults
    Currency --> ToolResults
    Calculator --> ToolResults
    ToolResults --> State
    State --> Assistant
    Decision -- "No" --> Final["Final AI Response"]
    Final --> UI
    UI --> User
    State <--> Memory["LangGraph Checkpointer: MemorySaver by thread_id"]
```
