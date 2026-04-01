# final_agent.py
# Final Capstone Agent – Autonomous Memory-Augmented AI Agent
# Fully integrated: RAG + planning + execution + self-evaluation + memory

import os
import re
from datetime import datetime
from openai import OpenAI
from pinecone import Pinecone
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Literal

# ── Configuration ──
openai_client = OpenAI()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
INDEX_NAME = "rag-day43-index"  # Your Phase 3 index
index = pc.Index(INDEX_NAME)

# LLMs
general_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
planner_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
evaluator_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

# ── Tools ──
@tool
def search_my_documents(query: str) -> str:
    """Search your personal knowledge base."""
    try:
        resp = openai_client.embeddings.create(model="text-embedding-3-small", input=[query])
        q_vec = resp.data[0].embedding
        results = index.query(vector=q_vec, top_k=5, include_metadata=True)
        if not results.matches:
            return "No relevant documents found."
        chunks = []
        for i, match in enumerate(results.matches, 1):
            text = match.metadata.get("text", "")
            source = match.metadata.get("source", "unknown")
            chunks.append(f"[{i}] From {source}:\n{text}")
        return "\n\n".join(chunks)
    except Exception as e:
        return f"RAG error: {str(e)}"

@tool
def python_executor(code: str) -> str:
    """Execute safe Python code."""
    try:
        local = {}
        exec(code, {"__builtins__": {}}, local)
        return str(local.get("result", "Executed"))
    except Exception as e:
        return f"Error: {e}"

@tool
def current_time() -> str:
    """Current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

tools = [search_my_documents, python_executor, current_time]

# ── Create tool-enabled executor ──
memory = MemorySaver()
executor_agent = create_react_agent(
    model=general_llm,
    tools=tools,
    checkpointer=memory
)

# ── State ──
class AgentState(TypedDict):
    messages: Annotated[list, "append"]
    goal: str
    plan: list[str]
    current_step: str
    completed_steps: Annotated[list[str], "append"]
    evaluation: str
    score: float
    needs_revision: bool
    iteration: int

# ── Nodes ──
def planner_node(state: AgentState):
    goal = state["goal"]
    progress = "\n".join(state.get("completed_steps", [])) or "None"
    
    prompt = f"""
Expert autonomous AI assistant.

Goal: {goal}

Progress:
{progress}

Decompose into 6–10 concrete subtasks.
Order logically.

Respond with numbered list only.
"""
    response = planner_llm.invoke([HumanMessage(content=prompt)])
    plan_text = response.content.strip()
    
    steps = []
    for line in plan_text.split("\n"):
        line = line.strip()
        if line and line[0].isdigit() and ". " in line:
            steps.append(line.split(". ", 1)[1].strip())
    
    next_step = steps[0] if steps else "Goal complete"
    
    return {
        "messages": [AIMessage(content=f"PLAN:\n{plan_text}")],
        "plan": steps,
        "current_step": next_step
    }

def executor_node(state: AgentState):
    step = state["current_step"]
    if step == "Goal complete":
        return {"messages": [AIMessage(content="All steps completed! Final report ready.")]}
    
    inputs = {"messages": state["messages"] + [HumanMessage(content=f"Execute: {step}\nUse tools as needed.")]}
    
    result = executor_agent.invoke(inputs)
    new_messages = result["messages"]
    
    final_msg = new_messages[-1].content if new_messages else "No output"
    
    remaining = state.get("plan", [])
    if remaining and remaining[0] == step:
        remaining = remaining[1:]
    
    return {
        "messages": [AIMessage(content=f"RESULT:\n{final_msg}")],
        "completed_steps": [step],
        "plan": remaining,
        "current_step": remaining[0] if remaining else "Goal complete"
    }

def evaluator_node(state: AgentState):
    goal = state["goal"]
    messages = state["messages"]
    
    prompt = f"""
Goal: {goal}

Current progress:
{messages[-10:]}

Score 1–10 on accuracy, completeness, clarity, tool use.
If <8, suggest improvements.
"""
    response = evaluator_llm.invoke([HumanMessage(content=prompt)])
    eval_text = response.content.strip()
    
    score_match = re.search(r"(\d+(\.\d+)?)", eval_text)
    score = float(score_match.group(1)) if score_match else 7.0
    
    needs_revision = score < 8.0
    
    return {
        "messages": [AIMessage(content=f"EVALUATION:\n{eval_text}")],
        "evaluation": eval_text,
        "score": score,
        "needs_revision": needs_revision,
        "iteration": state.get("iteration", 0) + 1
    }

def should_continue(state: AgentState) -> Literal["plan", END]:
    if state["current_step"] == "Goal complete":
        return END
    if state.get("iteration", 0) >= 25:
        return END
    return "plan"

# ── Build complete agent graph ──
workflow = StateGraph(AgentState)

workflow.add_node("plan", planner_node)
workflow.add_node("execute", executor_node)
workflow.add_node("evaluate", evaluator_node)

workflow.set_entry_point("plan")

workflow.add_edge("plan", "execute")
workflow.add_edge("execute", "evaluate")
workflow.add_edge("evaluate", "plan")

workflow.add_conditional_edges(
    "evaluate",
    should_continue,
    {"plan": "plan", END: END}
)

memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "final_capstone_agent"}}

def main():
    print("An Autonomous Memory-Augmented AI Agent – Final Version")
    print("=" * 80)
    print("Your complete capstone agent is ready!")
    print("Enter any goal — it will plan, execute, evaluate, and improve autonomously.\n")
    
    goal = input("Your goal: ").strip()
    if not goal:
        goal = "Explain RAG using my documents and create a simple implementation plan."
    
    print(f"\nGoal: {goal}")
    print("Agent starting...\n")
    
    inputs = {
        "messages": [HumanMessage(content=f"New goal: {goal}")],
        "goal": goal,
        "completed_steps": [],
        "iteration": 0
    }
    
    try:
        for event in graph.stream(inputs, config, stream_mode="values"):
            if "messages" in event:
                last = event["messages"][-1]
                print(f"{last.content}\n")
    except KeyboardInterrupt:
        print("\nAgent paused. State saved.")
    
    print("\n" + "="*80)
    print("Agent complete! Ready for final evaluation (Day 84).")
    print("="*80)

if __name__ == "__main__":
    main()

