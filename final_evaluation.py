# final_evaluation.py
# Final 50-task evaluation for your autonomous agent

import os
import json
import time
from datetime import datetime
from langchain_core.messages import HumanMessage

# Import your final agent
try:
    from final_agent import graph, config
    print("Final agent loaded.")
except ImportError:
    print("final_agent.py not found!")
    exit()

# ── 50 Tasks ──
evaluation_tasks = [
    "Summarize my Phase 3 RAG notes.",
    "Explain embeddings from my documents.",
    "What is LangGraph according to my notes?",
    "Write a Python factorial function.",
    "Current date and time?",
    "Plan a 3-day AI study schedule.",
    "Compare ReAct vs Plan-and-Execute.",
    "Generate first 10 Fibonacci numbers.",
    "Why is memory important in agents?",
    "Suggest 3 agent project ideas.",
    # ... (add the full 50 from previous Day 84 code)
    # For brevity, use the same list as in previous response
]

# Extend to 50
evaluation_tasks = (evaluation_tasks * 6)[:50]

def run_evaluation():
    print("Final Capstone Evaluation – 50 Tasks")
    print("=" * 80)
    
    results = []
    successful = 0
    total = len(evaluation_tasks)
    
    start_time = time.time()
    
    for i, task in enumerate(evaluation_tasks, 1):
        print(f"\nTask {i}/{total}: {task}")
        print("-" * 60)
        
        try:
            task_config = {"configurable": {"thread_id": f"eval_{i}"}}
            inputs = {
                "messages": [HumanMessage(content=f"Goal: {task}")],
                "goal": task,
                "completed_steps": [],
                "iteration": 0
            }
            
            task_start = time.time()
            final_output = ""
            
            for event in graph.stream(inputs, task_config, stream_mode="values"):
                if "messages" in event:
                    last = event["messages"][-1]
                    if last.content:
                        print(last.content)
                        final_output += last.content + "\n"
            
            task_time = time.time() - task_start
            print(f"\nCompleted in {task_time:.1f}s")
            
            verdict = input("\nSuccess? (y/n): ").strip().lower()
            success = verdict == "y"
            if success:
                successful += 1
            
            results.append({
                "task": task,
                "success": success,
                "time": round(task_time, 1)
            })
        
        except Exception as e:
            print(f"Error: {e}")
            results.append({"task": task, "success": False})
    
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print(f"Success: {successful}/{total} ({successful/total*100:.1f}%)")
    print(f"Total time: {total_time/60:.1f} minutes")
    
    final_success = successful >= 45
    print(f"BINARY SUCCESS: {'YES' if final_success else 'NO'}")
    
    if final_success:
        print("\nCAPSTONE COMPLETE — ELITE ACHIEVEMENT!")
    
    # Save report
    with open("final_evaluation_report.json", "w") as f:
        json.dump({
            "date": datetime.now().isoformat(),
            "results": results,
            "summary": {"successful": successful, "total": total}
        }, f, indent=2)

if __name__ == "__main__":
    run_evaluation()

