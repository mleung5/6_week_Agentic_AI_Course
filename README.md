# Week 6 - Lab 6: Building an Agentic AI System with LangGraph

Welcome to Lab 6! This is the final lab in the 6-week Agentic AI Course sequence. In this lab, we take the complete system built in the previous labs (Agent Loop + MCP + Evaluation Harness) and re-implement its orchestration layer using **LangGraph**. 

This repository serves as a complete, reproducible instruction guide. By following the steps below, you will be able to run the LangGraph agent, test its resilience to crashes, and evaluate its accuracy against a labeled dataset using a local **Qwen3:8b** model.

---

## 1. Architecture Overview

This lab demonstrates how to transition from an imperative `while`/`for` loop (Lab 4) to a declarative graph-based architecture (LangGraph). 

### The Graph Structure
The core of this lab is the 4-node LangGraph state machine. It handles tool execution, model decision-making, and human-in-the-loop (HITL) fallback. 

[![Four-node LangGraph workflow and edges](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/images/4-node_graph_in_LangGraph.png?raw=true)](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/images/4-node_graph_in_LangGraph.png)

**Routing Logic:**
1. `START` → `model_decision`
2. `model_decision` routes to:
   - `tool_execution` (if the model wants to search the KB)
   - `final_answer` (if the model has enough evidence to answer)
   - `fallback` (if the model escalates or hits max steps)
3. `tool_execution` loops back to `model_decision`
4. `final_answer` routes to `END` or `fallback` (if provenance validation fails)
5. `fallback` routes to `END`

### Docker Architecture
The system consists of multiple services communicating over a Docker network. The `devcontainer` runs the agent and evaluation code, while the `mcp_server` exposes the knowledge base tools. Ollama runs the LLM locally.

[![Lab 6 Docker configuration, containers and persistent volumes](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/images/lab6_docker_configuration.png?raw=true)](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/images/lab6_docker_configuration.png)

| File | Purpose |
| --- | --- |
| [`Dockerfile`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/Dockerfile) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/Dockerfile)) | Builds the development image. |
| [`Dockerfile.mcp`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/Dockerfile.mcp) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/Dockerfile.mcp)) | Builds the MCP server image. |
| [`docker-compose.yml`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/docker-compose.yml) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/docker-compose.yml)) | Defines services, networking and mounts. |
| [`pyproject.toml`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/pyproject.toml) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/pyproject.toml)) | Declares Python dependencies, project metadata and setuptools package discovery. |

---

## 2. File Structure

The project is organized into distinct modules:

```text
week6
    └── lab6
        ├── pyproject.toml
        ├── docker-compose.yml
        ├── Dockerfile
        ├── Dockerfile.mcp
        ├── agent                  # LangGraph implementation
        │   ├── __init__.py
        │   ├── graph_nodes.py     # Node definitions (model_decision, tool_execution, etc.)
        │   ├── graph.py           # Graph definition and edge routing
        │   ├── graph_state.py     # TypedDict State Schema
        │   └── runner.py          # Adapter for the eval harness
        ├── app
        │   └── cli_graph.py       # CLI driver with streaming and HITL support
        ├── data                   # Test tickets
        │   ├── synthetic_tickets.jsonl
        │   └── test_ticket.jsonl
        ├── eval                   # Evaluation harness, graders, and labeled sets
        │   ├── error_analysis.py
        │   ├── graders.py
        │   ├── labeled_set_full.jsonl
        │   ├── labeled_set.jsonl
        │   └── run_eval.py
        ├── mcp_server             # FastMCP server exposing KB lookup
        │   ├── __init__.py
        │   ├── knowledge.py
        │   └── mcp_server.py
        ├── results
        │   └── eval_qwen3_8b.json
        ├── shared
        │   ├── __init__.py
        │   └── schemas.py         # Pydantic models (Ticket, Recommendation)
        └── tests                  # Pytest suite (unit, integration, crash/resume)
            ├── test_crash.py
            ├── test_graph.py
            └── test_schemas.py
```

### Suggested source-reading order

| Source (view or download) | What to study |
| --- | --- |
| [`shared/schemas.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/shared/schemas.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/shared/schemas.py)) | Ticket, knowledge article, tool call and recommendation contracts. |
| [`agent/graph_state.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/agent/graph_state.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/agent/graph_state.py)) | State passed between nodes. |
| [`agent/graph.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/agent/graph.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/agent/graph.py)) | Node registration, conditional edges and graph compilation. |
| [`agent/graph_nodes.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/agent/graph_nodes.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/agent/graph_nodes.py)) | Prompt construction, model invocation, MCP integration, validation and fallback. |
| [`mcp_server/knowledge.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/mcp_server/knowledge.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/mcp_server/knowledge.py)) | Local knowledge base and lookup logic. |
| [`mcp_server/mcp_server.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/mcp_server/mcp_server.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/mcp_server/mcp_server.py)) | FastMCP tool registration and HTTP transport. |
| [`app/cli_graph.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/app/cli_graph.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/app/cli_graph.py)) | CLI, streaming, checkpointing and human-in-the-loop. |
| [`agent/runner.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/agent/runner.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/agent/runner.py)) | Stateless execution and trace collection for evaluation. |
| [`eval/run_eval.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/eval/run_eval.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/eval/run_eval.py)) | Evaluation loop and report generation. |
| [`eval/graders.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/eval/graders.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/eval/graders.py)) | Schema, expected fields, provenance and policy checks. |
| [`eval/error_analysis.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/eval/error_analysis.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/eval/error_analysis.py)) | Failure categorization. |
| [`tests/test_graph.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/tests/test_graph.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/tests/test_graph.py)) | Routing and graph behavior. |
| [`tests/test_schemas.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/tests/test_schemas.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/tests/test_schemas.py)) | Schema validation. |
| [`tests/test_crash.py`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/tests/test_crash.py) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/tests/test_crash.py)) | Crash and failure-related test/debug scenarios. |

---

## 3. Setup & Prerequisites

### Requirements

- Docker and Docker Compose
  
- VS Code (with Dev Containers extension) or a terminal
  
- An internet connection (to pull the Ollama model)
  

### Step-by-Step Launch

**Step 1. Clone the repository:**
   
   ```bash
   
   git clone https://github.com/mleung5/6_week_Agentic_AI_Course.git
   cd 6_week_Agentic_AI_Course/week6/lab6
  ```
   
**Step 2. Start the Docker containers:**
   
   ```bash
   
   docker compose up -d
   ```
   
**Step 3. Verify the Qwen3 Model:**  
   The `ollama-init` service in the `docker-compose.yml` is configured to automatically pull the `qwen3:8b` model when the stack starts. 
   
   However, because the model is ~5GB, it may take a few minutes to download in the background. You can verify the download status by checking the init container logs:
   ```bash
   docker compose logs -f ollama-init
   ```

   Note: If you ever need to manually pull or re-pull the model in the future, you can run: 

   ```bash
   docker compose exec ollama ollama pull qwen3:8b
   ```
   
**Step 4. Access the Dev Container:**  
   Open the folder in VS Code and click "Reopen in Container". 
   

* * *

## 4. Running the Agent (CLI)

The CLI (`app/cli_graph.py`) is the primary entry point. It supports multiple feature flags:

- `--checkpoint`: Enables SQLite persistence (saves state to `checkpoints.db`).
  
- `--hitl`: Enables Human-in-the-Loop. **Note:** This automatically enables SQLite checkpointing, as LangGraph requires a checkpointer to pause for `interrupt()`.
  
- `--stream`: Yields node-by-node execution updates.
  

**Basic Run (Stateless):**

```bash

python -m app.cli_graph --ticket-file data/synthetic_tickets.jsonl --model qwen3:8b
```
**Run with HITL and Streaming (Recommended for debugging):**

```bash

python -m app.cli_graph --ticket-file data/synthetic_tickets.jsonl --model qwen3:8b --hitl --stream
```

* * *

## 5. Testing & Validation

### Validation A: Run the Pytest Suite
We have provided three distinct test suites using `pytest` to validate the system without waiting for slow LLM calls.

```bash
pytest tests -v
```
Example screen shot
[![Reference VS Code terminal screenshot of Lab 6 pytest execution](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/images/lab6_pytest.png?raw=true)](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/images/lab6_pytest.png)

- **`test_schemas.py`**: Validates Pydantic models (e.g., ensuring `urgency` is strictly `low`, `medium`, or `high`).
  
- **`test_graph.py`**: Uses `unittest.mock` to fake LLM responses and tests the graph's routing logic (e.g., ensuring max steps route to fallback).
  
- **`test_crash.py`**: A specialized test that simulates a hard crash mid-graph, proving that LangGraph resumes from a checkpoint instead of restarting from scratch.

Review the collected tests, individual outcomes and final summary. These tests exercise software behavior such as graph routing and schema validation; they complement rather than replace the model evaluation. 

### Validation B: Running the Evaluation Harness

To generate the accuracy metrics, run the evaluation script:

```bash

python -m eval.run_eval qwen3:8b
```

The default input is [`eval/labeled_set.jsonl`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/eval/labeled_set.jsonl) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/eval/labeled_set.jsonl)). The repository also includes [`eval/labeled_set_full.jsonl`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/eval/labeled_set_full.jsonl) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/eval/labeled_set_full.jsonl)); the command above does not automatically select the full set.

Each case is executed using a fresh stateless graph with HITL disabled. Four graders check:

| Grader | Question |
| --- | --- |
| Schema | Is the recommendation structurally valid? |
| Fields | Do the relevant output fields match the labeled expectations? |
| Provenance | Are cited evidence IDs supported by retrieved articles? |
| Policy | Does the recommendation satisfy the expected policy behavior? |

A case passes only if all four graders pass. The harness reports the pass count/rate, average latency, p95 latency and per-case failure reasons. It writes `results/eval_qwen3_8b.json`, replacing an existing report at that path.

Example screen shot
[![Reference VS Code terminal screenshot of Lab 6 evaluation](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/images/lab6_run_eval.png?raw=true)](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/images/lab6_run_eval.png)

Expected result: ~56% pass rate on the 25-ticket labeled set.

Reference report: [`results/eval_qwen3_8b.json`](https://github.com/mleung5/6_week_Agentic_AI_Course/blob/main/week6/lab6/results/eval_qwen3_8b.json) ([download](https://raw.githubusercontent.com/mleung5/6_week_Agentic_AI_Course/main/week6/lab6/results/eval_qwen3_8b.json)).

Analyze failures after the run:

```bash
python -m eval.error_analysis results/eval_qwen3_8b.json
```

The screenshot and committed report are reference artifacts, not a guaranteed score or timing for every machine. Model versions, dependency versions and hardware can affect results. Preserve a copy of the committed report before rerunning if you want to compare it with your own results.


### Validation C: Explore LangGraph features

After the baseline run, try these independently from the development container:

```bash
# Observe node-by-node updates
python -m app.cli_graph --ticket-file data/test_ticket.jsonl --model qwen3:8b --stream

# Persist graph state using SQLite
python -m app.cli_graph --ticket-file data/test_ticket.jsonl --model qwen3:8b --checkpoint

# Pause at the fallback node for human approval when escalation occurs
python -m app.cli_graph --ticket-file data/test_ticket.jsonl --model qwen3:8b --hitl
```

- Streaming uses `graph.astream(..., stream_mode="updates")`; the default run uses `graph.ainvoke(...)`.
- Checkpointing stores graph state in `checkpoints.db`. The CLI derives thread IDs from ticket IDs, so reusing a database and ticket ID can reuse prior state. Use a fresh database for independent experiments (back up existing data first).
- HITL automatically enables SQLite checkpointing. An escalation can pause via `interrupt()` and resume via `Command(resume=...)`. Use an escalation-triggering ticket to observe this behavior; not every ticket will pause.
- Try streaming and HITL separately first. Combined streaming/resume behavior should be validated against your installed LangGraph version.


* * *

## 6. Deep Dive: Lessons & Debugging Notes

During the development of this lab, we encountered several critical pitfalls that are worth documenting for anyone building Agentic AI systems:

### A. The LangGraph `fallback` Bottleneck

In an imperative loop (Lab 4), you can dynamically return different urgency values at the exact moment of failure (e.g., `_fallback(urgency="low")`).  
In LangGraph, all errors flow to a single `fallback_node`. If you hardcode `urgency="medium"` there, you lose the context of *why* the ticket escalated (e.g., a prompt injection vs. a max-step failure).  
**Solution:** We pass the `termination_reason` in the state. The `fallback_node` reads this state to dynamically assign the correct urgency.

### B. Checkpointing & `asyncio` Yielding

When simulating a crash in `test_crash.py`, raising a `RuntimeError` immediately after a node completes can happen *before* the SQLite checkpointer has flushed the state to disk.  
**Solution:** Use `await asyncio.sleep(0.5)` after the node yields to allow the event loop to commit the checkpoint, ensuring the resume logic works.

### C. The `mcp` SDK Dependency Conflict

The `langchain-mcp-adapters` library is currently incompatible with `mcp` version 2.x (which removed `RequestContext`).  
**Solution:** We pinned `"mcp[cli]>=1.9,<2"` in `pyproject.toml`. Furthermore, in version 1.x, the `FastMCP` server requires you to pass `host` and `port` into the constructor, not the `run()` method.

### D. Context Window Efficiency: The Stateless Synthesis Loop
In standard LangGraph and LangChain tutorials, agents are built as chatbots. They maintain a `messages` array (a conversation history) that grows with every tool call and LLM response. If an agent loops 4 times, the LLM is forced to re-read its own previous thoughts, the JSON formatting of previous tool calls, and the entire tool outputs on every single turn.

**Since Lab 1**, our agent architecture has deliberately avoided this pattern, opting instead for a **Stateless Synthesis Loop**. When we ported the system to LangGraph in Lab 6, we preserved this core design and built a clean, purpose-built `AgentState` that tracks only the necessary graph variables (`ticket`, `steps`, `observations`, `decision`, `termination_reason`, and `recommendation`).

**How it works:**
1. Every time `model_decision_node` runs, it ignores past conversation history.
2. It calls `build_prompt(ticket, observations)`, which constructs a brand-new, clean prompt from scratch.
3. It injects only two things: the original ticket description, and the *currently* retrieved knowledge base articles (`observations`).

**Why this is highly efficient:**
- **Zero Token Waste on "Chatter":** The model does not need to see its previous output (`{"action": "tool", "query": "vpn"}`) to know what it did. It only needs to see the *result* of that action (the KB articles). By stripping out the back-and-forth message history, we save hundreds of tokens per loop iteration.
- **Deterministic Context:** By rebuilding the prompt from scratch, we prevent "recency bias" and "context creep." The model is always evaluating the ticket against the *current* state of the evidence, rather than being confused by a long history of previous thoughts.
- **Safeguards against Truncation:** As seen in our debug logs, keeping the prompt stateless means our context length stays consistently around ~2,800 characters (roughly 700 tokens). If we had used a standard chat history, a 4-step loop would easily exceed this and risk hitting the `num_ctx` (8192) truncation limit, which silently breaks the agent's ability to follow instructions.

**The Trade-off:** 
The stateless approach means the model doesn't "remember" what it already searched for. If it searches for "VPN" and gets empty results, it might search for "VPN" again in the next loop. (This is why the `MAX_STEPS` limit and prompt instructions like *"If you have already searched and the evidence is still empty, escalate"* are critical).

### E. Qwen3 Thinking Mode

Qwen3-8b has a "thinking" mode that outputs `<think>` blocks. 

**Thinking Mode (The `<think>` block):** When enabled (which is the default), the model first generates a chain of reasoning inside `<think>...</think>` before giving its final answer. This is meant for **complex tasks** like advanced math, coding, or multi-step logical deduction, where "thinking out loud" leads to much higher accuracy.

**Solution:** We disabled this by explicitly passing `"think": False` in the Ollama payload. If left on, the model consumes massive amounts of context tokens, eventually truncating your system prompt and causing silent agent routing failures.

* * *

## 7. License

This project is created by Michael Leung and is intended for educational purposes as part of the Agentic AI Course. Feel free to fork and reproduce.
