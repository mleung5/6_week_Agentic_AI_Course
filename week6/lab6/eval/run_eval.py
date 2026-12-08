import json
import time
import sys
import asyncio
import httpx
from pathlib import Path

# Ensure the project root is in the path so we can import from 'agents' and 'eval'
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from agent.runner import run_graph_with_trace
from eval.graders import grade_schema, grade_fields, grade_provenance, grade_policy

def load_cases(path: str) -> list:
    cases = []
    with open(path) as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if "case_id" in obj:
                    cases.append(obj)
    return cases

async def run_eval(model: str, labeled_set_path: str = "eval/labeled_set.jsonl"):
    cases = load_cases(labeled_set_path)
    results = []

    # Connect to the MCP server ONCE for the whole evaluation
    print("Connecting to MCP Server at http://mcp_server:8000/mcp...")
    async with httpx.AsyncClient() as http_client:
        async with streamable_http_client("http://mcp_server:8000/mcp", http_client=http_client) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                print("MCP Session initialized.\n")

                for case in cases:
                    start = time.time()
                    try:
                        # Run the async agent loop
                        rec, trace = await run_graph_with_trace(case["ticket"], model)
                        elapsed = time.time() - start

                        # Extract retrieved IDs from the trace
                        retrieved = set(trace.get("retrieved_ids", []))

                        # Run the 4 graders
                        g_schema = grade_schema(rec)
                        g_fields = grade_fields(rec, case["expected"])
                        g_prov = grade_provenance(rec, retrieved)
                        g_policy = grade_policy(rec, case["expected"])

                        passed = all(g["pass"] for g in [g_schema, g_fields, g_prov, g_policy])

                        results.append({
                            "case_id": case["case_id"],
                            "pass": passed,
                            "latency_s": round(elapsed, 2),
                            "reasons": [g["reason"] for g in [g_schema, g_fields, g_prov, g_policy] if not g["pass"]],
                        })
                    except Exception as e:
                        results.append({
                            "case_id": case["case_id"],
                            "pass": False,
                            "latency_s": round(time.time() - start, 2),
                            "reasons": [f"exception:{type(e).__name__}:{e}"],
                        })

    # Calculate metrics
    passed = sum(1 for r in results if r["pass"])
    total = len(results)
    latencies = [r["latency_s"] for r in results]
    avg_latency = round(sum(latencies) / len(latencies), 2)
    
    return {
        "model": model,
        "pass_rate": round(passed / total, 3) if total > 0 else 0.0,
        "passed": passed,
        "total": total,
        "avg_latency_s": avg_latency,
        "p95_latency_s": sorted(latencies)[int(0.95 * len(latencies)) - 1] if latencies else 0,
        "results": results,
    }

if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "qwen3:8b"
    
    print(f"Running evaluation against {model_name}...")
    
    # Run the async event loop
    out = asyncio.run(run_eval(model_name))
    
    Path("results").mkdir(exist_ok=True)
    fname = f"results/eval_{model_name.replace(':', '_')}.json"
    
    with open(fname, "w") as f:
        json.dump(out, f, indent=2)
        
    print(f"\nmodel={out['model']}  pass={out['passed']}/{out['total']} ({out['pass_rate']*100:.1f}%)  avg_latency={out['avg_latency_s']}s  p95={out['p95_latency_s']}s")
    print(f"Results written to {fname}")