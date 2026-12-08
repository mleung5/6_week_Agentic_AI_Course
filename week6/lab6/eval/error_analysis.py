import json
import sys
from collections import Counter

def categorize(reason: str) -> str:
    """Maps the raw failure reason to a high-level category."""
    if reason.startswith("missing_fields") or reason.startswith("invalid_urgency"):
        return "schema"
    if "should_have_escalated" in reason:
        return "under_escalation"
    if "should_not_have_escalated" in reason:
        return "over_escalation"
    if reason.startswith("category:"):
        return "wrong_category"
    if reason.startswith("urgency:"):
        return "wrong_urgency"
    if reason.startswith("unsupported_ids"):
        return "hallucinated_source"
    if reason.startswith("policy:"):
        return "policy_violation"
    if reason.startswith("exception:"):
        return "exception"
    return "other"

def analyze(path: str):
    with open(path) as f:
        data = json.load(f)
        
    failures = [r for r in data["results"] if not r["pass"]]
    
    # 1. Count failure categories
    categories = Counter()
    for r in failures:
        # A single case can fail multiple graders, so we count every reason
        for reason in r["reasons"]:
            categories[categorize(reason)] += 1
            
    print(f"\n=============================================")
    print(f"model={data['model']}  failures={len(failures)}/{data['total']}")
    print(f"=============================================\n")
    
    if not failures:
        print("No failures to analyze. The agent passed all cases!")
        return

    # 2. Print category summary
    print("Failure categories:")
    for cat, n in categories.most_common():
        print(f"  {cat:20s}: {n}")
        
    # 3. Print individual case details
    print("\nCases by category:")
    for r in failures:
        cats = [categorize(reason) for reason in r["reasons"]]
        print(f"  {r['case_id']}: {', '.join(cats)}")
        
        # Print the specific reasons for this case
        for reason in r["reasons"]:
            print(f"      - {reason}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m eval.error_analysis <path_to_results.json>")
        sys.exit(1)
        
    path = sys.argv[1]
    analyze(path)