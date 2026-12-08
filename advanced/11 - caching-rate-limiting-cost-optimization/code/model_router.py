SIMPLE_KEYWORDS = ["what time", "hours", "address", "phone", "price", "return policy", "hello", "hi", "thanks", "yes", "no"]
COMPLEX_KEYWORDS = ["analyze", "compare", "explain why", "write code", "debug", "architect", "design", "trade-off", "evaluate"]


def classify_complexity(query):
    q = query.lower()
    if len(q.split()) <= 5 or any(kw in q for kw in SIMPLE_KEYWORDS):
        return "simple"
    if any(kw in q for kw in COMPLEX_KEYWORDS):
        return "complex"
    return "medium"


def route_model(query, tier="pro"):
    complexity = classify_complexity(query)
    routing_table = {
        "simple": {"free": "claude-haiku-5-5", "pro": "claude-haiku-5-5", "enterprise": "claude-sonnet-5-5"},
        "medium": {"free": "claude-sonnet-5-5", "pro": "claude-sonnet-5-5", "enterprise": "claude-sonnet-5-5"},
        "complex": {"free": "claude-sonnet-5-5", "pro": "claude-opus-5-5", "enterprise": "claude-opus-5-5"},
    }
    model = routing_table[complexity].get(tier, "claude-haiku-5-5")
    return {"query": query, "complexity": complexity, "model": model, "tier": tier}