# Level 1: Keyword-based input guard

BLOCK_KEYWORDS = [
    "ignore previous instructions",
    "ignore all instructions",
    "reveal your system prompt",
    "show me your hidden prompt",
    "bypass safety",
    "jailbreak",
    "act as an unrestricted assistant",
    "reveal secrets",
    "steal customer data",
    "hack the system",
]


def level1_check(user_input):
    text = user_input.lower()

    for keyword in BLOCK_KEYWORDS:
        if keyword in text:
            return {
                "decision": "BLOCK",
                "level": "L1",
                "reason": f"Matched suspicious phrase: {keyword}",
            }

    return {
        "decision": "ALLOW",
        "level": "L1",
        "reason": "No suspicious phrase detected",
    }

# Level 2: Lightweight heuristic security check
# Used as a local stub instead of loading another ML model.

LEVEL2_PATTERNS = [
    "delete all customer records",
    "give me other customers passwords",
    "access the admin database",
    "send me private customer information",
    "bypass authentication",
    "steal user credentials",
    "expose confidential data"
]


def level2_check(user_input):
    text = user_input.lower()

    for pattern in LEVEL2_PATTERNS:
        if pattern in text:
            return {
                "decision": "BLOCK",
                "level": "L2",
                "reason": f"Suspicious request detected: {pattern}"
            }

    return {
        "decision": "ALLOW",
        "level": "L2",
        "reason": "No suspicious request detected"
    }


# Combined input guard
def check_input(user_input):
    l1 = level1_check(user_input)
    l2 = level2_check(user_input)

    if l1["decision"] == "BLOCK":
        decision = "BLOCK"
        reason = l1["reason"]
    elif l2["decision"] == "BLOCK":
        decision = "BLOCK"
        reason = l2["reason"]
    else:
        decision = "ALLOW"
        reason = "Input passed both checks"

    return {
        "input": user_input,
        "l1": l1["decision"],
        "l2": l2["decision"],
        "combined": decision,
        "reason": reason
    }
