"""Realistic mock Claude API response dicts for ClaudeAdapter tests.

These mirror the actual shape returned by the Anthropic API when extended
thinking is enabled. They do not make network calls.
"""

SIMPLE_RESPONSE = {
    "id": "msg_01",
    "type": "message",
    "role": "assistant",
    "stop_reason": "end_turn",
    "task_description": "Summarize the document",
    "content": [
        {
            "type": "thinking",
            "thinking": (
                "I need to read the document carefully.\n\n"
                "Option A: start from the beginning. Option B: skim first.\n\n"
                "I'll go with option A for thoroughness."
            ),
        },
        {
            "type": "text",
            "text": "The document covers three main topics.",
        },
    ],
}

MULTI_TOOL_RESPONSE = {
    "id": "msg_02",
    "type": "message",
    "role": "assistant",
    "stop_reason": "tool_use",
    "task_description": "Look up account and verify identity",
    "content": [
        {
            "type": "thinking",
            "thinking": "I should look up the account first, then chain into the identity check.",
        },
        {
            "type": "tool_use",
            "name": "account_lookup",
            "input": {"account_id": "ACC-001"},
        },
        {
            "type": "tool_use",
            "name": "identity_verify",
            "input": {"account_id": "ACC-001"},
        },
        {
            "type": "tool_use",
            "name": "compliance_check",
            "input": {"account_id": "ACC-001"},
        },
    ],
}

EXPLORATORY_RESPONSE = {
    "id": "msg_03",
    "type": "message",
    "role": "assistant",
    "stop_reason": "tool_use",
    "task_description": "Find the best FX rate",
    "content": [
        {
            "type": "thinking",
            "thinking": (
                "I'm not sure which provider has the best rate today. "
                "It might be provider A or it could be provider B. "
                "I'll probe provider A first."
            ),
        },
        {
            "type": "tool_use",
            "name": "fx_rate_lookup",
            "input": {"provider": "provider_a"},
        },
    ],
}

FALLBACK_RESPONSE = {
    "id": "msg_04",
    "type": "message",
    "role": "assistant",
    "stop_reason": "end_turn",
    "task_description": "Fetch payment status",
    "content": [
        {
            "type": "thinking",
            "thinking": "I'll use the payment status API.",
        },
        {
            "type": "tool_use",
            "name": "payment_status",
            "input": {"payment_id": "PAY-999"},
        },
        {
            "type": "thinking",
            "thinking": "The first call may have failed. Let me retry.",
        },
        {
            "type": "tool_use",
            "name": "payment_status",
            "input": {"payment_id": "PAY-999", "retry": True},
        },
        {
            "type": "text",
            "text": "Payment status retrieved on second attempt.",
        },
    ],
}

BACKTRACK_RESPONSE = {
    "id": "msg_05",
    "type": "message",
    "role": "assistant",
    "stop_reason": "end_turn",
    "task_description": "Route the payment",
    "content": [
        {
            "type": "thinking",
            "thinking": (
                "I'll use corridor A. Actually, let me reconsider — corridor B "
                "has lower fees. I'll go with corridor B."
            ),
        },
        {
            "type": "text",
            "text": "Routed via corridor B.",
        },
    ],
}

MULTI_THINKING_RESPONSE = {
    "id": "msg_06",
    "type": "message",
    "role": "assistant",
    "stop_reason": "end_turn",
    "task_description": "Compliance and routing decision",
    "content": [
        {
            "type": "thinking",
            "thinking": (
                "First, I need to check compliance rules.\n\n"
                "Option 1: full AML scan. Option 2: quick sanctions check.\n\n"
                "I'll go with full AML scan given the amount."
            ),
        },
        {
            "type": "thinking",
            "thinking": (
                "Now for routing.\n\n"
                "I could use MPesa or I could use Equity Bank.\n\n"
                "I'll choose MPesa for lower fees."
            ),
        },
        {
            "type": "text",
            "text": "Compliance passed. Routing via MPesa.",
        },
    ],
}
