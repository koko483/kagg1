"""Official Kaggle Name That LLM constants, label maps, and sibling cliques."""

from __future__ import annotations

from typing import Dict, List

# Exact 18 official competition labels (order is canonical across all OOF/test arrays)
VALID_LABELS: List[str] = [
    # OpenAI (5)
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    # Google (4)
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    # Anthropic (5)
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    # Qwen (1)
    "qwen3.8-max",
    # ZAI (2)
    "glm-5.3",
    "glm-5.3-flash",
    # Moonshot AI (1)
    "kimi-k3",
]

NUM_CLASSES: int = len(VALID_LABELS)
LABEL_TO_ID: Dict[str, int] = {label: idx for idx, label in enumerate(VALID_LABELS)}
ID_TO_LABEL: Dict[int, str] = {idx: label for idx, label in enumerate(VALID_LABELS)}

MODEL_TO_PROVIDER: Dict[str, str] = {
    "gpt-5.5": "OpenAI",
    "gpt-5.6-luna": "OpenAI",
    "gpt-5.6-sol": "OpenAI",
    "gpt-5.6-terra": "OpenAI",
    "gpt-6-astra": "OpenAI",
    "gemini-3.1-pro-preview": "Google",
    "gemini-3.6-flash": "Google",
    "gemini-3.7-flash": "Google",
    "gemini-3.8-flash": "Google",
    "claude-fable-5": "Anthropic",
    "claude-opus-4-6": "Anthropic",
    "claude-opus-4-8": "Anthropic",
    "claude-opus-5": "Anthropic",
    "claude-sonnet-5": "Anthropic",
    "qwen3.8-max": "Qwen",
    "glm-5.3": "ZAI",
    "glm-5.3-flash": "ZAI",
    "kimi-k3": "Moonshot AI",
}

# Hard sibling cliques where ~80%+ of remaining errors occur after family separation
SIBLING_CLIQUES: Dict[str, List[str]] = {
    "openai_56": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "openai_all": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "claude_opus": ["claude-opus-4-6", "claude-opus-4-8", "claude-opus-5"],
    "claude_all": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "zai_glm": ["glm-5.3", "glm-5.3-flash"],
}

KAGGLE_TEST_PATH = "/kaggle/input/competitions/name-that-llm/test.csv"
KAGGLE_TRAIN_PATH = "/kaggle/input/competitions/name-that-llm/train.csv"
SUBMISSION_FILENAME = "submission.parquet"
