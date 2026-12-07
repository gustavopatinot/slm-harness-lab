"""
`slm_harness` — Laboratorio Educativo de Agent Harness Engineering para Small LMs.
==================================================================================

Ecuación fundamental:
    Agente = Small Language Model (Cerebro probabilístico) + Harness (Cuerpo determinista)
"""

from .benchmark import format_benchmark_markdown, run_comparative_benchmark
from .engine import BaseSLMEngine, GenerationResult, HuggingFaceSLMEngine, ScriptedMockSLMEngine
from .guardrails import GuardrailDecision, HarnessGuardrails
from .harness import AgentHarness, HarnessRunResult, TraceEvent, run_bare_slm
from .memory import EpisodicNote, HarnessMemory
from .tools import ToolRegistry, ToolSpec, build_default_catalog_tools, safe_math_eval
from .verifier import (
    ActionVerifier,
    FinalAnswerAction,
    ToolCallAction,
    VerificationOutcome,
    extract_first_json_object,
)

__all__ = [
    "ActionVerifier",
    "AgentHarness",
    "BaseSLMEngine",
    "EpisodicNote",
    "FinalAnswerAction",
    "GenerationResult",
    "GuardrailDecision",
    "HarnessGuardrails",
    "HarnessMemory",
    "HarnessRunResult",
    "HuggingFaceSLMEngine",
    "ScriptedMockSLMEngine",
    "ToolCallAction",
    "ToolRegistry",
    "ToolSpec",
    "TraceEvent",
    "VerificationOutcome",
    "build_default_catalog_tools",
    "extract_first_json_object",
    "format_benchmark_markdown",
    "run_bare_slm",
    "run_comparative_benchmark",
    "safe_math_eval",
]
