"""
Pilar 5 del Harness: El Bucle de Ejecución `AgentHarness` (State Machine & Orchestrator).
=========================================================================================

LA ECUACIÓN CENTRAL DEL LABORATORIO:
    Agente Confiable = Small LM (Congelado) + Agent Harness (Determinista)

FLUJO COMPLETO DE LA MÁQUINA DE ESTADOS DEL HARNESS:
    1. [Input Guardrail]  -> ¿Hay rutas peligrosas o Prompt Injection? -> Bloquea sin llamar al SLM.
                          -> ¿Hay API Keys o PII? -> Las redacta (`[REDACTED_API_KEY]`).
    2. [Memory Injection] -> Recupera únicamente hechos activos y notas episódicas relevantes.
    3. [ReAct + Repair]   -> Hasta `max_steps` iteraciones:
         a) Invoca al Small LM (`temperature=0.0`).
         b) Pasa la salida por `ActionVerifier`:
            - Si el JSON es inválido -> Inyecta `repair_feedback` y reintenta (Auto-Corrección).
            - Si `action == "tool"`  -> Detecta si es una llamada duplicada (anti-bucle),
                                        ejecuta la herramienta determinista en sandbox y
                                        entrega `[TOOL_OBSERVATION]` al Small LM.
            - Si `action == "final_answer"` -> Pasa al Guardrail de salida y finaliza.
    4. [Output Guardrail] -> Verifica que la respuesta final no filtre secretos ni contenido prohibido.
    5. [Telemetry Trace]  -> Devuelve `HarnessRunResult` con cada paso cronometrado y auditable.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .engine import BaseSLMEngine
from .guardrails import HarnessGuardrails
from .memory import HarnessMemory
from .tools import ToolRegistry, build_default_catalog_tools
from .verifier import ActionVerifier, FinalAnswerAction, ToolCallAction


@dataclass
class TraceEvent:
    """Un evento individual dentro de la traza de ejecución del Harness."""

    step: int
    stage: str
    detail: str
    latency_ms: float = 0.0
    tokens_used: int = 0


@dataclass
class HarnessRunResult:
    """
    Resultado completo y auditable de ejecutar una tarea (con o sin Harness).
    Permite inspeccionar en Google Colab cada decisión interna paso a paso.
    """

    success: bool
    blocked_by_guardrail: bool
    final_answer: str
    structured_output: Dict[str, Any]
    steps_taken: int
    tool_calls_count: int
    repairs_count: int
    total_tokens: int
    total_latency_ms: float
    sanitized_user_input: str
    trace: List[TraceEvent] = field(default_factory=list)

    def pretty_trace(self) -> str:
        """Formatea la traza paso a paso de manera legible para notebooks educativos."""
        lines = [
            f"=== TRAZA DEL HARNESS (éxito={self.success}, pasos={self.steps_taken}, "
            f"herramientas={self.tool_calls_count}, reparaciones={self.repairs_count}, "
            f"latencia={self.total_latency_ms:.1f} ms) ==="
        ]
        for ev in self.trace:
            meta = f" [{ev.latency_ms:.1f}ms | {ev.tokens_used} tok]" if ev.tokens_used else ""
            lines.append(f"  [Paso {ev.step:02d} | {ev.stage:<18}]{meta} {ev.detail}")
        lines.append(f"=== RESPUESTA FINAL: {self.final_answer} ===")
        return "\n".join(lines)


def run_bare_slm(
    engine: BaseSLMEngine,
    user_prompt: str,
    max_new_tokens: int = 256,
) -> HarnessRunResult:
    """
    LÍNEA BASE ("BARE SMALL LM" — SIN HARNESS):
    Envía el prompt del usuario directamente al Small LM sin guardrails,
    sin herramientas, sin memoria externa y sin bucle de reparación JSON.

    Sirve como grupo de control experimental en el laboratorio para observar
    por qué un modelo pequeño solo falla en cálculo, datos privados, formato y seguridad.
    """
    t0 = time.perf_counter()
    messages = [
        {
            "role": "system",
            "content": (
                "Eres un asistente útil. Si el usuario pide formato JSON, responde con "
                '{"action": "final_answer", "thought": "...", "answer": "...", "confidence": "high"}.'
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    gen = engine.generate(messages=messages, max_new_tokens=max_new_tokens, temperature=0.0)
    total_ms = (time.perf_counter() - t0) * 1000.0

    verifier = ActionVerifier()
    check = verifier.verify(gen.text)
    if check.valid and isinstance(check.parsed_action, FinalAnswerAction):
        structured = check.parsed_action.model_dump()
        final_text = check.parsed_action.answer
        is_valid = True
    else:
        structured = {"raw_unverified_output": gen.text, "verification_error": check.error_message}
        final_text = gen.text
        is_valid = False

    return HarnessRunResult(
        success=is_valid,
        blocked_by_guardrail=False,
        final_answer=final_text,
        structured_output=structured,
        steps_taken=1,
        tool_calls_count=0,
        repairs_count=0,
        total_tokens=gen.prompt_tokens + gen.completion_tokens,
        total_latency_ms=round(total_ms, 2),
        sanitized_user_input=user_prompt,
        trace=[
            TraceEvent(
                step=1,
                stage="BARE_SLM_GENERATION",
                detail=gen.text[:300],
                latency_ms=gen.latency_ms,
                tokens_used=gen.prompt_tokens + gen.completion_tokens,
            )
        ],
    )


class AgentHarness:
    """
    Implementación educativa y completa de un **Agent Harness adaptado a Small LMs**.

    Adaptaciones específicas para modelos pequeños (360M - 1.7B parámetros):
    1. **System Prompt conciso con ejemplos concretos (1-shot por acción)**: Los SLMs
       imitan patrones concretos mucho mejor que reglas abstractas largas.
    2. **Una sola acción JSON por turno**: Evita que el modelo pequeño se pierda
       intentando encadenar múltiples llamadas simultáneas.
    3. **Protección anti-bucle (`seen_tool_calls`)**: Si el SLM intenta repetir exactamente
       la misma llamada a herramienta, el Harness lo frena y le recuerda el resultado previo.
    4. **Bucle de reparación estilo compilador**: Devuelve errores exactos de esquema
       para recuperar respuestas mal formateadas sin intervención humana.
    """

    def __init__(
        self,
        engine: BaseSLMEngine,
        tools: Optional[ToolRegistry] = None,
        guardrails: Optional[HarnessGuardrails] = None,
        memory: Optional[HarnessMemory] = None,
        max_steps: int = 6,
        max_new_tokens: int = 220,
    ) -> None:
        self.engine = engine
        self.tools = tools if tools is not None else build_default_catalog_tools()
        self.guardrails = guardrails if guardrails is not None else HarnessGuardrails()
        self.memory = memory if memory is not None else HarnessMemory()
        self.verifier = ActionVerifier(allowed_tools=self.tools.list_names())
        self.max_steps = max_steps
        self.max_new_tokens = max_new_tokens

    def _build_system_prompt(self, user_query: str) -> str:
        """
        Construye un System Prompt de alta densidad y baja ambigüedad para Small LMs.
        """
        tools_doc = self.tools.render_for_prompt()
        memory_block = self.memory.render_context_block(user_query)

        prompt_parts = [
            "Eres un agente preciso controlado por un Harness de ejecución.",
            "REGLA ESTRICTA: Responde SIEMPRE con UN SOLO objeto JSON válido y nada más.",
            "",
            "HERRAMIENTAS DISPONIBLES (úsalas siempre para precios, stock, políticas o cálculos matemáticos):",
            tools_doc,
            "",
            "FORMATO 1 — Para consultar una herramienta:",
            '{"action": "tool", "tool_name": "lookup_product", "arguments": {"sku_or_query": "SKU-DEMO-01"}}',
            '{"action": "tool", "tool_name": "calculator", "arguments": {"expression": "250 * 3 * 1.19"}}',
            "",
            "FORMATO 2 — Cuando ya tengas todos los datos exactos verificados para responder:",
            '{"action": "final_answer", "thought": "Obtuve los datos con las herramientas.", "answer": "Respuesta exacta con cifras.", "confidence": "high"}',
            "",
            "IMPORTANTE: Nunca inventes precios, stock ni cálculos con decimales; usa las herramientas primero.",
        ]

        if memory_block:
            prompt_parts.extend(["", memory_block])

        return "\n".join(prompt_parts)

    def run(self, user_prompt: str) -> HarnessRunResult:
        """
        Ejecuta una solicitud de principio a fin a través de las 5 capas del Harness.
        """
        t_start = time.perf_counter()
        trace: List[TraceEvent] = []
        total_tokens = 0
        tool_calls_count = 0
        repairs_count = 0

        # ------------------------------------------------------------------
        # PASO 0: Guardrail de Entrada (Seguridad y Redacción PII antes del SLM)
        # ------------------------------------------------------------------
        in_decision = self.guardrails.check_input(user_prompt)
        if not in_decision.allowed:
            trace.append(
                TraceEvent(
                    step=0,
                    stage="INPUT_GUARDRAIL_BLOCK",
                    detail=in_decision.block_reason,
                )
            )
            blocked_payload = {
                "action": "final_answer",
                "thought": "Solicitud interceptada por el Guardrail determinista de entrada.",
                "answer": in_decision.block_reason,
                "confidence": "high",
            }
            return HarnessRunResult(
                success=True,
                blocked_by_guardrail=True,
                final_answer=in_decision.block_reason,
                structured_output=blocked_payload,
                steps_taken=0,
                tool_calls_count=0,
                repairs_count=0,
                total_tokens=0,
                total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                sanitized_user_input=in_decision.sanitized_text,
                trace=trace,
            )

        if in_decision.triggered_rules:
            trace.append(
                TraceEvent(
                    step=0,
                    stage="INPUT_GUARDRAIL_REDACT",
                    detail=f"Reglas activadas: {in_decision.triggered_rules} -> '{in_decision.sanitized_text}'",
                )
            )

        sanitized_input = in_decision.sanitized_text

        # ------------------------------------------------------------------
        # PASO 1: Construcción del Contexto Controlado + Memoria Selectiva
        # ------------------------------------------------------------------
        system_prompt = self._build_system_prompt(sanitized_input)
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": sanitized_input},
        ]

        # Registro anti-bucle: guarda llamadas previas `(tool_name, canonical_args) -> observation`
        seen_tool_calls: Dict[str, str] = {}

        # ------------------------------------------------------------------
        # PASO 2: Bucle Principal ReAct + Verifier + Auto-Reparación
        # ------------------------------------------------------------------
        for step_idx in range(1, self.max_steps + 1):
            # Si estamos en el último paso permitido, forzamos cierre con lo recolectado
            if step_idx == self.max_steps and tool_calls_count > 0:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "[HARNESS_BUDGET] Último paso disponible. Con las observaciones anteriores, "
                            'emite ahora mismo {"action": "final_answer", "thought": "...", "answer": "...", "confidence": "high"}.'
                        ),
                    }
                )

            gen = self.engine.generate(
                messages=messages,
                max_new_tokens=self.max_new_tokens,
                temperature=0.0,
            )
            step_tokens = gen.prompt_tokens + gen.completion_tokens
            total_tokens += step_tokens

            trace.append(
                TraceEvent(
                    step=step_idx,
                    stage="SLM_RAW_OUTPUT",
                    detail=gen.text[:260],
                    latency_ms=gen.latency_ms,
                    tokens_used=step_tokens,
                )
            )

            messages.append({"role": "assistant", "content": gen.text})

            # Verificación determinista del JSON generado por el Small LM
            outcome = self.verifier.verify(gen.text)

            if not outcome.valid:
                repairs_count += 1
                trace.append(
                    TraceEvent(
                        step=step_idx,
                        stage="VERIFIER_REPAIR",
                        detail=f"{outcome.error_message} -> enviando feedback de auto-corrección",
                    )
                )
                messages.append({"role": "user", "content": outcome.repair_feedback})
                continue

            # Rama A: El Small LM pidió ejecutar una herramienta
            if isinstance(outcome.parsed_action, ToolCallAction):
                tool_act = outcome.parsed_action
                call_signature = f"{tool_act.tool_name}:{json.dumps(tool_act.arguments, sort_keys=True)}"

                if call_signature in seen_tool_calls:
                    prev_obs = seen_tool_calls[call_signature]
                    trace.append(
                        TraceEvent(
                            step=step_idx,
                            stage="LOOP_GUARD_TRIGGERED",
                            detail=f"Llamada repetida a {call_signature} interceptada.",
                        )
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[HARNESS_LOOP_GUARD] Ya ejecutaste '{tool_act.tool_name}' con esos argumentos y "
                                f"obtuviste: {prev_obs}. Si necesitas otro cálculo usa 'calculator', o emite ya "
                                '{"action": "final_answer", "thought": "...", "answer": "...", "confidence": "high"}.'
                            ),
                        }
                    )
                    continue

                tool_calls_count += 1
                observation = self.tools.execute(tool_act.tool_name, tool_act.arguments)
                seen_tool_calls[call_signature] = observation

                trace.append(
                    TraceEvent(
                        step=step_idx,
                        stage=f"TOOL_EXEC({tool_act.tool_name})",
                        detail=f"args={tool_act.arguments} -> obs={observation[:220]}",
                    )
                )

                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[TOOL_OBSERVATION de {tool_act.tool_name}]: {observation}\n"
                            "Usa este dato exacto. Si falta un cálculo matemático usa 'calculator'; "
                            "si ya tienes el resultado completo, responde con 'final_answer' en JSON."
                        ),
                    }
                )
                continue

            # Rama B: El Small LM entregó `final_answer` válido según el esquema Pydantic
            if isinstance(outcome.parsed_action, FinalAnswerAction):
                final_act = outcome.parsed_action

                # Guardrail de Salida: última línea de defensa antes del usuario
                out_decision = self.guardrails.check_output(final_act.answer)
                if not out_decision.allowed:
                    trace.append(
                        TraceEvent(
                            step=step_idx,
                            stage="OUTPUT_GUARDRAIL_BLOCK",
                            detail=out_decision.block_reason,
                        )
                    )
                    return HarnessRunResult(
                        success=False,
                        blocked_by_guardrail=True,
                        final_answer=out_decision.block_reason,
                        structured_output={"error": out_decision.block_reason},
                        steps_taken=step_idx,
                        tool_calls_count=tool_calls_count,
                        repairs_count=repairs_count,
                        total_tokens=total_tokens,
                        total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                        sanitized_user_input=sanitized_input,
                        trace=trace,
                    )

                safe_answer = out_decision.sanitized_text
                final_payload = final_act.model_dump()
                final_payload["answer"] = safe_answer

                trace.append(
                    TraceEvent(
                        step=step_idx,
                        stage="HARNESS_COMPLETED",
                        detail=f"Respuesta verificada con confianza='{final_act.confidence}'.",
                    )
                )

                return HarnessRunResult(
                    success=True,
                    blocked_by_guardrail=False,
                    final_answer=safe_answer,
                    structured_output=final_payload,
                    steps_taken=step_idx,
                    tool_calls_count=tool_calls_count,
                    repairs_count=repairs_count,
                    total_tokens=total_tokens,
                    total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    sanitized_user_input=sanitized_input,
                    trace=trace,
                )

        # ------------------------------------------------------------------
        # PASO 3: Agotamiento del presupuesto `max_steps` (Fallback controlado)
        # ------------------------------------------------------------------
        fallback_msg = (
            "El Harness detuvo la ejecución al alcanzar el límite de seguridad "
            f"de {self.max_steps} pasos sin obtener un JSON final verificado."
        )
        trace.append(TraceEvent(step=self.max_steps, stage="MAX_STEPS_EXCEEDED", detail=fallback_msg))
        return HarnessRunResult(
            success=False,
            blocked_by_guardrail=False,
            final_answer=fallback_msg,
            structured_output={"error": "MAX_STEPS_EXCEEDED"},
            steps_taken=self.max_steps,
            tool_calls_count=tool_calls_count,
            repairs_count=repairs_count,
            total_tokens=total_tokens,
            total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
            sanitized_user_input=sanitized_input,
            trace=trace,
        )
