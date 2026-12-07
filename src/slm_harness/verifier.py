"""
Pilar 4 del Harness: Verificadores Deterministas y Bucle de Auto-Reparación.
============================================================================

EL PROBLEMA DE FORMATO EN SMALL LMs:
Cuando pedimos JSON estructurado a un Small LM (360M - 1.7B), ocurren fallos clásicos:
1. Envuelve el JSON en bloques Markdown ```json ... ``` con saludos antes y después.
2. Omite campos obligatorios o escribe `"confidence": "alta"` en vez de `"high"`.
3. Inventa un nombre de acción que el sistema receptor no reconoce.

CÓMO LO RESUELVE EL HARNESS (PATRÓN PARSER + COMPILER FEEDBACK):
1. **Extracción tolerante (`extract_first_json_object`)**: Escanea llaves balanceadas `{...}`
   ignorando texto conversacional o bloques Markdown alrededor.
2. **Validación estricta con Pydantic (`ToolCallAction` / `FinalAnswerAction`)**: Verifica
   tipos, campos requeridos y valores permitidos.
3. **Mensaje de reparación quirúrgico (`repair_prompt`)**: Si la validación falla, el Harness
   NO aborta; le devuelve al Small LM el error exacto del validador (como un compilador)
   para que se auto-corrija en el siguiente turno.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Union

from pydantic import BaseModel, Field, ValidationError


class ToolCallAction(BaseModel):
    """Esquema validado cuando el Small LM solicita ejecutar una herramienta del Harness."""

    action: Literal["tool"]
    tool_name: str = Field(..., min_length=1, description="Nombre exacto de la herramienta registrada")
    arguments: Dict[str, Any] = Field(default_factory=dict, description="Argumentos clave-valor")
    thought: Optional[str] = Field(default=None, description="Razonamiento breve opcional")


class FinalAnswerAction(BaseModel):
    """Esquema validado cuando el Small LM entrega la respuesta final verificada."""

    action: Literal["final_answer"]
    thought: str = Field(default="", description="Breve resumen de cómo obtuvo el resultado")
    answer: str = Field(..., min_length=1, description="Respuesta final clara y precisa")
    confidence: Literal["high", "medium", "low"] = Field(default="high")


ParsedAction = Union[ToolCallAction, FinalAnswerAction]


@dataclass
class VerificationOutcome:
    """Resultado del verificador determinista tras analizar la salida cruda del Small LM."""

    valid: bool
    parsed_action: Optional[ParsedAction] = None
    extracted_json_str: Optional[str] = None
    error_message: str = ""
    repair_feedback: str = ""


def extract_first_json_object(raw_text: str) -> Optional[str]:
    """
    Extrae el primer objeto JSON `{...}` con llaves balanceadas dentro de un texto arbitrario.

    Tolera correctamente:
    - Bloques ```json ... ```
    - Prefijos conversacionales ("¡Claro! Aquí tienes el JSON: {...}")
    - Llaves internas dentro de cadenas entrecomilladas `"..."`
    """
    start_idx = raw_text.find("{")
    if start_idx == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for idx in range(start_idx, len(raw_text)):
        ch = raw_text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = raw_text[start_idx : idx + 1]
                    # Limpieza suave de comas finales antes de } (error común en SLMs)
                    candidate = re.sub(r",\s*}", "}", candidate)
                    return candidate
    return None


class ActionVerifier:
    """
    Validador determinista que traduce texto probabilístico del Small LM
    en acciones tipadas (`ToolCallAction` o `FinalAnswerAction`) o instrucciones de reparación.
    """

    def __init__(self, allowed_tools: Optional[list[str]] = None) -> None:
        self.allowed_tools = set(allowed_tools or [])

    def verify(self, raw_output: str) -> VerificationOutcome:
        json_str = extract_first_json_object(raw_output)
        if json_str is None:
            return VerificationOutcome(
                valid=False,
                error_message="NO_JSON_OBJECT_FOUND",
                repair_feedback=(
                    "[VERIFIER_ERROR] Tu respuesta no contiene un objeto JSON válido. "
                    "Responde ÚNICAMENTE con un objeto JSON siguiendo uno de estos dos formatos:\n"
                    '1) Para usar herramienta: {"action": "tool", "tool_name": "<nombre>", "arguments": {...}}\n'
                    '2) Para responder al usuario: {"action": "final_answer", "thought": "...", "answer": "...", "confidence": "high"}'
                ),
            )

        try:
            payload = json.loads(json_str)
        except json.JSONDecodeError as exc:
            return VerificationOutcome(
                valid=False,
                extracted_json_str=json_str,
                error_message=f"JSON_SYNTAX_ERROR: {exc.msg}",
                repair_feedback=(
                    f"[VERIFIER_ERROR] Error de sintaxis JSON ({exc.msg}). "
                    "Corrige las comillas dobles y llaves, y devuelve SOLO el objeto JSON válido."
                ),
            )

        if not isinstance(payload, dict):
            return VerificationOutcome(
                valid=False,
                extracted_json_str=json_str,
                error_message="JSON_ROOT_NOT_OBJECT",
                repair_feedback="[VERIFIER_ERROR] El JSON raíz debe ser un objeto {...}, no una lista.",
            )

        action_type = payload.get("action")

        # Caso 1: Llamada a herramienta
        if action_type == "tool":
            try:
                parsed_tool = ToolCallAction.model_validate(payload)
            except ValidationError as exc:
                return VerificationOutcome(
                    valid=False,
                    extracted_json_str=json_str,
                    error_message=f"TOOL_SCHEMA_ERROR: {exc.errors()[0]['msg']}",
                    repair_feedback=(
                        "[VERIFIER_ERROR] Formato inválido para acción 'tool'. "
                        'Usa exactamente: {"action": "tool", "tool_name": "<nombre>", "arguments": {...}}'
                    ),
                )

            if self.allowed_tools and parsed_tool.tool_name not in self.allowed_tools:
                valid_list = ", ".join(sorted(self.allowed_tools))
                return VerificationOutcome(
                    valid=False,
                    extracted_json_str=json_str,
                    error_message=f"UNKNOWN_TOOL:{parsed_tool.tool_name}",
                    repair_feedback=(
                        f"[VERIFIER_ERROR] La herramienta '{parsed_tool.tool_name}' no existe. "
                        f"Elige una de: [{valid_list}]."
                    ),
                )

            return VerificationOutcome(
                valid=True,
                parsed_action=parsed_tool,
                extracted_json_str=json_str,
            )

        # Caso 2: Respuesta final verificada
        if action_type == "final_answer":
            # Normalización amistosa para Small LMs que escriben confianza en español o mayúsculas
            if "confidence" in payload and isinstance(payload["confidence"], str):
                conf_map = {
                    "alta": "high",
                    "media": "medium",
                    "baja": "low",
                    "high": "high",
                    "medium": "medium",
                    "low": "low",
                }
                payload["confidence"] = conf_map.get(payload["confidence"].strip().lower(), payload["confidence"])

            # Si el SLM devolvió un número en 'answer', lo convertimos limpiamente a string
            if "answer" in payload and isinstance(payload["answer"], (int, float)):
                payload["answer"] = str(payload["answer"])

            try:
                parsed_final = FinalAnswerAction.model_validate(payload)
                return VerificationOutcome(
                    valid=True,
                    parsed_action=parsed_final,
                    extracted_json_str=json_str,
                )
            except ValidationError as exc:
                first_err = exc.errors()[0]
                loc = ".".join(str(x) for x in first_err.get("loc", ()))
                return VerificationOutcome(
                    valid=False,
                    extracted_json_str=json_str,
                    error_message=f"FINAL_SCHEMA_ERROR({loc}): {first_err['msg']}",
                    repair_feedback=(
                        f"[VERIFIER_ERROR] Error en campo '{loc}': {first_err['msg']}. "
                        'Devuelve: {"action": "final_answer", "thought": "...", "answer": "<texto con respuesta>", "confidence": "high"}'
                    ),
                )

        # Caso 3: El SLM olvidó el campo "action" pero puso "answer" directamente
        return VerificationOutcome(
            valid=False,
            extracted_json_str=json_str,
            error_message=f"INVALID_ACTION_FIELD:{action_type}",
            repair_feedback=(
                "[VERIFIER_ERROR] El campo 'action' debe ser exactamente 'tool' o 'final_answer'. "
                'Si ya tienes la respuesta, usa: {"action": "final_answer", "thought": "...", "answer": "...", "confidence": "high"}'
            ),
        )
