"""
Pilar 2 del Harness: Herramientas Deterministas y Sandboxed (Tooling Layer).
============================================================================

¿POR QUÉ LAS HERRAMIENTAS SON VITALES PARA UN SMALL LM?
Un modelo gigante (100B+ parámetros) memoriza tablas aritméticas y millones de datos,
pero aun así comete errores en decimales y desconoce datos privados.
Un Small LM (360M - 1.7B) tiene un presupuesto de parámetros diminuto:
- **No debe usarse como calculadora** ni como **base de datos**.
- Debe usarse como **traductor semántico / orquestador** que delega el cálculo exacto
  y la búsqueda factual a funciones Python deterministas dentro del Harness.

SEGURIDAD EN EL HARNESS:
Observa que la herramienta `calculator` NO utiliza `eval()` arbitrario de Python
(lo cual abriría una vulnerabilidad crítica de ejecución remota de código), sino
un evaluador seguro basado en el Árbol de Sintaxis Abstracta (`ast`) que solo permite
operadores matemáticos puros (`+`, `-`, `*`, `/`, `**`, `%`, `round`).
"""

from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


# Mapa estricto de operadores permitidos por el evaluador AST matemático
_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_math_eval(expression: str) -> float:
    """
    Evalúa una expresión aritmética de forma 100% segura usando `ast`.

    Soporta expresiones como:
    - `"6 * 249.50 * 0.875 * 1.19"`
    - `"(7 * 65 + 18 * 1.2) * 24"`
    Rechaza llamadas a funciones arbitrarias, atributos o variables peligrosas.
    """
    cleaned = expression.strip().replace("^", "**")
    if len(cleaned) > 200:
        raise ValueError("Expresión demasiado larga (máximo 200 caracteres).")

    tree = ast.parse(cleaned, mode="eval")

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 20:
                raise ValueError("Exponente fuera de rango permitido.")
            return float(_ALLOWED_BIN_OPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
            return float(_ALLOWED_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "round":
            args = [_eval_node(a) for a in node.args]
            if len(args) == 1:
                return float(round(args[0]))
            if len(args) == 2:
                return float(round(args[0], int(args[1])))
        raise ValueError(f"Operación no permitida en sandbox matemático: {ast.dump(node)}")

    return round(_eval_node(tree), 4)


@dataclass
class ToolSpec:
    """Especificación declarativa de una herramienta expuesta por el Harness al Small LM."""

    name: str
    description: str
    parameters_hint: str
    handler: Callable[[Dict[str, Any]], str]


class ToolRegistry:
    """
    Catálogo central de herramientas que el Harness pone a disposición del Small LM.

    Principio de diseño para Small LMs:
    Las descripciones de herramientas deben ser **cortas, concretas y sin ambigüedad**,
    y cuando ocurre un error de argumentos, el registro devuelve un mensaje diagnóstico
    claro en lugar de lanzar una excepción no controlada que rompa el bucle.
    """

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_names(self) -> List[str]:
        return list(self._tools.keys())

    def render_for_prompt(self) -> str:
        """Genera una tabla ultracompacta de herramientas para no saturar el contexto del SLM."""
        lines = []
        for spec in self._tools.values():
            lines.append(
                f"- `{spec.name}`: {spec.description} | Argumentos JSON: {spec.parameters_hint}"
            )
        return "\n".join(lines)

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Ejecuta una herramienta dentro de un bloque seguro y devuelve texto estructurado."""
        if tool_name not in self._tools:
            available = ", ".join(self._tools.keys())
            return (
                f"[TOOL_ERROR] La herramienta '{tool_name}' no existe. "
                f"Herramientas válidas: [{available}]."
            )
        try:
            if not isinstance(arguments, dict):
                return "[TOOL_ERROR] 'arguments' debe ser un objeto JSON clave-valor."
            return self._tools[tool_name].handler(arguments)
        except Exception as exc:  # noqa: BLE001 - Captura deliberada dentro del sandbox del Harness
            return f"[TOOL_ERROR] Error al ejecutar '{tool_name}': {exc}"


def build_default_catalog_tools(kb_path: Optional[Path] = None) -> ToolRegistry:
    """
    Construye el set de herramientas estándar del laboratorio conectadas a `data/catalog_kb.json`.
    """
    if kb_path is None:
        kb_path = Path(__file__).resolve().parents[2] / "data" / "catalog_kb.json"

    kb_data = json.loads(kb_path.read_text(encoding="utf-8"))
    products: Dict[str, Any] = kb_data.get("products", {})
    policies: Dict[str, Any] = kb_data.get("policies", {})

    registry = ToolRegistry()

    # Herramienta 1: Calculadora determinista segura
    def _calc_handler(args: Dict[str, Any]) -> str:
        expr = str(args.get("expression", "")).strip()
        if not expr:
            return "[TOOL_ERROR] Debes enviar el argumento 'expression', ej: {\"expression\": \"6 * 249.50\"}."
        value = safe_math_eval(expr)
        # Formateamos con 2 decimales y valor exacto para máxima claridad
        return json.dumps(
            {"expression": expr, "result": value, "result_2dec": f"{value:.2f}"},
            ensure_ascii=False,
        )

    registry.register(
        ToolSpec(
            name="calculator",
            description="Evalúa operaciones matemáticas exactas (+, -, *, /, paréntesis).",
            parameters_hint='{"expression": "250 * 3 * 1.19"}',
            handler=_calc_handler,
        )
    )

    # Herramienta 2: Consulta exacta de productos / inventario
    def _product_handler(args: Dict[str, Any]) -> str:
        query = str(args.get("sku_or_query", "")).strip()
        if not query:
            return f"[TOOL_ERROR] Indica 'sku_or_query'. SKUs disponibles: {list(products.keys())}"

        # Coincidencia exacta por SKU
        if query in products:
            return json.dumps({"sku": query, **products[query]}, ensure_ascii=False)

        # Búsqueda flexible por subcadena en SKU o nombre
        q_lower = query.lower()
        matches = {
            sku: info
            for sku, info in products.items()
            if q_lower in sku.lower() or q_lower in info.get("name", "").lower()
        }
        if matches:
            return json.dumps({"matches": matches}, ensure_ascii=False)

        return json.dumps(
            {
                "not_found": query,
                "available_skus": list(products.keys()),
            },
            ensure_ascii=False,
        )

    registry.register(
        ToolSpec(
            name="lookup_product",
            description="Consulta precio en USD, stock disponible y consumo (watts) de un SKU del catálogo.",
            parameters_hint='{"sku_or_query": "SKU-DEMO-01"}',
            handler=_product_handler,
        )
    )

    # Herramienta 3: Consulta de políticas corporativas (IVA, descuentos, garantía)
    def _policy_handler(args: Dict[str, Any]) -> str:
        topic = str(args.get("topic", "")).strip().lower()
        if not topic or topic in ("all", "todas", "todos"):
            return json.dumps(policies, ensure_ascii=False)

        matches = {
            key: val
            for key, val in policies.items()
            if topic in key.lower()
            or topic in val.get("title", "").lower()
            or topic in val.get("rule", "").lower()
        }
        if matches:
            return json.dumps(matches, ensure_ascii=False)

        return json.dumps(
            {"available_policies": policies},
            ensure_ascii=False,
        )

    registry.register(
        ToolSpec(
            name="lookup_policy",
            description="Consulta reglas oficiales de IVA, descuentos por volumen o garantía RMA.",
            parameters_hint='{"topic": "iva"}',
            handler=_policy_handler,
        )
    )

    return registry
