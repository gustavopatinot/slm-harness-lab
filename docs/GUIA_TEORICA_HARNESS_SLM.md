# Guía Teórica y Arquitectónica: Agent Harness Engineering para Small LMs

## 1. De "Entrenar Modelos Más Grandes" a "Construir Mejores Harnesses"

Durante años se asumió que cuando una aplicación con IA fallaba —alucinando un precio, equivocándose en una multiplicación decimal o rompiendo un esquema JSON—, la única solución era cambiar a un modelo diez veces más grande y costoso (70B–400B+ parámetros).

**Agent Harness Engineering** parte de una observación opuesta y verificable:

$$\text{Agente} = \text{Modelo (Cerebro Probabilístico)} + \text{Harness (Cuerpo Determinista)}$$

Un modelo de lenguaje —grande o pequeño— es internamente **una función estadística sin estado (stateless)** que predice tokens:

$$P(x_t \mid x_1, x_2, \dots, x_{t-1})$$

El modelo por sí solo:
- No tiene acceso a bases de datos actuales ni archivos.
- No posee una unidad aritmético-lógica (ALU) exacta para punto flotante.
- No recuerda sesiones previas salvo lo que el programa anfitrión vuelva a inyectar en su array de mensajes.
- No puede garantizar al 100% restricciones de seguridad ni tipos de datos estrictos.

El **Harness (arnés de ejecución)** es toda la capa de software determinista alrededor del modelo que convierte ese generador probabilístico de texto en un componente de ingeniería confiable.

---

## 2. ¿Por qué un Small LM (360M – 1.7B) necesita un Harness *adaptado*?

Un hallazgo clave de la investigación reciente en **SLM Agents** es que **no basta con conectar un Small LM al mismo harness diseñado para un LLM frontera de 200B parámetros**. Cuando se hace eso, el Small LM suele fallar por sobrecarga de contexto.

| Desafío en Small LMs (< 2B params) | Qué ocurre en un Harness genérico de LLM grande | Cómo lo adapta `slm-harness-lab` |
| :--- | :--- | :--- |
| **Ventana de atención efectiva corta (*Context Rot*)** | Se envían 4,000 tokens de reglas abstractas y 20 herramientas anidadas; el SLM ignora la mitad. | **Prompts de alta densidad (< 250 tokens)** con 1 ejemplo concreto (`1-shot`) por tipo de acción y memoria externa selectiva (`memory.py`). |
| **Deriva sintáctica en JSON (*Schema Drift*)** | Un error de coma `",}"` o un bloque ` ```json ` lanza excepción y aborta la tarea. | **Extractor tolerante de llaves balanceadas** + normalización + bucle de **Auto-Reparación con feedback estilo compilador** (`verifier.py`). |
| **Bucles repetitivos (*Action Looping*)** | El SLM llama 5 veces seguidas a la misma herramienta con idénticos argumentos hasta agotar tokens. | **Detector `seen_tool_calls`** (`harness.py`) que intercepta duplicados y obliga al SLM a avanzar con la observación ya obtenida. |
| **Fragilidad ante *Prompt Injection* y secretos** | Se confía en pedir en el System Prompt *"por favor no reveles secretos ni leas archivos privados"*. | **Guardrails deterministas pre/post-inferencia** (`guardrails.py`) que redactan secretos antes del modelo y bloquean rutas críticas en `< 0.1 ms`. |
| **Errores aritméticos multi-paso** | El modelo intenta multiplicar decimales mentalmente token por token. | **Sandbox matemático con `ast`** (`tools.py`) que evalúa expresiones exactas sin riesgo de inyección `eval()`. |

---

## 3. Los Cinco Pilares en el Código de este Repositorio

### Pilar 1: Guardrails Deterministas (`src/slm_harness/guardrails.py`)
Separa las invariantes de seguridad de la inferencia neuronal:
- `check_input(texto)`: Escanea patrones de rutas sensibles (`/etc/passwd`, `.env`, `.ssh/id_rsa`) e intentos de override; si coinciden, **corta la ejecución inmediatamente** sin invocar la GPU. Además reemplaza llaves (`sk-...`, `hf_...`, `ghp_...`), tarjetas y correos por marcadores `[REDACTED_*]`.
- `check_output(texto)`: Verifica la respuesta final antes de entregarla al usuario.

### Pilar 2: Sandboxed Tools (`src/slm_harness/tools.py`)
Expone funciones deterministas registradas en `ToolRegistry`:
- `safe_math_eval(expr)`: Parsea la expresión con `ast.parse(mode="eval")` y recorre recursivamente solo nodos numéricos (`ast.BinOp`, `ast.UnaryOp`, `ast.Constant`, `round`), rechazando cualquier acceso a `__import__`, atributos o llamadas al sistema operativo.
- `lookup_product` y `lookup_policy`: Consultan `data/catalog_kb.json` y devuelven JSON compacto libre de alucinaciones.

### Pilar 3: Memoria Externa (`src/slm_harness/memory.py`)
Evita acumular historiales infinitos:
- **Working Scratchpad:** Diccionario clave-valor con el estado operativo actual (ej. cliente activo, presupuesto máximo).
- **Episodic Store:** Lista persistible en JSON donde `retrieve_relevant_episodes(query, top_k=2)` selecciona por solapamiento léxico solo los recuerdos pertinentes a la pregunta actual.

### Pilar 4: Verifier & Auto-Repair (`src/slm_harness/verifier.py`)
Actúa como un compilador frente al Small LM:
1. `extract_first_json_object(raw_text)` localiza el primer bloque `{...}` balanceado respetando cadenas entrecomilladas y caracteres escapados.
2. Valida con `Pydantic` contra dos contratos posibles: `ToolCallAction` (`action="tool"`) o `FinalAnswerAction` (`action="final_answer"`).
3. Si hay un error de tipo o herramienta inexistente, construye `repair_feedback` indicando exactamente qué campo falló y cuál es la plantilla esperada.

### Pilar 5: Orquestador y Eval Harness (`src/slm_harness/harness.py` y `benchmark.py`)
- `AgentHarness.run(prompt)` coordina el ciclo completo hasta `max_steps` pasos y devuelve `HarnessRunResult` con telemetría detallada (`TraceEvent`: latencia por paso, tokens consumidos, herramientas invocadas y reparaciones efectuadas).
- `run_comparative_benchmark(engine)` enfrenta en igualdad de condiciones al modelo desnudo (`run_bare_slm`) contra el mismo modelo dentro de `AgentHarness` sobre `data/benchmark_tasks.json`.

---

## 4. Ley de Variedad Requerida de Ashby aplicada a Small LMs

En cibernética, la **Ley de Ashby** establece que un controlador debe poseer al menos tanta variedad de estados de control como modos de fallo tiene el sistema regulado.

Un Small LM tiene modos de fallo acotados y predecibles (error de sintaxis JSON, invención de herramienta, repetición de llamada, error aritmético, filtración de texto del prompt). Al diseñar un sensor y actuador determinista en el Harness para **cada uno** de esos cinco modos de fallo, logramos confiabilidad de nivel producción con una fracción mínima del costo de cómputo y memoria de un LLM gigante.
