# Laboratorio Completo: Small Language Models (SLM) + Agent Harness

[![Open Lab 01 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gustavopatinot/slm-harness-lab/blob/main/notebooks/01_Laboratorio_Completo_SLM_Harness.ipynb)
[![CI](https://github.com/gustavopatinot/slm-harness-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/gustavopatinot/slm-harness-lab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Qwen2.5%20%7C%20SmolLM2-yellow)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

Un laboratorio práctico, auto-contenido y altamente explicativo para comprender de principio a fin el principio de **Agent Harness Engineering** aplicado a **Small Language Models (SLMs)** abiertos de **Hugging Face** (`360M` a `1.7B` parámetros), listo para ejecutarse con un clic dentro de **Google Colab**.

---

## 1. ¿Qué es el principio de *Small LM + Harness*?

Cuando trabajamos con modelos de lenguaje pequeños (**Small LMs**, como `Qwen/Qwen2.5-1.5B-Instruct` o `HuggingFaceTB/SmolLM2-360M-Instruct`), obtenemos enormes ventajas: **bajo costo, baja latencia, privacidad total y ejecución en una sola GPU gratuita de Colab (o incluso en CPU)**.

Sin embargo, un Small LM usado "desnudo" (*Bare SLM*) falla con frecuencia en tareas reales porque:
1. **No es una calculadora:** Pierde precisión al encadenar operaciones con decimales (descuentos, impuestos, consumos).
2. **No conoce tus datos privados:** Alucina precios, inventarios o políticas internas que no existían en su pre-entrenamiento.
3. **Sufre deriva de formato (*Schema Drift*):** Rompe contratos JSON añadiendo texto libre, comas sobrantes o llaves faltantes.
4. **Es frágil en seguridad y contexto:** Es vulnerable a *Prompt Injection*, puede repetir secretos si entran al prompt y pierde foco cuando el historial crece (*Context Rot*).

La disciplina de **Agent Harness Engineering** demuestra que no necesitas un modelo de 200B parámetros para resolver esto, sino aplicar la ecuación:

```text
Agente Confiable = Small LM (Cerebro probabilístico congelado) + Harness (Cuerpo determinista de control)
```

El **Harness (arnés de ejecución)** trata al Small LM como una función pura sin estado (`mensajes -> texto`) y construye alrededor de él una máquina de estados determinista que valida entradas, delega cálculos a herramientas seguras, administra memoria externa, verifica esquemas y repara errores automáticamente.

---

## 2. Arquitectura del Harness en este Laboratorio

```mermaid
flowchart TD
    U["Solicitud del Usuario"] --> G_IN["1. Input Guardrail (guardrails.py)<br/>Bloquea rutas prohibidas / Redacta API Keys y PII"]
    G_IN -- "Ataque detectado" --> BLOCK["Respuesta Bloqueada Segura<br/>(0 tokens de GPU gastados)"]
    G_IN -- "Entrada saneada" --> MEM["2. External Memory (memory.py)<br/>Inyecta Scratchpad + Top-K recuerdos relevantes"]
    MEM --> PROMPT["Constructor de Prompt Compacto 1-Shot"]
    PROMPT --> SLM["Small LM de Hugging Face (engine.py)<br/>Qwen2.5-1.5B / SmolLM2-360M (temp=0.0)"]
    SLM --> VER["3. Action Verifier (verifier.py)<br/>Extracción llaves balanceadas + Pydantic"]
    VER -- "JSON inválido / esquema roto" --> REPAIR["Feedback estilo Compilador<br/>Auto-reparación en siguiente turno"]
    REPAIR --> SLM
    VER -- "action == tool" --> LOOP{"¿Llamada repetida?<br/>(Anti-Loop Guard)"}
    LOOP -- "Sí" --> WARN["Recordatorio de resultado previo"] --> SLM
    LOOP -- "No" --> TOOL["4. Sandboxed Tools (tools.py)<br/>Calculadora AST segura / Catálogo / Políticas"]
    TOOL -- "TOOL_OBSERVATION exacta" --> SLM
    VER -- "action == final_answer" --> G_OUT["5. Output Guardrail (guardrails.py)<br/>Auditoría final cero fugas"]
    G_OUT --> OUT["Respuesta JSON Verificada + Traza Completa"]
```

---

## 3. Ejecución Paso a Paso en Google Colab (Recomendado)

No necesitas instalar nada en tu computador ni configurar llaves o tokens de Hugging Face (todos los modelos usados son 100% públicos y abiertos).

### Cuadernos disponibles

| Orden | Cuaderno | Qué aprenderás y ejecutarás | Abrir directamente |
| :---: | :--- | :--- | :---: |
| **01** | [`01_Laboratorio_Completo_SLM_Harness.ipynb`](./notebooks/01_Laboratorio_Completo_SLM_Harness.ipynb) | **Laboratorio Maestro de Principio a Fin:** Carga del Small LM, fallo del *Bare SLM*, construcción interactiva de los 5 pilares (Guardrails, Tools AST, Verifier Pydantic, Memoria, Bucle ReAct), benchmark cuantitativo de 7 tareas con gráficos y creación de tu propia herramienta. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gustavopatinot/slm-harness-lab/blob/main/notebooks/01_Laboratorio_Completo_SLM_Harness.ipynb) |
| **02** | [`02_Comparativa_SmolLM2_vs_Qwen25.ipynb`](./notebooks/02_Comparativa_SmolLM2_vs_Qwen25.ipynb) | **Experimento de Escalado (`360M` vs `1.5B`):** Compara `SmolLM2-360M-Instruct` contra `Qwen2.5-1.5B-Instruct` con y sin Harness sobre el mismo benchmark para ver cómo un buen Harness cierra la brecha de parámetros. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gustavopatinot/slm-harness-lab/blob/main/notebooks/02_Comparativa_SmolLM2_vs_Qwen25.ipynb) |

### Instrucciones detalladas para ejecutar en Google Colab

1. **Abre el cuaderno:** Haz clic en el botón **Open in Colab** del Laboratorio 01 en la tabla superior.
2. **Activa la GPU T4 gratuita (Opcional pero recomendado para máxima velocidad):**
   - En la barra superior de Google Colab, haz clic en **`Entorno de ejecución`** (*Runtime*) $\rightarrow$ **`Cambiar tipo de entorno de ejecución`** (*Change runtime type*).
   - En *Acelerador de hardware*, selecciona **`T4 GPU`** y presiona **`Guardar`**.
   - *Nota:* Si en algún momento no tienes cuota de GPU gratuita en Colab, el cuaderno detecta automáticamente `CPU` y selecciona `HuggingFaceTB/SmolLM2-360M-Instruct` (~720 MB) para que puedas completar todo el laboratorio sin errores de memoria.
3. **Ejecuta la Celda de Bootstrap (Paso 0):**
   - Presiona `Shift + Enter` en la primera celda de código. Colab clonará automáticamente este repositorio en `/content/slm-harness-lab`, instalará `transformers`, `accelerate` y `pydantic`, y configurará `src/` en el `PYTHONPATH`.
4. **Selecciona el Small LM (Paso 1):**
   - En el menú desplegable de la celda (`MODEL_CHOICE`), deja `"auto"` o escoge entre:
     - `Qwen/Qwen2.5-1.5B-Instruct` *(ideal en GPU T4, gran precisión en uso de herramientas)*
     - `HuggingFaceTB/SmolLM2-1.7B-Instruct` *(alternativa rápida de 1.7B en GPU T4)*
     - `HuggingFaceTB/SmolLM2-360M-Instruct` *(ultraligero, corre tanto en GPU como en CPU)*
5. **Recorre los Pasos 2 al 9 en orden:**
   - Observa primero cómo el modelo falla sin Harness (**Paso 2**), prueba cada pilar individualmente (**Pasos 3–6**), inspecciona la traza paso a paso del `AgentHarness` completo (**Paso 7**), genera la tabla y gráfica comparativa del benchmark (**Paso 8**) y registra tu propia herramienta personalizada en vivo (**Paso 9**).

---

## 4. Recorrido Completo del Repositorio (De Principio a Fin)

El repositorio está diseñado con código limpio, tipado y profundamente comentado en español para que puedas leerlo como un libro técnico en este orden exacto:

```text
slm-harness-lab/
├── README.md                                     # Esta guía principal de arquitectura y ejecución
├── docs/
│   └── GUIA_TEORICA_HARNESS_SLM.md               # Teoría profunda: por qué adaptar el Harness a SLMs y Ley de Ashby
├── data/
│   ├── catalog_kb.json                           # Catálogo privado de hardware Edge + políticas de IVA/descuento/RMA
│   └── benchmark_tasks.json                      # 7 escenarios reproducibles de evaluación (cálculo, stock, memoria, seguridad)
├── src/
│   └── slm_harness/
│       ├── __init__.py                           # API pública del paquete
│       ├── engine.py                             # 1° Léelo primero: Cargador Hugging Face (GPU fp16 / CPU fp32) + MockSLM
│       ├── guardrails.py                         # 2° Pilar 1: Redacción determinista de API keys/PII y bloqueo de ataques
│       ├── tools.py                              # 3° Pilar 2: Calculadora segura con AST (sin eval) y herramientas de datos
│       ├── memory.py                             # 4° Pilar 3: Scratchpad clave-valor + Memoria Episódica selectiva
│       ├── verifier.py                           # 5° Pilar 4: Extractor JSON tolerante + validación Pydantic + Auto-Repair
│       ├── harness.py                            # 6° Pilar 5: Máquina de estados AgentHarness + detector anti-bucles + trazas
│       └── benchmark.py                          # 7° Eval Harness: Comparación cuantitativa Bare SLM vs. SLM + Harness
├── notebooks/
│   ├── 01_Laboratorio_Completo_SLM_Harness.ipynb # Laboratorio interactivo principal para Google Colab
│   └── 02_Comparativa_SmolLM2_vs_Qwen25.ipynb    # Comparativa experimental 360M vs 1.5B en Google Colab
└── tests/
    └── test_harness_pipeline.py                  # Suite de pruebas unitarias e integración de los 5 pilares (sin requerir GPU)
```

---

## 5. Ejecución en Entorno Local (Linux / macOS / Windows)

Si además de Google Colab deseas clonar el repositorio y ejecutar las pruebas o los módulos localmente:

```bash
# 1. Clonar el repositorio
git clone https://github.com/gustavopatinot/slm-harness-lab.git
cd slm-harness-lab

# 2. Crear entorno virtual e instalar paquete
python3 -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate

# Instalación ligera para correr pruebas de arquitectura del Harness (sin descargar modelos pesados):
pip install -e ".[dev]"
pytest -v

# Instalación completa con PyTorch + Hugging Face Transformers para inferencia real local:
pip install -e ".[hf,dev]"
```

### Ejemplo mínimo en Python usando `slm_harness`

```python
from slm_harness import AgentHarness, HuggingFaceSLMEngine

# 1. Cargamos un Small LM abierto desde Hugging Face
engine = HuggingFaceSLMEngine("Qwen/Qwen2.5-1.5B-Instruct")

# 2. Lo envolvemos con el AgentHarness (Guardrails + Tools + Memory + Verifier)
harness = AgentHarness(engine=engine, max_steps=6)

# 3. Ejecutamos una tarea multi-paso y auditamos su traza completa
result = harness.run(
    "Calcula cuánto cuestan 6 unidades de SKU-JETSON-NANO-8G con 12.5% de descuento "
    "y 19% de IVA. Responde en el formato JSON final."
)

print(result.pretty_trace())
print("Respuesta verificada:", result.structured_output)
```

---

## 6. Lectura Recomendada dentro del Repositorio

Para profundizar en los fundamentos teóricos de **por qué un Harness para Small LMs difiere del de un LLM gigante**, consulta [`docs/GUIA_TEORICA_HARNESS_SLM.md`](./docs/GUIA_TEORICA_HARNESS_SLM.md).

---

## Licencia

Distribuido bajo licencia [MIT](./LICENSE). Libre para uso académico, talleres universitarios, laboratorios prácticos y proyectos de ingeniería.
