"""
Motor de Inferencia para Small Language Models (SLMs) de Hugging Face.
======================================================================

PRINCIPIO PEDAGÓGICO (HARNESS ENGINEERING):
En la ecuación `Agente = Modelo + Harness`, el Modelo (Small LM) se trata como
una **función pura y sin estado (stateless)**:
    f_modelo(mensajes: list[dict]) -> texto_generado: str

El modelo NO recuerda conversaciones pasadas por sí mismo, NO ejecuta código,
NO valida seguridad y NO sabe cuándo detenerse. Todo eso es responsabilidad
del Harness que lo envuelve.

Este módulo provee dos implementaciones compatibles con la misma interfaz `BaseSLMEngine`:
1. `HuggingFaceSLMEngine`: Carga modelos reales pequeños y abiertos de Hugging Face
   (ej. `Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`,
   `HuggingFaceTB/SmolLM2-1.7B-Instruct`) optimizados automáticamente para
   Google Colab (GPU T4 en float16/bfloat16 o fallback automático a CPU).
2. `ScriptedMockSLMEngine`: Motor determinista ultraligero para pruebas unitarias
   (CI/CD) y demostraciones rápidas de los mecanismos de auto-corrección sin GPU.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass
class GenerationResult:
    """
    Resultado estructurado de una llamada individual al Small LM.

    Guardar métricas de tokens y latencia en cada invocación es parte esencial
    de la **Observabilidad del Harness**: nos permite medir cuánto cuesta cada
    reintento o llamada a herramienta.
    """

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model_id: str


class BaseSLMEngine(ABC):
    """Interfaz base que cualquier Small LM debe cumplir para conectarse al Harness."""

    model_id: str

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        """Recibe una lista de mensajes `[{"role": ..., "content": ...}]` y genera texto."""


class HuggingFaceSLMEngine(BaseSLMEngine):
    """
    Cargador explicativo y optimizado de Small LMs desde Hugging Face Hub.

    Modelos recomendados (100% abiertos, sin token obligatorio, ideales para Colab):
    - `Qwen/Qwen2.5-1.5B-Instruct` (~3.0 GB VRAM en fp16 — excelente seguimiento de herramientas)
    - `HuggingFaceTB/SmolLM2-1.7B-Instruct` (~3.4 GB VRAM en fp16 — muy rápido en T4)
    - `HuggingFaceTB/SmolLM2-360M-Instruct` (~720 MB — corre incluso en CPU de Colab)
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: Optional[str] = None,
        dtype: Optional[str] = "auto",
    ) -> None:
        # Importación diferida para permitir ejecutar tests unitarios sin instalar PyTorch
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self._torch = torch

        # 1. Detección automática del mejor acelerador disponible en Google Colab / local
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        # 2. Selección óptima de precisión numérica:
        #    - En GPU (ej. Nvidia T4 en Colab): float16 reduce la memoria a la mitad y acelera 3x.
        #    - En CPU: float32 evita operaciones lentas o no soportadas en media precisión.
        if dtype == "auto" or dtype is None:
            torch_dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
        elif dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float32

        print(f"[SLMEngine] Cargando '{model_id}' en dispositivo='{self.device}' ({torch_dtype})...")
        t0 = time.perf_counter()

        # 3. Carga del Tokenizador y configuración segura del token de padding
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # 4. Carga del Modelo Causal LM
        model_kwargs: Dict[str, Any] = {"torch_dtype": torch_dtype}
        if self.device == "cuda":
            model_kwargs["device_map"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        if self.device != "cuda":
            self.model.to(self.device)
        self.model.eval()

        elapsed = time.perf_counter() - t0
        num_params_m = sum(p.numel() for p in self.model.parameters()) / 1e6
        print(
            f"[SLMEngine] Modelo listo en {elapsed:.2f}s | "
            f"Parámetros: {num_params_m:.1f}M | Dispositivo: {self.device}"
        )

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        """
        Ejecuta una pasada hacia adelante (forward pass) del Small LM.

        Nota clave de Harness Engineering:
        Por defecto usamos `temperature=0.0` (decodificación greedy determinista).
        En modelos pequeños (<2B parámetros), el muestreo aleatorio introduce errores
        sintácticos frecuentes al generar JSON o llamadas a herramientas.
        """
        torch = self._torch
        t0 = time.perf_counter()

        # Aplicamos la plantilla de chat oficial del modelo (ChatML en Qwen2.5 / SmolLM2)
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature is not None and temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        # Cortamos exactamente los tokens del prompt para quedarnos SOLO con la respuesta nueva
        new_tokens = output_ids[0][input_len:]
        decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return GenerationResult(
            text=decoded,
            prompt_tokens=int(input_len),
            completion_tokens=int(len(new_tokens)),
            latency_ms=round(latency_ms, 2),
            model_id=self.model_id,
        )


class ScriptedMockSLMEngine(BaseSLMEngine):
    """
    Motor Small LM simulado para pruebas unitarias y estudio paso a paso del Harness.

    Permite inspeccionar exactamente cómo reacciona el Harness cuando un Small LM:
    - Alucina en modo desnudo (Bare SLM),
    - Emite JSON malformado y el Verifier lo obliga a repararlo,
    - Invoca herramientas deterministas paso a paso.
    """

    def __init__(
        self,
        responder: Optional[Callable[[List[Dict[str, str]]], str]] = None,
        model_id: str = "mock-slm-360m",
    ) -> None:
        self.model_id = model_id
        self._responder = responder
        self.call_history: List[List[Dict[str, str]]] = []

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> GenerationResult:
        t0 = time.perf_counter()
        self.call_history.append(messages)

        if self._responder is not None:
            reply = self._responder(messages)
        else:
            reply = '{"action": "final_answer", "thought": "Respuesta simulada.", "answer": "OK", "confidence": "high"}'

        prompt_words = sum(len(m.get("content", "").split()) for m in messages)
        completion_words = len(reply.split())
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return GenerationResult(
            text=reply,
            prompt_tokens=prompt_words,
            completion_tokens=completion_words,
            latency_ms=round(latency_ms, 3),
            model_id=self.model_id,
        )
