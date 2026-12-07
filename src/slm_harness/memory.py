"""
Pilar 3 del Harness: Memoria Externa y Control de Contexto (Context Engineering).
=================================================================================

¿POR QUÉ UN SMALL LM SUFRE DE "CONTEXT ROT" (DEGRADACIÓN DE CONTEXTO)?
Aunque la ficha técnica de un Small LM indique soportar 32K o 128K tokens, su atención
efectiva (capacidad para seguir instrucciones y no confundir números) cae drásticamente
cuando pegamos historiales largos o documentos enteros en el prompt.

SOLUCIÓN DEL HARNESS:
En lugar de acumular decenas de turnos crudos dentro de `messages`, el Harness mantiene
el estado **fuera del modelo** en dos estructuras ligeras:
1. **Working Memory (Scratchpad Clave-Valor)**: Datos estructurados activos de la sesión
   (ej. `cliente_activo`, `presupuesto_max_usd`, `moneda_preferida`).
2. **Episodic Memory (Notas históricas con recuperación léxica)**: Almacena hechos
   pasados en disco/memoria y solo inyecta los `top_k` más relevantes para la pregunta actual.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class EpisodicNote:
    """Registro atómico de un hecho aprendido en turnos anteriores."""

    topic: str
    content: str


class HarnessMemory:
    """
    Gestor de memoria externa para mantener el prompt del Small LM limpio y enfocado.
    """

    def __init__(self, persist_path: Optional[Path] = None) -> None:
        self._working_facts: Dict[str, str] = {}
        self._episodes: List[EpisodicNote] = []
        self._persist_path = persist_path
        if persist_path and persist_path.exists():
            self.load(persist_path)

    # ------------------------------------------------------------------
    # 1. Working Memory (Scratchpad estructurado de sesión)
    # ------------------------------------------------------------------
    def set_fact(self, key: str, value: str) -> None:
        """Guarda o actualiza un dato clave-valor activo."""
        self._working_facts[str(key).strip()] = str(value).strip()
        self._auto_save()

    def get_fact(self, key: str) -> Optional[str]:
        return self._working_facts.get(key)

    def clear(self) -> None:
        """Limpia toda la memoria activa y episódica (útil entre experimentos del benchmark)."""
        self._working_facts.clear()
        self._episodes.clear()
        self._auto_save()

    # ------------------------------------------------------------------
    # 2. Episodic Memory (Recuperación selectiva por relevancia léxica)
    # ------------------------------------------------------------------
    def add_episode(self, topic: str, content: str) -> None:
        """Registra una nota episódica para futuras consultas."""
        self._episodes.append(EpisodicNote(topic=topic.strip(), content=content.strip()))
        self._auto_save()

    def retrieve_relevant_episodes(self, query: str, top_k: int = 2) -> List[EpisodicNote]:
        """
        Recupera únicamente las notas que comparten palabras significativas con `query`.
        Evita contaminar la atención del Small LM con recuerdos irrelevantes.
        """
        if not self._episodes:
            return []

        tokens = {
            tok
            for tok in re.findall(r"[a-záéíóúñ0-9_]+", query.lower())
            if len(tok) >= 3
        }
        scored: List[tuple[int, int, EpisodicNote]] = []
        for idx, note in enumerate(self._episodes):
            haystack = f"{note.topic} {note.content}".lower()
            overlap = sum(1 for tok in tokens if tok in haystack)
            if overlap > 0:
                scored.append((overlap, -idx, note))

        scored.sort(reverse=True)
        return [item[2] for item in scored[:top_k]]

    # ------------------------------------------------------------------
    # 3. Renderizado compacto para el System Prompt del Small LM
    # ------------------------------------------------------------------
    def render_context_block(self, current_query: str) -> str:
        """
        Construye un bloque de memoria minimalista (<120 tokens) listo para inyectar
        en el prompt del Small LM solo cuando existen datos relevantes.
        """
        sections: List[str] = []

        if self._working_facts:
            facts_lines = [f"  - {k}: {v}" for k, v in self._working_facts.items()]
            sections.append("MEMORIA ACTIVA DE SESIÓN:\n" + "\n".join(facts_lines))

        relevant_notes = self.retrieve_relevant_episodes(current_query, top_k=2)
        if relevant_notes:
            notes_lines = [f"  - [{n.topic}] {n.content}" for n in relevant_notes]
            sections.append("RECUERDOS RELEVANTES:\n" + "\n".join(notes_lines))

        return "\n".join(sections)

    # ------------------------------------------------------------------
    # 4. Persistencia opcional en JSON
    # ------------------------------------------------------------------
    def save(self, path: Path) -> None:
        payload = {
            "working_facts": self._working_facts,
            "episodes": [asdict(ep) for ep in self._episodes],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def load(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        self._working_facts = dict(payload.get("working_facts", {}))
        self._episodes = [EpisodicNote(**ep) for ep in payload.get("episodes", [])]

    def _auto_save(self) -> None:
        if self._persist_path is not None:
            self.save(self._persist_path)
