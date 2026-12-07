"""Rich-candidate lifting shared by the specialist wrappers of MultiAgentWorkflow."""

from typing import Any

from app.ai.rich_image_selection import apply_rich_image_selection


class ToolLoopMixin:
    """Relocated tool_loop methods for :class:`MultiAgentWorkflow`."""

    @staticmethod
    def _lift_rich_candidates(
        context: dict[str, Any],
        tool_artifacts: list[dict[str, Any]],
    ) -> None:
        """Move transient artifact candidates into turn context and sanitize artifacts."""
        existing_candidates: list[dict[str, Any]] = list(context.get("rich_item_candidates", []))
        seen_ids = {c.get("id") for c in existing_candidates if isinstance(c, dict)}
        for artifact in tool_artifacts:
            if not isinstance(artifact, dict):
                continue
            candidates = artifact.pop("_rich_item_candidates", None)
            if not isinstance(candidates, list):
                continue
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                candidate_id = candidate.get("id")
                if not candidate_id or candidate_id in seen_ids:
                    continue
                existing_candidates.append(candidate)
                seen_ids.add(candidate_id)
        if existing_candidates:
            context["rich_item_candidates"] = existing_candidates
            apply_rich_image_selection(context)
