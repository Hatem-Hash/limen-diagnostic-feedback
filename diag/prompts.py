"""PromptBuilder subclass that adds the diagnostics section to evolutionary prompts.

Only active when settings.SHOW_IN_PROMPT is True (treatment arm). The section is always included
(it is not subject to LIMEN's random 80% inclusion of training feedback). It sits right before "## Instructions".
From-scratch prompts are unchanged.
"""

from limen.prompts import PromptBuilder

from diag import diagnostics, settings


class DiagnosticPromptBuilder(PromptBuilder):

    def _build_evolutionary(self, **kwargs) -> str:
        text = super()._build_evolutionary(**kwargs)
        if not settings.SHOW_IN_PROMPT:
            return text
        if not kwargs.get("parent_metrics"):
            # Crash-repair prompts (LIMEN passes no parent metrics) stay identical in both versions:
            # the section describes a trained parent, and a crashed program has none.
            return text
        section = diagnostics.render(kwargs.get("parent_metrics"), self.evolution_mode)
        marker = "\n## Instructions\n"
        i = text.find(marker)
        return text[:i] + "\n" + section + "\n" + text[i:] if i >= 0 else text + "\n\n" + section
