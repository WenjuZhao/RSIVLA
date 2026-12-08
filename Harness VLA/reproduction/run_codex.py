"""Run the cfd6a3a RPent CLI with the low-effort Codex planner from appendix H.

The historical CLI has no reasoning-effort option. With the current Codex SDK,
its default deny-all mode also rejects native MCP calls on this host. Automatic
review lets the paper's simulation tools run in a read-only Codex session.
The SDK uses the current host's Codex login and its configured service tier.
"""

from dataclasses import replace
from pathlib import Path
import sys

import openai_codex


REPO = Path(__file__).resolve().parent.parent / "RPent"
sys.path.insert(0, str(REPO))

from rpent.cli.main import main
from rpent.planner import codex


class SimulationPlanner(codex.CodexPlanner):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._turn_options["sandbox"] = openai_codex.Sandbox.read_only
        self._turn_options["approval_mode"] = openai_codex.ApprovalMode.auto_review

    def _build_config(self, mcp_url):
        config = super()._build_config(mcp_url)
        # This historical RPent CLI predates --reasoning-effort. Leave the
        # official planner, observations, prompts and simulator tools intact.
        overrides = (
            'model_reasoning_effort="low"',
            'web_search="disabled"',
            "features.apps=false",
            "features.plugins=false",
            "features.multi_agent=false",
            "features.multi_agent_v2=false",
            "features.shell_tool=false",
            "features.unified_exec=false",
            "features.image_generation=false",
        )
        return replace(config, config_overrides=config.config_overrides + overrides)


if __name__ == "__main__":
    codex.CodexPlanner = SimulationPlanner
    sys.exit(main())
