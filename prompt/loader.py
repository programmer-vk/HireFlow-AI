import yaml
from pathlib import Path

from config.settings import PROMPT_PATH
from models.resume import resume_parser


def load_prompt(path=PROMPT_PATH):
    text = Path(path).read_text(encoding="utf-8")
    cfg = yaml.safe_load(text) or {}
    return cfg


def render_prompt(cfg, query, sources):
    format_instructions = resume_parser.get_format_instructions()

    vars_all = dict(
        cfg.get("vars", {}),
        query=query,
        sources=sources,
        format_instructions=format_instructions,
    )

    return cfg["template"].format(**vars_all)
