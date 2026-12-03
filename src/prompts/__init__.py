"""Load the packaged system prompts once per backend process."""

from hashlib import sha256
from importlib.resources import files

import yaml


def _load_system_prompts() -> tuple[str, str]:
    try:
        config = yaml.safe_load(files(__name__).joinpath("system.yaml").read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError("Could not load prompts/system.yaml.") from exc
    if not isinstance(config, dict) or config.keys() != {"sql", "answer"}:
        raise ValueError("prompts/system.yaml must contain 'sql' and 'answer' prompts.")
    sql, answer = config["sql"], config["answer"]
    if not isinstance(sql, str) or not sql.strip() or not isinstance(answer, str) or not answer.strip():
        raise ValueError("The SQL and answer prompts must be non-empty text.")
    return sql, answer


SQL_SYSTEM_PROMPT, ANSWER_SYSTEM_PROMPT = _load_system_prompts()
SQL_PROMPT_REVISION = sha256(SQL_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
ANSWER_PROMPT_REVISION = sha256(ANSWER_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
