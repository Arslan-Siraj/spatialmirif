"""Read workflow JSON or comment-annotated JSONC without dependencies."""

import json
from pathlib import Path


def strip_jsonc_comments(text: str) -> str:
    """Blank // and /* */ comments outside strings, preserving line/column offsets.

    This is JSON with comments, not JSON5: trailing commas, unquoted keys,
    single-quoted strings and other non-JSON syntax are not enabled.
    """
    result = list(text)
    i = 0
    quoted = False
    while i < len(text):
        c = text[i]
        if quoted:
            if c == '\\':
                i += 2  # Skip an escaped character; json.loads validates escapes.
                continue
            if c == '"':
                quoted = False
        elif c == '"':
            quoted = True
        elif text.startswith('//', i):
            end = i + 2
            while end < len(text) and text[end] not in '\r\n':
                end += 1
            result[i:end] = ' ' * (end - i)
            i = end
            continue
        elif text.startswith('/*', i):
            end = text.find('*/', i + 2)
            if end < 0:
                raise json.JSONDecodeError('Unterminated block comment', text, i)
            end += 2
            result[i:end] = [c if c in '\r\n' else ' ' for c in text[i:end]]
            i = end
            continue
        i += 1
    return ''.join(result)


def load_config(path: str | Path) -> dict:
    """Read .json or .jsonc directly; workflow-specific validation remains separate."""
    path = Path(path).expanduser()
    suffix = path.suffix.lower()
    if suffix not in ('.json', '.jsonc'):
        raise ValueError(f'Expected a .json or .jsonc configuration: {path}')
    text = path.read_text(encoding='utf-8-sig')
    if suffix == '.jsonc':
        text = strip_jsonc_comments(text)
    config = json.loads(text)
    if not isinstance(config, dict):
        raise ValueError(f'Expected a JSON configuration object: {path}')
    return config
