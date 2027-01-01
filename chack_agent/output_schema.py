import json
import logging
import re
from typing import Any, Callable
from urllib.parse import unquote

from agents.agent_output import AgentOutputSchemaBase, ensure_strict_json_schema
from agents.exceptions import ModelBehaviorError

_LOGGER = logging.getLogger("chack.output_schema")


def _strip_thinking_blocks(text: str) -> str:
    """Remove <think>...</think> blocks emitted by thinking models (e.g. Qwen3).

    Returns the remaining text stripped of leading/trailing whitespace.
    """
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_json_from_thinking_output(text: str) -> str:
    """Strip <think> blocks and return the remaining text.

    If nothing remains after stripping (i.e. the model placed its entire answer
    inside a <think> block), fall back to finding the last JSON object or array
    within the thinking block itself.
    """
    stripped = _strip_thinking_blocks(text)
    if stripped:
        return stripped

    # Fallback: extract JSON from inside the <think> block
    think_match = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    if think_match:
        inner = think_match.group(1).strip()
        # Return the last JSON object/array found (model tends to put it last)
        candidates = list(re.finditer(r"\{[\s\S]*\}|\[[\s\S]*\]", inner))
        if candidates:
            return candidates[-1].group(0).strip()

    return stripped  # empty string if nothing usable found


def _extract_json_from_text(text: str) -> str:
    """Best-effort extraction of a JSON value from arbitrary free-form text.

    Models often produce output like:
      - JSON wrapped in ```json ... ``` code fences
      - Narrative sentences before or after the fence / JSON object
      - A mix of thinking prose and JSON embedded anywhere in the reply

    Strategy (in order):
    1. Entire text is a single code fence  → return its content.
    2. First code fence found anywhere     → return its content.
    3. First '{' or '[' found              → return everything from there.
    """
    stripped = text.strip()
    if not stripped:
        return stripped

    # 1 & 2: markdown code fences (full wrap or anywhere in text)
    fence_re = re.compile(r'`{3,}[a-zA-Z0-9]*[ \t]*\n?([\s\S]*?)\n?`{3,}', re.DOTALL)
    m = fence_re.search(stripped)
    if m:
        candidate = m.group(1).strip()
        if candidate:
            return candidate

    # 3: find first JSON object or array
    for ch in ('{', '['):
        idx = stripped.find(ch)
        if idx >= 0:
            return stripped[idx:]

    return stripped


def _filter_invalid_array_items(data: Any, schema: dict[str, Any]) -> Any:
    """Remove array items that are missing required properties.

    Open-weight models sometimes produce array elements that are missing one
    or more required fields.  Rather than failing the whole output, drop the
    offending items so the rest of the data can be used.
    """
    if not isinstance(data, dict) or not isinstance(schema, dict):
        return data

    props = schema.get("properties", {})
    result = dict(data)
    for key, prop_schema in props.items():
        if key not in result:
            continue
        value = result[key]
        if prop_schema.get("type") != "array" or not isinstance(value, list):
            continue
        item_schema = prop_schema.get("items", {})
        if not isinstance(item_schema, dict):
            continue
        required_fields = set(item_schema.get("required", []))
        if not required_fields:
            continue
        filtered = []
        for item in value:
            if not isinstance(item, dict):
                filtered.append(item)
                continue
            if required_fields.issubset(item.keys()):
                filtered.append(item)
            # else: silently drop the item that's missing required fields
        result[key] = filtered
    return result


def _strip_extra_properties(data: Any, schema: dict[str, Any]) -> Any:
    """Recursively remove keys not declared in a JSON schema with additionalProperties=False.

    Open-weight models often append extra fields (e.g. 'environment_context')
    that are not in the declared schema.  Rather than failing validation, prune
    them so that strict jsonschema validation can succeed.

    Also recurses into array items so that properties like 'sensitive_actions'
    whose item schema has additionalProperties=false are cleaned up too.
    """
    if not isinstance(schema, dict):
        return data

    if isinstance(data, list):
        # Recurse into each array element using the items sub-schema.
        item_schema = schema.get("items", {})
        if isinstance(item_schema, dict):
            return [_strip_extra_properties(elem, item_schema) for elem in data]
        return data

    if not isinstance(data, dict):
        return data

    props = schema.get("properties", {})
    result = {}
    for k, v in data.items():
        prop_schema = props.get(k, {})
        if isinstance(prop_schema, dict) and prop_schema.get("type") == "array" and isinstance(v, list):
            # Always recurse into array-typed properties regardless of additionalProperties flag.
            result[k] = _strip_extra_properties(v, prop_schema)
        elif schema.get("additionalProperties") is not False or k in props:
            result[k] = _strip_extra_properties(v, prop_schema)
        # else: key is not in props and additionalProperties=false → drop it
    return result


def _coerce_types(data: Any, schema: dict[str, Any]) -> Any:
    """Best-effort coercion of values that don't match the declared JSON schema types.

    Open-weight models occasionally return a list where a string is expected
    (e.g. common_vulns as ['...', '...'] instead of a single string).  Rather
    than failing hard, coerce the value to the expected type when possible.

    Handles: list/dict/number/bool → string  |  string → int/float/bool/list
    """
    if not isinstance(schema, dict) or not isinstance(data, dict):
        return data

    props = schema.get("properties", {})
    result = dict(data)
    for key, prop_schema in props.items():
        if key not in result:
            continue
        value = result[key]
        expected_type = prop_schema.get("type")
        if expected_type is None:
            continue

        if expected_type == "string" and not isinstance(value, str):
            if isinstance(value, list):
                result[key] = "\n".join(str(v) for v in value)
            elif isinstance(value, dict):
                result[key] = json.dumps(value, ensure_ascii=False)
            else:
                result[key] = str(value)

        elif expected_type in ("integer", "number") and isinstance(value, str):
            try:
                result[key] = int(value) if expected_type == "integer" else float(value)
            except (ValueError, TypeError):
                pass

        elif expected_type == "array" and isinstance(value, str):
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list):
                    result[key] = parsed
            except (ValueError, TypeError):
                result[key] = [value]

        elif expected_type == "object" and isinstance(value, str):
            try:
                parsed = json.loads(value)
                if isinstance(parsed, dict):
                    result[key] = parsed
            except (ValueError, TypeError):
                pass

        # Recurse into nested objects
        if expected_type == "object" and isinstance(result[key], dict):
            result[key] = _coerce_types(result[key], prop_schema)

    return result


def _wrap_single_array_root(data: Any, schema: dict[str, Any]) -> Any:
    """Wrap a bare item or list in the root's only property when that is an array.

    Some models answer ``{"items": [x]}`` schemas with ``x`` or ``[x]``; there
    is only one place either can belong.
    """
    properties = schema.get("properties")
    if schema.get("type") != "object" or not isinstance(properties, dict) or len(properties) != 1:
        return data
    (key, prop_schema), = properties.items()
    if not isinstance(prop_schema, dict) or prop_schema.get("type") != "array":
        return data
    if isinstance(data, list):
        return {key: data}
    if isinstance(data, dict) and data and key not in data:
        return {key: [data]}
    return data


def _wrap_single_object_root(data: Any, schema: dict[str, Any]) -> Any:
    """Put a bare or misnamed answer under the root's only property when that is an object.

    Some models answer ``{"result": {...}}`` schemas with the inner object
    itself, or with it under another name (often the schema's). Either is moved
    only when it shares a field with the inner object, so unrelated JSON (a
    tool call, a progress note) still fails validation as it is.
    """
    properties = schema.get("properties")
    if schema.get("type") != "object" or not isinstance(properties, dict) or len(properties) != 1:
        return data
    (key, prop_schema), = properties.items()
    fields = prop_schema.get("properties") if isinstance(prop_schema, dict) else None
    if not isinstance(data, dict) or key in data or not isinstance(fields, dict) or not fields:
        return data
    if len(data) == 1:
        (inner,) = data.values()
        if isinstance(inner, dict) and set(inner) & set(fields):
            return {key: inner}
    if set(data) & set(fields):
        return {key: data}
    return data


def _normalize_root_object_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if "type" in schema:
        return schema

    # OpenAI Responses requires response_format JSON schemas to have an object root.
    # Older configs may use a top-level composition of object refs instead.
    if any(key in schema for key in ("anyOf", "oneOf", "allOf")):
        normalized = dict(schema)
        normalized["type"] = "object"
        return normalized

    return schema


class JsonSchemaOutput(AgentOutputSchemaBase):
    def __init__(
        self,
        schema: dict[str, Any],
        *,
        name: str = "output_schema",
        strict: bool = True,
    ) -> None:
        if not isinstance(schema, dict):
            raise ValueError("output schema must be a JSON object")
        schema = _normalize_root_object_schema(schema)
        self._schema = ensure_strict_json_schema(schema) if strict else schema
        self._name = name or "output_schema"
        self._strict = bool(strict)

    def is_plain_text(self) -> bool:
        return False

    def name(self) -> str:
        return self._name

    def json_schema(self) -> dict[str, Any]:
        return self._schema

    def is_strict_json_schema(self) -> bool:
        return self._strict

    def _mismatch(self, exc: BaseException, data: Any) -> ModelBehaviorError:
        """The schema error, carrying every error of ``data`` so one repair turn can fix them all."""
        error = ModelBehaviorError(f"Output did not match schema: {exc}")
        try:
            import jsonschema  # type: ignore

            validator = jsonschema.validators.validator_for(self._schema)(self._schema)
            error.schema_errors = sorted(
                validator.iter_errors(data), key=lambda e: [str(part) for part in e.absolute_path]
            )[:_SCHEMA_ERRORS_LISTED]
        except Exception:
            pass
        return error

    def validate_json(self, json_str: str) -> Any:
        # Thinking models (e.g. qwen3-*-thinking-*) wrap their reasoning in
        # <think>...</think> blocks before the actual JSON answer.  Strip those
        # blocks so that json.loads sees only the structured output.
        if json_str and "<think>" in json_str:
            json_str = _extract_json_from_thinking_output(json_str)
        # First attempt: parse as-is (handles clean JSON with no wrapping).
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            # Second attempt: model may have wrapped JSON in markdown fences or
            # added narrative text before/after – extract the JSON portion and retry.
            extracted = _extract_json_from_text(json_str or "")
            try:
                data = json.loads(extracted)
            except json.JSONDecodeError as exc:
                raise ModelBehaviorError(f"Invalid JSON output: {exc}") from exc

        data = _wrap_single_array_root(data, self._schema)
        data = _wrap_single_object_root(data, self._schema)
        try:
            import jsonschema  # type: ignore

            try:
                jsonschema.validate(instance=data, schema=self._schema)
            except jsonschema.ValidationError as exc:
                # Open-weight models sometimes add extra fields not in the
                # schema.  When the only issue is additionalProperties, strip
                # the unexpected keys and re-validate instead of failing.
                err_msg = str(exc).lower()
                if "additional properties are not allowed" in err_msg:
                    data = _strip_extra_properties(data, self._schema)
                elif "is not of type" in err_msg:
                    # Model returned wrong type for a field (e.g. a list where
                    # a string is expected).  Try to coerce the values.
                    data = _coerce_types(data, self._schema)
                elif "is a required property" in err_msg:
                    # Model returned array items missing required fields.
                    # Drop the offending items rather than failing entirely.
                    data = _filter_invalid_array_items(data, self._schema)
                else:
                    raise self._mismatch(exc, data) from exc

                # Re-validate after the fix attempt.  If it still fails, raise.
                try:
                    jsonschema.validate(instance=data, schema=self._schema)
                except jsonschema.ValidationError:
                    # One last attempt: apply all fixes together.
                    data = _coerce_types(
                        _filter_invalid_array_items(
                            _strip_extra_properties(data, self._schema),
                            self._schema,
                        ),
                        self._schema,
                    )
                    try:
                        jsonschema.validate(instance=data, schema=self._schema)
                    except jsonschema.ValidationError as exc3:
                        raise self._mismatch(exc3, data) from exc3
        except ModelBehaviorError:
            raise
        except ModuleNotFoundError:
            # Best-effort validation when jsonschema isn't installed.
            pass
        except Exception as exc:
            raise ModelBehaviorError(f"Output did not match schema: {exc}") from exc

        return data


# ---------------------------------------------------------------------------
# Schema validation and the one-turn repair shared by the backends that only
# state the schema in the prompt.

SCHEMA_ERROR_MAX_CHARS = 1000
JSON_BREAK_CONTEXT_CHARS = 120
# Models that fix one named error often break another; naming all of them
# (bounded) lets one repair turn fix the answer.
_SCHEMA_ERRORS_LISTED = 6
_BOUND_UNITS = {
    "maxLength": ("above the maximum", "character"),
    "minLength": ("below the minimum", "character"),
    "maxItems": ("above the maximum", "item"),
    "minItems": ("below the minimum", "item"),
    "maxProperties": ("above the maximum", "property"),
    "minProperties": ("below the minimum", "property"),
}
# Models cannot count characters, so an over-long text also gets a word
# budget that lands below the limit. Technical prose (identifiers, paths,
# security terms) runs ~9 characters a word with its space, well above
# plain English's ~6.
_CHARACTERS_PER_WORD_TARGET = 10
_SCHEMA_ERROR_EACH_MAX_CHARS = 400


# Read the way the model meant them: raw newlines inside strings, and
# backslashes JSON does not define (a regex or shell command copied into a
# string, "grep \.py") kept as literal backslashes. Valid JSON is unchanged.
_LENIENT_DECODER = json.JSONDecoder(strict=False)
_ESCAPE_PAIR = re.compile(r"\\(.)", re.DOTALL)
_OBJECT_START = re.compile(r'\{\s*"')


def _escape_stray_backslashes(text: str) -> str:
    return _ESCAPE_PAIR.sub(
        lambda match: match.group(0) if match.group(1) in '"\\/bfnrtu' else "\\" + match.group(0),
        text,
    )


def _scan_json_values(output: str) -> tuple[list[Any], json.JSONDecodeError | None]:
    """The complete JSON values in ``output`` in order, and why the object enclosing the last did not parse.

    The error is set only when the last value sits inside an object that
    failed to decode, i.e. the value is a fragment of a broken answer, not the
    answer.
    """
    text = _escape_stray_backslashes(str(output or ""))
    idx = 0
    values: list[Any] = []
    found_start = found_end = -1
    broken: tuple[int, json.JSONDecodeError] | None = None
    while idx < len(text):
        starts = [pos for pos in (text.find("{", idx), text.find("[", idx)) if pos >= 0]
        if not starts:
            break
        start = min(starts)
        try:
            parsed, end = _LENIENT_DECODER.raw_decode(text[start:])
            values.append(parsed)
            found_start, found_end = start, start + end
            idx = start + max(end, 1)
        except json.JSONDecodeError as exc:
            if broken is None and _OBJECT_START.match(text, start):
                broken = (start, exc)
            idx = start + 1
    if broken is None or found_start < broken[0]:
        return values, None
    # Nested when the broken object is still open at the value and the text
    # after the value closes it again (a truncated draft followed by a
    # complete answer is not).
    before, after = text[broken[0]:found_start], text[found_end:]
    depth = before.count("{") + before.count("[") - before.count("}") - before.count("]")
    nested = 0 < depth <= after.count("}") + after.count("]")
    return values, broken[1] if nested else None


_CLOSERS = {"{": "}", "[": "]"}
_KEY_FOLLOWS = re.compile(r'\s*:')
# Closing brackets end a string only when the answer goes on or ends after them;
# a quoted JSON sample inside a text has more text or a quote there.
_CLOSE_FOLLOWS = r'(?:[}\]]\s*)+(?:,\s*["{\[]|```|$)|$'
_MEMBER_FOLLOWS = re.compile(r'\s*(?:,\s*"(?:[^"\\]|\\.)*"\s*:|' + _CLOSE_FOLLOWS + ")")
_ITEM_FOLLOWS = re.compile(r'\s*(?:,\s*(?:["{\[\-\d]|true|false|null)|' + _CLOSE_FOLLOWS + ")")


def _mend_json_syntax(text: str, *, extra_closer: bool) -> str:
    """Escape quotes that cannot end their string and balance the closing brackets.

    ``text`` starts at the opening brace of the answer. Both mistakes are common
    when a model writes a long answer that quotes code or JSON output. A closing
    bracket that does not fit is either one too many (``extra_closer``) or the
    sign that the ones before it are missing. A list with an escaped quote and
    more than one item is left broken: its quotes may be text or item ends. The
    rest is a guess at what was meant: a caller must check it against the schema.
    """
    out: list[str] = []
    # Each open container, whether an object is waiting for a key, and for a list
    # whether a quote of its texts was escaped and whether an item ended.
    stack: list[list[Any]] = []
    open_counts = {"{": 0, "[": 0}

    def ambiguous_list() -> bool:
        opener, _, escaped, item_ended = stack[-1]
        return opener == "[" and escaped and item_ended

    index, in_string, is_key = 0, False, False
    while index < len(text):
        char = text[index]
        index += 1
        if in_string:
            if char == "\\":
                out.append(text[index - 1:index + 1])
                index += 1
                continue
            if char == '"':
                follows = _KEY_FOLLOWS if is_key else _MEMBER_FOLLOWS if stack[-1][0] == "{" else _ITEM_FOLLOWS
                if not follows.match(text, index):
                    out.append('\\"')
                    stack[-1][2] = True
                    if ambiguous_list():
                        return text
                    continue
                in_string = False
            out.append(char)
            continue
        if char == '"':
            in_string, is_key = True, stack[-1][0] == "{" and stack[-1][1]
        elif char in _CLOSERS:
            stack.append([char, True, False, False])
            open_counts[char] += 1
        elif char in "}]":
            matching_opener = "{" if char == "}" else "["
            if not open_counts[matching_opener]:
                continue  # Nothing it could close.
            if extra_closer and stack[-1][0] != matching_opener:
                continue
            while stack[-1][0] != matching_opener:
                opener = stack.pop()[0]
                open_counts[opener] -= 1
                out.append(_CLOSERS[opener])
            stack.pop()
            open_counts[matching_opener] -= 1
        elif char == ":":
            stack[-1][1] = False
        elif char == ",":
            stack[-1][1] = stack[-1][3] = True
            if ambiguous_list():
                return text
        out.append(char)
        if not stack:
            break
    rest = text[index:].lstrip("}] \t\r\n").rstrip()
    if in_string or rest not in ("", "```"):
        # Cut off inside a text, or closed before the reply ends: what follows
        # may be the rest of a text, more members or the real answer.
        return text
    return "".join(out + [_CLOSERS[opener] for opener, *_ in reversed(stack)])


def _unique_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    members = dict(pairs)
    if len(members) != len(pairs):
        raise ValueError("duplicate member")
    return members


_MENDED_DECODER = json.JSONDecoder(strict=False, object_pairs_hook=_unique_members)


def _contains_text(data: Any) -> bool:
    if isinstance(data, str):
        return True
    if isinstance(data, list):
        return any(_contains_text(item) for item in data)
    if isinstance(data, dict):
        return any(_contains_text(value) for value in data.values())
    return False


def _declares_every_member(data: Any, schema: Any) -> bool:
    """Whether repaired structure has only required members and no ambiguous text-item boundary."""
    if isinstance(data, list):
        # Text nested in an item can swallow that item's closing syntax and the
        # apparent separator before another item, not only a direct string item.
        # Combined quote/bracket repairs cannot distinguish those readings.
        if len(data) > 1 and any(_contains_text(item) for item in data):
            return False
        items = schema.get("items") if isinstance(schema, dict) else None
        return all(_declares_every_member(item, items) for item in data)
    if not isinstance(data, dict) or not data:
        return True
    if not isinstance(schema, dict):
        return False
    properties, required = schema.get("properties"), schema.get("required")
    if not isinstance(properties, dict) or not isinstance(required, list):
        return False
    return all(
        key in properties
        and key in required
        and _declares_every_member(value, properties[key])
        for key, value in data.items()
    )


# A text, a bracket or a bare word. A quote ends its text only where JSON can go on
# after it, so that unescaped quotes inside a text do not open or close anything.
_LOOSE_TOKEN = re.compile(
    r'"(?:\\.|[^"\\]|"(?!\s*(?:[:,}\]]|$)|\s+"))*(?:"|$)'
    r'|[^\s{}\[\],:"]+"(?=\s*[,}\]])|[{}\[\]]|[^\s{}\[\],:"]+', re.DOTALL
)
_MEMBER_AFTER_CLOSE = re.compile(
    r'[}\]\s]*,?\s*(?:"(?P<quoted>(?:[^"\\]|\\.)*)"|'
    r'(?P<bare>[^\s{}\[\],:"]+))\s*:'
)
_MISSING_VALUE_QUOTE_BEFORE_MEMBER = re.compile(
    r'(:\s*"(?:\\.|[^"\\])*)([}\]])(?=\s*,?\s*(?:"(?:[^"\\]|\\.)*"|[^\s{}\[\],:"]+)\s*:)'
)
_CLOSED_EARLY = "The object ends before its last fields"


def _root_keys(text: str) -> set[str]:
    """The field names of the outer object of a broken reply, whatever separators it lacks."""
    keys: set[str] = set()
    # Reveal a container boundary swallowed by a missing value quote. This is
    # only for key collection; the answer itself remains invalid JSON.
    text = _MISSING_VALUE_QUOTE_BEFORE_MEMBER.sub(r'\1"\2', text)
    stack: list[str] = []
    for token in _LOOSE_TOKEN.finditer(text):
        word = token.group()
        if word in _CLOSERS:
            stack.append(word)
        elif word in "}]":
            matching = "{" if word == "}" else "["
            if len(stack) > 1 and stack[-1] == matching:
                stack.pop()
            # Ignore a mismatched closer, and keep the root open so fields after
            # an extra root closer are still recognized as root fields.
        elif stack == ["{"] and _KEY_FOLLOWS.match(text, token.end()):
            try:
                keys.add(str(_LENIENT_DECODER.decode(word)))
            except json.JSONDecodeError:
                keys.add(word.strip('"'))
    return keys


def _broken_answer(output: str, fields: set[str] | None = None) -> tuple[str, json.JSONDecodeError] | None:
    """The reply from its opening brace and why it does not parse, when the reply itself is a broken object.

    An object closed too early parses, but leaves its last fields behind it.
    """
    text = str(output or "").strip()
    text = text.removeprefix("```json").removeprefix("```").lstrip()
    if not text.startswith("{"):
        return None
    text = _escape_stray_backslashes(text)
    try:
        _value, end = _LENIENT_DECODER.raw_decode(text)
    except json.JSONDecodeError as exc:
        return text, exc
    member = _MEMBER_AFTER_CLOSE.match(text, end)
    if member is not None:
        key = member.group("bare")
        if key is None:
            try:
                key = str(_LENIENT_DECODER.decode(f'"{member.group("quoted")}"'))
            except json.JSONDecodeError:
                key = member.group("quoted")
        if fields is None or key in fields:
            return text, json.JSONDecodeError(_CLOSED_EARLY, text, end)
    return None


def _mended_answer(text: str, schema: dict[str, Any]) -> str:
    """The broken answer as JSON that matches the schema exactly, or "" when mending it would be a guess."""
    import jsonschema  # type: ignore

    readings: list[Any] = []
    for extra_closer in (False, True):
        try:
            data = _MENDED_DECODER.decode(_mend_json_syntax(text, extra_closer=extra_closer))
            jsonschema.validate(instance=data, schema=schema)
        except (ValueError, IndexError, RecursionError, jsonschema.ValidationError, jsonschema.SchemaError):
            continue
        if _declares_every_member(data, schema) and data not in readings:
            readings.append(data)
    return json.dumps(readings[0], ensure_ascii=False) if len(readings) == 1 else ""


def extract_last_json_value(output: str) -> Any | None:
    """The last complete JSON object or array embedded anywhere in ``output``."""
    values = _scan_json_values(output)[0]
    return values[-1] if values else None


def _json_path(path: Any) -> str:
    text = ""
    for part in path or ():
        if isinstance(part, int):
            text += f"[{part}]"
        else:
            text += f".{part}" if text else str(part)
    return text or "the top level"


def _safe_validation_path(error: Any) -> str:
    """Keep schema-declared path names and indexes, masking dynamic output keys."""
    schema_parts = set(getattr(error, "absolute_schema_path", ()) or ())
    path = [part if isinstance(part, int) or part in schema_parts else "<key>"
            for part in (getattr(error, "absolute_path", ()) or ())]
    return _json_path(path)


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: max(0, limit - 3)].rstrip() + "..."


def _validation_error_text(error: Any) -> str:
    """Describe a failed constraint without echoing any model-supplied value."""
    path = getattr(error, "absolute_path", None)
    validator = getattr(error, "validator", None)
    if not isinstance(validator, str) or path is None:
        return ""
    bound = _BOUND_UNITS.get(validator)
    instance = getattr(error, "instance", None)
    if bound and isinstance(instance, (str, list, dict)):
        # The bare "... is too long" leaves the model guessing how much to cut.
        direction, unit = bound
        limit = getattr(error, "validator_value", "?")
        text = f"{unit} count {len(instance)} is {direction} {limit} (at {_safe_validation_path(error)})"
        if isinstance(instance, str) and direction == "above the maximum" and isinstance(limit, int):
            text += f"; rewrite it in at most {max(1, limit // _CHARACTERS_PER_WORD_TARGET)} words"
        return _clip(text, _SCHEMA_ERROR_EACH_MAX_CHARS)
    if validator == "required" and isinstance(instance, dict):
        missing = [name for name in (error.validator_value or [])
                   if isinstance(name, str) and name not in instance]
        named = re.fullmatch(r"'([^']+)' is a required property", str(getattr(error, "message", "")))
        field = named.group(1) if named and named.group(1) in missing else (missing[0] if missing else None)
        message = f"{field!r} is a required property" if field else "A required property is missing"
    elif validator == "type":
        expected = error.validator_value
        types = expected if isinstance(expected, list) else [expected]
        safe_types = [name for name in types if name in {
            "null", "boolean", "object", "array", "number", "integer", "string"}]
        message = (f"Value is not of type {', '.join(repr(name) for name in safe_types)}"
                   if safe_types else "Value has the wrong type")
    elif validator in {"anyOf", "oneOf"}:
        message = "Value does not match an allowed schema; check fields for the selected variant"
    elif validator == "additionalProperties":
        message = "Object has properties outside the schema"
    elif validator in {"enum", "const"}:
        message = "Value is not one of the allowed values"
    elif validator == "pattern":
        message = "Value does not match the required pattern"
    elif validator == "format":
        message = "Value does not match the required format"
    else:
        message = "Value violates a schema constraint"
    return _clip(f"{message} (at {_safe_validation_path(error)})", _SCHEMA_ERROR_EACH_MAX_CHARS)


def short_schema_error(exc: BaseException) -> str:
    """A short, bounded reason an answer failed the schema.

    jsonschema's own message embeds the whole schema and instance; this keeps
    only what failed and where.
    """
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, json.JSONDecodeError):
            return _clip(f"Invalid JSON output: {cause.msg} (line {cause.lineno} column {cause.colno})", SCHEMA_ERROR_MAX_CHARS)
        listed = [text for text in map(_validation_error_text, getattr(cause, "schema_errors", None) or []) if text]
        if len(listed) > 1:
            return _clip("; ".join(listed), SCHEMA_ERROR_MAX_CHARS)
        text = _validation_error_text(cause)
        if text:
            return text
        cause = cause.__cause__
    return "Schema validation failed"


def _load_schema(schema: Any) -> dict[str, Any] | None:
    if isinstance(schema, str):
        try:
            schema = json.loads(schema)
        except json.JSONDecodeError:
            return None
    return schema if isinstance(schema, dict) and schema else None


def validate_schema_output(
    output: str,
    schema: Any,
    *,
    name: str = "output_schema",
    strict: bool = True,
) -> tuple[str, str]:
    """Return ``(schema-shaped JSON text, "")`` or ``(output as given, short error)``.

    The answer itself is tried first, then the JSON values embedded in it from
    the last to the first: a model may follow its answer with a second, smaller
    JSON document (a summary, a note, a tool call). A broken object is never
    replaced by a value inside or after it.
    """
    loaded = _load_schema(schema)
    if loaded is None:
        return output, ""
    validator = JsonSchemaOutput(loaded, name=name or "output_schema", strict=strict)
    values, broken = _scan_json_values(output or "")
    broken_answer = _broken_answer(output)
    reported_broken_answer = _broken_answer(output, _top_level_schema_fields(loaded))
    # Values inside or after a broken object may be fragments of it, and nothing
    # tells a fragment from an answer written again below it: neither is taken.
    # An object that is complete before its stray last fields is still the answer.
    closed_early = broken_answer is not None and broken_answer[1].msg == _CLOSED_EARLY
    if closed_early:
        embedded = values[:1]
    else:
        embedded = [] if broken is not None or broken_answer is not None else list(reversed(values))
    candidates = [output or ""] + [json.dumps(value, ensure_ascii=False) for value in embedded]
    errors: list[BaseException] = []
    for candidate in candidates:
        try:
            return json.dumps(validator.validate_json(candidate), ensure_ascii=False), ""
        except Exception as exc:
            errors.append(exc)
    if broken_answer is not None and not closed_early:
        try:
            mended = _mended_answer(broken_answer[0], loaded)
        except Exception:  # noqa: BLE001 - syntax correction must not replace the existing repair path
            mended = ""
        if mended:
            try:
                answer = json.dumps(validator.validate_json(mended), ensure_ascii=False)
            except Exception:  # noqa: BLE001 - the reported error is the one of the answer as given
                pass
            else:
                _LOGGER.info("Corrected the JSON syntax of an answer: %s (answer: %s)",
                             short_schema_error(broken_answer[1]), answer_excerpt(output))
                return answer, ""
    if broken is not None:
        # The only parsable value is a fragment of the answer; its schema
        # errors would send the model after fields it did write.
        return output, short_schema_error(broken)
    if reported_broken_answer is not None:
        # Same for a reply that is itself a broken object whose brackets do not
        # balance, whatever fields the values inside or after it have: the reply
        # has to be written again in full either way.
        return output, short_schema_error(reported_broken_answer[1])
    if embedded:
        # A schema mismatch says more than a parse error of the surrounding
        # prose, and the largest value is the answer the model meant.
        largest = max(range(len(embedded)), key=lambda index: len(candidates[index + 1]))
        exc = errors[largest + 1]
        if not isinstance(exc.__cause__, json.JSONDecodeError):
            return output, _with_answer_keys(short_schema_error(exc), embedded[largest])
    return output, short_schema_error(errors[0])


def _with_answer_keys(error: str, answer: Any) -> str:
    """Name the keys the answer did have when its top-level fields are missing.

    "'results' is a required property" alone does not tell a model that it
    answered with one result item, or with a tool call, instead of the object.
    """
    if not isinstance(answer, dict) or "required property (at the top level)" not in error:
        return error
    noun = "key" if len(answer) == 1 else "keys"
    return f"{error}; the answer had {len(answer)} other top-level {noun}"


def _json_break(error: str, answer: str, *other_text: str) -> str:
    """Where a broken JSON answer stops parsing, as its own text: a model cannot count to a column."""
    broken = _broken_answer(answer) if error.startswith("Invalid JSON output") else None
    if broken is None:
        return ""
    text, pos = broken[0], broken[1].pos
    before, after = text[max(0, pos - JSON_BREAK_CONTEXT_CHARS):pos], text[pos:pos + JSON_BREAK_CONTEXT_CHARS]
    marker = "<<<HERE>>>"
    suffix = 1
    context = "".join((error, before, after, *other_text))
    while marker in context:
        marker = f"<<<HERE_{suffix}>>>"
        suffix += 1
    return (f"The JSON of that answer breaks at or just before {marker}; check its quotes, commas and brackets there:\n"
            f"{before}{marker}{after}\n")


def schema_repair_prompt(schema_error: str, schema: Any, *, name: str = "output_schema", answer: str = "") -> str:
    """The user turn asking for the answer again in the required shape."""
    loaded = _load_schema(schema)
    schema_text = (
        json.dumps(loaded, ensure_ascii=False, separators=(",", ":"))
        if loaded is not None
        else str(schema or "")
    )
    schema_name = str(name or "").strip() or "output_schema"
    return (
        f"Your final answer does not match the required output schema `{schema_name}`: "
        f"{_clip(schema_error, SCHEMA_ERROR_MAX_CHARS)}\n"
        f"{_json_break(schema_error, answer, schema_text, schema_name)}"
        "Reply again with only the complete final answer, keeping every item and field of your previous "
        "answer and changing only what the error names, as one JSON object that matches this schema, "
        "with no text before or after it:\n"
        f"{schema_text}"
    )


def unfinished_task_prompt(schema_error: str, schema: Any, *, name: str = "output_schema") -> str:
    """The user turn for a reply that is empty, prose with no JSON answer, or a JSON object with none of the
    answer's fields.

    Such a reply means the model stopped before answering (often after a tool
    call, or writing one as text), so asking it to reshape that reply would
    only get the same thing back.
    """
    loaded = _load_schema(schema)
    schema_text = (
        json.dumps(loaded, ensure_ascii=False, separators=(",", ":"))
        if loaded is not None
        else str(schema or "")
    )
    schema_name = str(name or "").strip() or "output_schema"
    return (
        f"Your reply is not the final answer `{schema_name}`: {_clip(schema_error, SCHEMA_ERROR_MAX_CHARS)}\n"
        "A tool call written as text is not run. If the task is not finished, continue it by calling your "
        "tools; when it is done, reply with only the complete final answer as one JSON object that matches "
        "this schema, with no text before or after it:\n"
        f"{schema_text}"
    )


def _top_level_schema_fields(schema: Any) -> set[str]:
    """Fields declared for the root object, including local references and compositions."""
    root = _load_schema(schema)
    if root is None:
        return set()

    def local_reference(reference: str) -> Any:
        fragment = unquote(reference[1:])
        target: Any = root
        if not fragment:
            return target
        if not fragment.startswith("/"):
            return None
        for token in fragment[1:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if isinstance(target, dict):
                target = target.get(token)
            elif isinstance(target, list) and token.isdigit() and int(token) < len(target):
                target = target[int(token)]
            else:
                return None
        return target

    def visit(node: Any, seen: set[int]) -> set[str]:
        if not isinstance(node, dict) or id(node) in seen:
            return set()
        seen.add(id(node))
        properties = node.get("properties")
        fields = {key for key in properties if isinstance(key, str)} if isinstance(properties, dict) else set()
        reference = node.get("$ref")
        if isinstance(reference, str) and reference.startswith("#"):
            fields.update(visit(local_reference(reference), seen))
        for keyword in ("allOf", "anyOf", "oneOf"):
            alternatives = node.get(keyword)
            if isinstance(alternatives, list):
                for alternative in alternatives:
                    fields.update(visit(alternative, seen))
        return fields

    return visit(root, set())


def _shares_no_answer_field(output: str, schema: Any) -> bool:
    """Whether the reply is not an attempt at the answer: empty, prose with no JSON answer in it (a plan or a
    progress note), or a JSON object with none of the answer's fields."""
    text = str(output or "").strip()
    if not text:
        return True
    fields = _top_level_schema_fields(schema)
    if not fields:
        return False
    values, broken = _scan_json_values(text)
    broken_answer = _broken_answer(text, fields)
    if broken is not None or broken_answer is not None:
        # The values that parse are only fragments of a malformed object: its own keys say what it is.
        malformed = broken_answer[0] if broken_answer is not None else text[_OBJECT_START.search(text).start():]
        keys = _root_keys(malformed)
        if keys:
            return not keys & fields
    answer = values[-1] if values else None
    if answer is None:
        # A reply that starts as JSON but breaks is a malformed answer; one that starts as prose is not an answer.
        return not text.removeprefix("```json").removeprefix("```").lstrip().startswith(("{", "["))
    return isinstance(answer, dict) and bool(answer) and not (set(answer) & fields)


def answer_excerpt(output: str) -> str:
    """Describe answer size and parse position without logging answer content."""
    text = str(output or "")
    if not text.strip():
        return "empty reply"
    starts = [pos for pos in (text.find("{"), text.find("[")) if pos >= 0]
    start = min(starts) if starts else 0
    try:
        _LENIENT_DECODER.decode(_escape_stray_backslashes(text[start:]))
        position = None
    except json.JSONDecodeError as exc:
        position = start + exc.pos
    return f"{len(text)} chars, invalid JSON near character {position}" if position is not None else f"{len(text)} chars"


def is_backend_error_output(output: str) -> bool:
    return str(output or "").strip().lower().startswith("error:")


def repair_schema_output(
    output: str,
    *,
    schema: Any,
    name: str = "output_schema",
    strict: bool = True,
    resumable: bool,
    run_turn: Callable[[str], tuple[str, list[Any], Any]],
    label: str = "agent",
) -> tuple[str, list[Any], list[Any]]:
    """Validate a CLI answer and give the same session one turn to fix it.

    Returns ``(answer, steps of the repair turn, raw responses of the repair
    turn)``. The answer is the schema-shaped JSON when the first answer or the
    repair validates, otherwise the latest output as given. Backend errors are
    returned untouched, and no repair runs without a session to resume.
    """
    if _load_schema(schema) is None or is_backend_error_output(output):
        return output, [], []
    normalized, error = validate_schema_output(output, schema, name=name, strict=strict)
    if not error:
        return normalized, [], []
    if not resumable:
        _LOGGER.warning("%s answer did not match the output schema; no session to repair it in: %s", label, error)
        return output, [], []
    if _shares_no_answer_field(output, schema):
        _LOGGER.warning("%s reply has none of the answer's fields; asking it to finish the task: %s (answer: %s)",
                        label, error, answer_excerpt(output))
        prompt = unfinished_task_prompt(error, schema, name=name)
    else:
        _LOGGER.warning("%s answer did not match the output schema; asking for a repair: %s (answer: %s)",
                        label, error, answer_excerpt(output))
        prompt = schema_repair_prompt(error, schema, name=name, answer=output)
    repaired, steps, raw = run_turn(prompt)
    raw_responses = list(getattr(raw, "raw_responses", None) or [])
    if is_backend_error_output(repaired):
        _LOGGER.warning("%s schema repair turn failed", label)
        return repaired, list(steps or []), raw_responses
    restored = _restore_dropped_lists(output, repaired, schema, name=name, strict=strict, label=label)
    if restored is not None:
        return restored, list(steps or []), raw_responses
    normalized, error = validate_schema_output(repaired, schema, name=name, strict=strict)
    if error:
        _LOGGER.warning("%s answer still did not match the output schema after a repair turn: %s (answer: %s)",
                        label, error, answer_excerpt(repaired))
        return repaired, list(steps or []), raw_responses
    return normalized, list(steps or []), raw_responses


def _restore_dropped_lists(
    original: str, repaired: str, schema: Any, *, name: str, strict: bool, label: str
) -> str | None:
    """The repaired answer with the top-level lists it emptied or left out put back.

    Asked to fix one field, some models resend only that field, or an empty
    list for the rest, which discards the work of the whole run. A list the
    first answer filled is kept when the merged answer validates; otherwise
    (or when nothing was dropped) this returns None.
    """
    first = extract_last_json_value(original)
    answer = extract_last_json_value(repaired)
    if not isinstance(first, dict) or not isinstance(answer, dict):
        return None
    dropped = [key for key, value in first.items() if isinstance(value, list) and value and not answer.get(key)]
    if not dropped:
        return None
    merged, error = validate_schema_output(
        json.dumps({**answer, **{key: first[key] for key in dropped}}, ensure_ascii=False),
        schema,
        name=name,
        strict=strict,
    )
    if error:
        return None
    _LOGGER.warning("%s repair turn dropped %s populated list(s); keeping the first answer's", label, len(dropped))
    return merged


def answer_repair_turns(model: str, configured: int = 0) -> int:
    """Repair turns a rejected final answer gets in its session.

    GPT and Claude models usually fix a named error in one turn. DeepSeek gets
    three because it can fix one field while leaving another invalid; other
    models get two. A config override stays finite at three turns.
    """
    if configured:
        return max(1, min(3, int(configured)))
    bare = str(model or "").strip().lower().rsplit("/", 1)[-1]
    if "claude" in bare or bare.startswith(("gpt", "codex")) or re.match(r"o\d", bare):
        return 1
    if bare.startswith("deepseek"):
        return 3
    return 2


def final_answer_rejection(
    output: str,
    *,
    schema: Any = None,
    name: str = "output_schema",
    strict: bool = True,
    validator: Callable[[str], str] | None = None,
) -> str:
    """Why a final answer is unusable, or "" when it is accepted.

    The answer must match the output schema and pass the caller's validator,
    which returns an error message (or raises) for rules a schema cannot state.
    Backend errors and empty answers are not answers to repair.
    """
    if not str(output or "").strip() or is_backend_error_output(output):
        return ""
    if _load_schema(schema) is not None:
        output, error = validate_schema_output(output, schema, name=name, strict=strict)
        if error:
            return error
    if validator is None:
        return ""
    try:
        return str(validator(output) or "").strip()
    except Exception as exc:  # the validator reports the rejection by raising
        return str(exc).strip() or type(exc).__name__


def answer_repair_prompt(rejection: str, *, structured: bool, answer: str = "") -> str:
    """The user turn asking to fix a rejected final answer."""
    shape = (
        "as one JSON document matching the required output schema, with no text before or after it"
        if structured
        else "in the same format"
    )
    return (
        f"Your final answer was rejected: {_clip(rejection, SCHEMA_ERROR_MAX_CHARS)}\n"
        f"{_json_break(rejection, answer) if structured else ''}"
        f"Fix that and reply again with only the complete corrected final answer {shape}."
    )
