import re
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "chack_agent" / "output_schema.py"
SPEC = importlib.util.spec_from_file_location("output_schema_module", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
JsonSchemaOutput = MODULE.JsonSchemaOutput


def test_json_schema_output_normalizes_composition_root_to_object():
    schema = {
        "$defs": {
            "Success": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
            "Failure": {
                "type": "object",
                "properties": {"error": {"type": "string"}},
                "required": ["error"],
                "additionalProperties": False,
            },
        },
        "anyOf": [
            {"$ref": "#/$defs/Success"},
            {"$ref": "#/$defs/Failure"},
        ],
    }

    output = JsonSchemaOutput(schema, strict=False)

    assert output.json_schema()["type"] == "object"
    assert "anyOf" in output.json_schema()


validate_schema_output = MODULE.validate_schema_output
repair_schema_output = MODULE.repair_schema_output
SCHEMA_ERROR_MAX_CHARS = MODULE.SCHEMA_ERROR_MAX_CHARS

_FINDING_SCHEMA = {
    "type": "object",
    "properties": {
        "result": {
            "type": "object",
            "properties": {
                "assessment": {"type": "string"},
                "severity": {"type": "integer"},
            },
            "required": ["assessment", "severity"],
            "additionalProperties": False,
        }
    },
    "required": ["result"],
    "additionalProperties": False,
}


def test_missing_required_property_is_reported_with_its_path():
    answer = '{"result": {"severity": 3}}'

    output, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert output == answer
    assert error == "'assessment' is a required property (at result)"


def test_wrong_type_error_stays_short_even_for_a_huge_value():
    huge = ["x" * 5000]
    answer = json.dumps({"result": {"assessment": "ok", "severity": huge}})

    output, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert output == answer
    assert len(error) <= SCHEMA_ERROR_MAX_CHARS
    assert "is not of type 'integer'" in error
    assert error.endswith("(at result.severity)")
    # Neither the schema nor the whole value is echoed back.
    assert "x" * 200 not in error
    assert "additionalProperties" not in error


def test_invalid_json_is_reported_briefly():
    answer = "I found three issues; see the summary above. " * 50

    output, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert output == answer
    assert error.startswith("Invalid JSON output")
    assert len(error) <= SCHEMA_ERROR_MAX_CHARS


def test_json_embedded_in_prose_is_normalized():
    answer = 'Done. Final: {"result": {"assessment": "ok", "severity": 2}} Thanks.'

    output, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert error == ""
    assert json.loads(output) == {"result": {"assessment": "ok", "severity": 2}}


_COMMANDS_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "proof": {"type": "object"}},
                "required": ["command"],
            },
        },
        "error": {"type": "string"},
    },
    "required": ["results", "error"],
}

# Syntax correction needs every populated object member to be explicitly
# required; otherwise quoted JSON inside a text has another schema-valid reading.
_CORRECTABLE_COMMANDS_SCHEMA = json.loads(json.dumps(_COMMANDS_SCHEMA))
_CORRECTABLE_COMMAND_ITEM = _CORRECTABLE_COMMANDS_SCHEMA["properties"]["results"]["items"]
_CORRECTABLE_COMMAND_ITEM["properties"]["proof"] = {
    "type": "object",
    "properties": {"status": {"type": "integer"}},
    "required": ["status"],
    "additionalProperties": False,
}
_CORRECTABLE_COMMAND_ITEM["required"] = ["command", "proof"]


def test_stray_backslashes_and_raw_newlines_are_read_as_the_model_meant_them():
    answer = (
        "Verified.\n```json\n"
        '{"results": [{"command": "grep -E \'id=\\d+\' app\\.py\nexit", "proof": {"status": 200}}],'
        ' "error": ""}\n```'
    )

    output, error = validate_schema_output(answer, _COMMANDS_SCHEMA, strict=False)

    assert error == ""
    assert json.loads(output) == {
        "results": [{"command": "grep -E 'id=\\d+' app\\.py\nexit", "proof": {"status": 200}}],
        "error": "",
    }


def test_valid_escapes_are_left_exactly_as_written():
    value = {"results": [{"command": 'echo "a\\\\.b" \\ \t \u00e9'}], "error": ""}

    output, error = validate_schema_output(json.dumps(value), _COMMANDS_SCHEMA, strict=False)

    assert error == ""
    assert json.loads(output) == value


def test_a_broken_answer_reports_its_syntax_error_not_its_fragments_shape():
    # The unescaped quotes break the whole answer; the nested proof object
    # still parses but is not the answer, so its missing fields must not be
    # what the model is asked to fix.
    answer = '{"results": [{"command": "echo "hi"", "proof": {"status": 200}}]}'

    output, error = validate_schema_output(answer, _COMMANDS_SCHEMA, strict=False)

    assert output == answer
    assert error.startswith("Invalid JSON output: Expecting ',' delimiter")
    assert "required property" not in error


@pytest.mark.parametrize(
    "written, meant",
    [
        # Quotes inside a text: a word, one at its end, a JSON sample, one before a comma.
        ('echo "hi" done', None),
        ('echo "hi"', None),
        ('got {"status":"ok"} and {"a":["b"]}', None),
        ('got {"status":"ok"}', None),
        ('sent "a", then "b": both failed', None),
        # A correct escape next to a missing one.
        (r'grep \"x\" "y"', 'grep "x" "y"'),
    ],
)
def test_unescaped_quotes_inside_a_text_are_read_as_text(written, meant):
    answer = '{"results": [{"command": "' + written + '", "proof": {"status": 200}}], "error": ""}'

    output, error = validate_schema_output(answer, _CORRECTABLE_COMMANDS_SCHEMA, strict=False)

    assert error == ""
    assert json.loads(output) == {
        "results": [{"command": meant or written, "proof": {"status": 200}}], "error": "",
    }


@pytest.mark.parametrize(
    "answer",
    [
        '{"results": [{"command": "id", "proof": {"status": 200}], "error": ""}',
        '{"results": [{"command": "id", "proof": {"status": 200}}}], "error": ""}',
        '{"results": [{"command": "id", "proof": {"status": 200}}], "error": ""',
        '```json\n{"results": [{"command": "id", "proof": {"status": 200}], "error": ""}\n```',
    ],
    ids=["missing", "extra", "missing-last", "fenced"],
)
def test_misplaced_closing_brackets_are_balanced(answer):
    output, error = validate_schema_output(answer, _CORRECTABLE_COMMANDS_SCHEMA, strict=False)

    assert error == ""
    assert json.loads(output) == {"results": [{"command": "id", "proof": {"status": 200}}], "error": ""}


def test_text_that_can_be_read_as_optional_members_is_not_corrected():
    # This can also mean one command whose text ends with the quoted JSON
    # fragment: run \", \"proof\":{\"status\":\"ok
    answer = '{"results":[{"command":"run ", "proof":{"status":"ok"}], "error":""}'

    output, error = validate_schema_output(answer, _COMMANDS_SCHEMA, strict=False)

    assert output == answer
    assert error


_GAPS_SCHEMA = {
    "type": "object",
    "properties": {
        "gaps": {"type": "array", "items": {"type": "string"}},
        "error": {"type": "string"},
    },
    "required": ["gaps", "error"],
    "additionalProperties": False,
}


@pytest.mark.parametrize("gaps", [
    '"The labels are "primary", "secondary" in this report"',
    '"The labels are "primary", "secondary""',
    '""primary", "secondary" are labels"',
    '"first", "the "second" one"',
])
def test_quotes_that_may_end_a_list_item_are_not_corrected(gaps):
    answer = '{"gaps":[' + gaps + '],"error":""}'

    output, error = validate_schema_output(answer, _GAPS_SCHEMA, strict=False)

    assert output == answer
    assert error


@pytest.mark.parametrize("rest", [
    ' then done","severity":2}}',
    " and a note after the answer.",
    "\n```\nDone.",
])
def test_an_answer_followed_by_other_text_is_not_corrected(rest):
    answer = '{"result":{"assessment":"saw "draft","severity":1}}' + rest

    output, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert output == answer
    assert error


@pytest.mark.parametrize("value", ["result", "other"])
@pytest.mark.parametrize("shape", [
    '{"command": "%s", "args": {"text": "a "b" c"}}',
    '{"command": "say "%s" now", "args": {"result": 1}}',
])
def test_a_broken_tool_call_that_mentions_an_answer_field_is_sent_back_to_finish_the_task(shape, value):
    answer = shape % value
    _normalized, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert _first_turn_prompt(answer) == MODULE.unfinished_task_prompt(error, _FINDING_SCHEMA)


def test_a_broken_answer_with_an_escaped_top_level_field_gets_the_reshape_repair():
    answer = r'{"\u0072esult":{"assessment":"the "admin" panel"}}'
    _normalized, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert _first_turn_prompt(answer) == MODULE.schema_repair_prompt(error, _FINDING_SCHEMA, answer=answer)


def test_quotes_in_the_only_text_of_a_list_are_read_as_text():
    answer = '{"gaps":["The "admin" label"],"error":""}'

    output, error = validate_schema_output(answer, _GAPS_SCHEMA, strict=False)

    assert error == ""
    assert json.loads(output) == {"gaps": ['The "admin" label'], "error": ""}


def test_separate_text_items_that_can_be_one_text_are_not_corrected():
    # The apparent separator can instead be unescaped quote/comma/quote text.
    # A missing final brace must not make that choice on the model's behalf.
    answer = '{"gaps":["first","second"],"error":""'

    output, error = validate_schema_output(answer, _GAPS_SCHEMA, strict=False)

    assert output == answer
    assert error


def test_text_and_object_items_that_can_be_one_text_are_not_corrected():
    item = {
        "type": ["string", "object"],
        "properties": {"x": {"type": "string"}},
        "required": ["x"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {
            "error": {"type": "string"},
            "gaps": {"type": "array", "items": item},
        },
        "required": ["error", "gaps"],
        "additionalProperties": False,
    }
    # The selected reading is ["prefix", {"x": "suffix"}]. Escaping the
    # apparent separator and balancing the reversed closers instead yields
    # the schema-valid single item 'prefix",{"x":"suffix'.
    answer = '{"error":"","gaps":["prefix",{"x":"suffix"}]'

    output, error = validate_schema_output(answer, schema, strict=False)

    assert output == answer
    assert error


def test_text_inside_separate_object_items_that_can_be_one_text_is_not_corrected():
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                    "additionalProperties": False,
                },
            },
            "error": {"type": "string"},
        },
        "required": ["items", "error"],
        "additionalProperties": False,
    }
    # The selected reading has two objects. Escaping the apparent boundary
    # instead gives one object whose text is 'first"},{"text":"second'.
    answer = '{"items":[{"text":"first"},{"text":"second"}],"error":""'

    output, error = validate_schema_output(answer, schema, strict=False)

    assert output == answer
    assert error


@pytest.mark.parametrize("secret", ["!@#$%^&*()_+-=", "\U0001f511\U0001f512\U0001f4a3", "\u043a\u043b\u044e\u0447"])
def test_no_log_of_a_broken_answer_shows_its_content(caplog, secret):
    unrepaired = '{"result": {"assessment": "the "' + secret + '" value"}}'
    corrected = '{"result": {"assessment": "the "' + secret + '" value", "severity": 1}}'

    with caplog.at_level("INFO"):
        for answer in (unrepaired, corrected):
            repair_schema_output(answer, schema=_FINDING_SCHEMA, strict=False, resumable=True,
                                 run_turn=lambda _prompt: ("", [], None))

    assert len(caplog.records) >= 2
    assert secret not in caplog.text


def test_a_misplaced_bracket_with_two_schema_valid_readings_is_not_corrected():
    schema = {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"status": {"type": "integer"}, "error": {"type": "string"}},
                    "required": ["status"],
                    "additionalProperties": False,
                },
            },
            "error": {"type": "string"},
        },
        "required": ["results"],
        "additionalProperties": False,
    }
    answer = '{"results": [{"status": 200], "error": "failed"}]}'

    output, error = validate_schema_output(answer, schema, strict=False)

    assert output == answer
    assert error


def test_a_syntax_correction_error_falls_back_to_the_original_validation_error():
    answer = '{"result": "a "broken" text"}'

    output, error = validate_schema_output(answer, {"$ref": "urn:missing-schema"}, strict=False)

    assert output == answer
    assert error.startswith("Invalid JSON output")


@pytest.mark.parametrize(
    "answer",
    [
        # Cut off inside a text.
        '{"error": "", "results": [{"command": "id", "proof": {"status": 200}}, {"command": "who',
        # The text would be split into a member the schema does not have, or into a second copy of one.
        '{"results": [{"command": "a "b", "note": "c", "proof": {"status": 200}}], "error": ""}',
        '{"results": [{"command": "a "b", "command": "c", "proof": {"status": 200}}], "error": ""}',
        # A broken draft before another object.
        '{"results": [{"command": "a "b" c", "proof": {"status": 200}}], "error": ""}\n{"results": []}',
    ],
    ids=["cut-off", "undeclared", "repeated", "draft"],
)
def test_a_broken_answer_that_could_mean_something_else_is_not_corrected(answer):
    output, error = validate_schema_output(answer, _COMMANDS_SCHEMA, strict=False)

    assert output == answer
    assert error


def test_a_complete_wrong_answer_after_broken_prose_keeps_its_schema_error():
    answer = 'Draft: {"results": [oops\nFinal: {"results": []}'

    _, error = validate_schema_output(answer, _COMMANDS_SCHEMA, strict=False)

    assert error.startswith("'error' is a required property (at the top level)")


def test_an_answer_missing_its_top_level_fields_is_told_which_keys_it_had():
    # One result item instead of the object that wraps it.
    answer = '{"command": "curl /rce", "proof": {"status": 200}}'

    output, error = validate_schema_output(answer, _COMMANDS_SCHEMA, strict=False)

    assert output == answer
    assert error.endswith("the answer had 2 other top-level keys")
    assert "'results' is a required property (at the top level)" in error


def test_an_answer_with_many_keys_names_only_a_bounded_few():
    answer = json.dumps({f"field_{index}": index for index in range(50)})

    _, error = validate_schema_output(answer, _COMMANDS_SCHEMA, strict=False)

    assert error.endswith("the answer had 50 other top-level keys")
    assert "field_" not in error


def test_nested_errors_do_not_list_the_answer_keys():
    answer = '{"results": "none", "error": ""}'

    _, error = validate_schema_output(answer, _COMMANDS_SCHEMA, strict=False)

    assert "(at results" in error
    assert "keys were" not in error


def test_without_a_schema_the_answer_is_left_alone():
    assert validate_schema_output("prose", "") == ("prose", "")


@pytest.mark.parametrize("first_answer", ["", "not json"])
def test_failed_repair_turn_propagates_backend_failure_and_counts_its_usage(first_answer):
    turns = []

    def run_turn(prompt):
        turns.append(prompt)
        return "ERROR: provider unavailable", [("step", None)], SimpleNamespace(raw_responses=[{"usage": {"input_tokens": 7}}])

    output, steps, raw = repair_schema_output(
        first_answer, schema=_FINDING_SCHEMA, strict=False, resumable=True, run_turn=run_turn
    )

    assert output == "ERROR: provider unavailable"
    assert len(turns) == 1
    assert steps == [("step", None)]
    assert raw == [{"usage": {"input_tokens": 7}}]


_GROUP_RESULTS_SCHEMA = {
    "type": "object",
    "properties": {
        "group_results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"group_id": {"type": "string"}, "reasoning": {"type": "string"}},
                "required": ["group_id", "reasoning"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["group_results"],
    "additionalProperties": False,
}


def test_bare_item_or_list_is_wrapped_in_the_only_root_array():
    item = {"group_id": "g1", "reasoning": "same sink"}
    for answer in (item, [item]):
        normalized, error = MODULE.validate_schema_output(json.dumps(answer), _GROUP_RESULTS_SCHEMA)

        assert error == ""
        assert json.loads(normalized) == {"group_results": [item]}


def test_bare_answer_is_not_wrapped_when_the_root_has_other_fields():
    schema = json.loads(json.dumps(_GROUP_RESULTS_SCHEMA))
    schema["properties"]["summary"] = {"type": "string"}
    schema["required"].append("summary")

    _, error = MODULE.validate_schema_output(json.dumps({"group_id": "g1", "reasoning": "x"}), schema)

    assert "required property" in error


_RESEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "result": {
            "type": "object",
            "properties": {"assessment": {"type": "string"}, "candidates": {"type": "array", "items": {"type": "string"}}},
            "required": ["assessment", "candidates"],
            "additionalProperties": False,
        },
    },
    "required": ["result"],
    "additionalProperties": False,
}


def test_a_bare_or_misnamed_answer_is_put_under_the_only_root_object():
    inner = {"assessment": "imapd, no version", "candidates": ["CVE-1"]}
    for answer in (
        json.dumps(inner),
        json.dumps({"network_product_vulnerability_research": inner}),
        json.dumps({"network_product_vulnerability_research": inner}) + '\n{"note": "all endpoints probed"}',
    ):
        normalized, error = MODULE.validate_schema_output(answer, _RESEARCH_SCHEMA)

        assert error == ""
        assert json.loads(normalized) == {"result": inner}


def test_json_sharing_no_field_with_the_root_object_is_not_taken_as_the_answer():
    for answer in ({"tool": "run_shell", "args": {"cmd": "id"}}, {"progress": {"done": 3}}):
        output, error = MODULE.validate_schema_output(json.dumps(answer), _RESEARCH_SCHEMA)

        assert output == json.dumps(answer)
        assert "'result' is a required property (at the top level)" in error


def test_a_misnamed_answer_that_is_incomplete_still_reports_what_is_missing():
    answer = json.dumps({"research": {"assessment": "imapd"}})

    _, error = MODULE.validate_schema_output(answer, _RESEARCH_SCHEMA)

    assert "'candidates' is a required property (at result)" in error


_STEPS_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "branch_id": {"type": "string"},
                            "flow_title": {"type": "string"},
                        },
                        "required": ["text", "branch_id", "flow_title"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        }
    },
    "required": ["steps"],
    "additionalProperties": False,
}


def test_repair_turn_names_every_schema_error_so_one_turn_can_fix_them_all():
    answer = json.dumps({"steps": {"items": [
        {"text": "a", "branch_id": "b1", "flow_title": "f"},
        {"text": "b"},
        {"text": 3, "branch_id": "b2", "flow_title": "f"},
    ]}})
    prompts = []

    def run_turn(prompt):
        prompts.append(prompt)
        return json.dumps({"steps": {"items": [{"text": "b", "branch_id": "b1", "flow_title": "f"}]}}), [], None

    output, _steps, _raw = repair_schema_output(
        answer, schema=_STEPS_SCHEMA, strict=False, resumable=True, run_turn=run_turn
    )

    assert json.loads(output)["steps"]["items"][0]["branch_id"] == "b1"
    assert len(prompts) == 1
    for reported in (
        "'branch_id' is a required property (at steps.items[1])",
        "'flow_title' is a required property (at steps.items[1])",
        "Value is not of type 'string' (at steps.items[2].text)",
    ):
        assert reported in prompts[0]


def test_listed_schema_errors_stay_bounded():
    answer = json.dumps({"steps": {"items": [{"text": "x" * 5000}] * 50}})

    _output, error = validate_schema_output(answer, _STEPS_SCHEMA, strict=False)

    assert "'branch_id' is a required property" in error
    assert len(error) <= SCHEMA_ERROR_MAX_CHARS
    assert error.count("is a required property") <= 6


def test_length_errors_state_the_bound_and_the_actual_size():
    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "maxLength": 50},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2},
        },
        "required": ["summary", "tags"],
        "additionalProperties": False,
    }
    answer = json.dumps({"summary": "y" * 1834, "tags": ["one"]})

    _output, error = validate_schema_output(answer, schema, strict=False)

    assert "character count 1834 is above the maximum 50 (at summary)" in error
    assert "item count 1 is below the minimum 2 (at tags)" in error
    assert "y" * 100 not in error


def test_an_over_long_text_gets_a_word_budget_that_fits_its_limit():
    schema = {
        "type": "object",
        "properties": {"summary": {"type": "string", "maxLength": 1200}},
        "required": ["summary"],
        "additionalProperties": False,
    }
    answer = json.dumps({"summary": "word " * 260})

    _output, error = validate_schema_output(answer, schema, strict=False)

    budget = int(re.search(r"rewrite it in at most (\d+) words", error).group(1))
    # A text of that many typical words (6 characters and a space) fits the limit.
    assert budget * 7 <= 1200
    assert budget >= 100


def test_short_lists_and_texts_get_no_word_budget():
    schema = {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "minLength": 50},
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 1},
        },
        "required": ["summary", "tags"],
        "additionalProperties": False,
    }
    answer = json.dumps({"summary": "short", "tags": ["a", "b"]})

    _output, error = validate_schema_output(answer, schema, strict=False)

    assert "item count 2 is above the maximum 1 (at tags)" in error
    assert "words" not in error


# Over-long dedup reasons a model wrote, rewritten to the hinted word count.
_TECHNICAL_REASONS = [
    "Same unvalidated send_file traversal flaw on GET /path_traversal; v18 adds the str(e) path disclosure in 500 responses only",
    "Same root-runtime least-privilege flaw: the Dockerfile has no USER directive so flask run executes as uid 0 inside the container",
    "Both report pickle.loads on the base64url-decoded request.form['pickled'] body of POST /pickled reaching arbitrary code execution",
    "Identical unpinned Flask/Werkzeug requirement resolution; the same version pin in requirements.txt removes both reports entirely",
]


def _rewrite_to_hint(text, error):
    words = int(re.search(r"rewrite it in at most (\d+) words", error).group(1))
    return " ".join(text.split()[:words])


def test_an_answer_rewritten_to_the_hinted_word_count_fits_the_limit():
    for limit in (100, 300):
        schema = {
            "type": "object",
            "properties": {"reasoning": {"type": "string", "maxLength": limit}},
            "required": ["reasoning"],
            "additionalProperties": False,
        }
        for reason in _TECHNICAL_REASONS:
            long_reason = " ".join([reason] * (limit // len(reason) + 1))
            _, error = validate_schema_output(json.dumps({"reasoning": long_reason}), schema, strict=False)

            rewritten = json.dumps({"reasoning": _rewrite_to_hint(long_reason, error)})

            assert not validate_schema_output(rewritten, schema, strict=False)[1]


_CHECKS_SCHEMA = {
    "type": "object",
    "properties": {
        "checks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "title": {"type": "string"}},
                "required": ["id", "title"],
                "additionalProperties": False,
            },
        },
        "notes": {"type": "string", "maxLength": 40},
    },
    "required": ["checks", "notes"],
    "additionalProperties": False,
}
_CHECKS = [{"id": "C1", "title": "eval on query"}, {"id": "C2", "title": "pickle loads"}]


def _repair_with(first, repaired):
    return repair_schema_output(
        json.dumps(first),
        schema=_CHECKS_SCHEMA,
        resumable=True,
        run_turn=lambda prompt: (json.dumps(repaired), [], SimpleNamespace(raw_responses=[])),
    )[0]


def test_a_repair_that_empties_the_answers_items_keeps_the_first_answers():
    output = _repair_with({"checks": _CHECKS, "notes": "x" * 80}, {"checks": [], "notes": "short"})

    assert json.loads(output) == {"checks": _CHECKS, "notes": "short"}


def test_a_repair_that_leaves_a_list_out_keeps_the_first_answers():
    output = _repair_with({"checks": _CHECKS, "notes": "x" * 80}, {"notes": "short"})

    assert json.loads(output) == {"checks": _CHECKS, "notes": "short"}


def test_a_repair_that_rewrites_the_items_is_kept_as_written():
    fixed = [{"id": "C1", "title": "eval on query"}]
    output = _repair_with({"checks": _CHECKS, "notes": "x" * 80}, {"checks": fixed, "notes": "short"})

    assert json.loads(output)["checks"] == fixed


def test_a_first_answer_whose_items_are_the_error_is_not_restored():
    broken = [{"id": "C1"}]
    output = _repair_with({"checks": broken, "notes": "ok"}, {"checks": [], "notes": "ok"})

    assert json.loads(output) == {"checks": [], "notes": "ok"}


def test_an_answer_followed_by_a_second_json_document_is_accepted():
    answer = json.dumps({"results": [{"command": "id"}], "error": ""}) + '\n\n{"summary": "1 command verified"}'

    output, error = validate_schema_output(answer, _COMMANDS_SCHEMA, strict=False)

    assert error == ""
    assert json.loads(output) == {"results": [{"command": "id"}], "error": ""}


def test_a_wrong_answer_followed_by_a_note_reports_the_answers_error():
    answer = json.dumps({"results": [{"command": "id"}] * 5}) + '\n{"note": "done"}'

    output, error = validate_schema_output(answer, _COMMANDS_SCHEMA, strict=False)

    assert output == answer
    assert error.startswith("'error' is a required property (at the top level)")
    assert "the answer had 1 other top-level key" in error


def _first_turn_prompt(answer):
    turns = []

    def run_turn(prompt):
        turns.append(prompt)
        return json.dumps({"result": {"assessment": "done", "severity": 2}}), [], None

    output, _steps, _raw = repair_schema_output(
        answer, schema=_FINDING_SCHEMA, strict=False, resumable=True, run_turn=run_turn
    )
    assert json.loads(output) == {"result": {"assessment": "done", "severity": 2}}
    return turns[0]


def test_a_tool_call_written_as_text_is_sent_back_to_finish_the_task():
    prompt = _first_turn_prompt('{"command": "node scripts/oracle.mjs", "wait_for_previous": true}')
    _normalized, error = validate_schema_output(
        '{"command": "node scripts/oracle.mjs", "wait_for_previous": true}', _FINDING_SCHEMA, strict=False
    )

    assert prompt == MODULE.unfinished_task_prompt(error, _FINDING_SCHEMA)


def test_an_answer_with_some_of_its_fields_gets_the_reshape_repair():
    answer = '{"result": {"assessment": "done"}}'
    prompt = _first_turn_prompt(answer)
    _normalized, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert prompt == MODULE.schema_repair_prompt(error, _FINDING_SCHEMA, answer=answer)


def test_an_empty_reply_is_sent_back_to_finish_the_task():
    prompt = _first_turn_prompt("")
    _normalized, error = validate_schema_output("", _FINDING_SCHEMA, strict=False)

    assert prompt == MODULE.unfinished_task_prompt(error, _FINDING_SCHEMA)


def test_a_prose_plan_instead_of_an_answer_is_sent_back_to_finish_the_task():
    # Asked to reshape a plan, a model answers with an empty result and the task is never done.
    reply = "I'll start by reading the details of each item, then group them and save the changes."
    prompt = _first_turn_prompt(reply)
    _normalized, error = validate_schema_output(reply, _FINDING_SCHEMA, strict=False)

    assert prompt == MODULE.unfinished_task_prompt(error, _FINDING_SCHEMA)


def test_an_answer_whose_json_breaks_gets_the_reshape_repair():
    answer = '```json\n{"result": {"assessment": "the "admin" panel"}}'
    prompt = _first_turn_prompt(answer)
    _normalized, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert prompt == MODULE.schema_repair_prompt(error, _FINDING_SCHEMA, answer=answer)


def test_unrepaired_answer_logs_where_its_json_breaks(caplog):
    # An unescaped quote deep in a long field: log its position without revealing it.
    broken = '{"result": {"assessment": "' + "a" * 300 + ' the "admin" panel"}}'

    with caplog.at_level("WARNING"):
        output, _steps, _raw = repair_schema_output(
            broken, schema=_FINDING_SCHEMA, strict=False, resumable=True, run_turn=lambda _prompt: ("", [], None)
        )

    assert output == ""
    first, second = [record.getMessage() for record in caplog.records if "output schema" in record.getMessage()]
    assert f"{len(broken)} chars" in first
    assert "invalid JSON near character" in first
    assert "the \"admin\" panel" not in first
    assert len(first) < 600
    assert second.endswith("(answer: empty reply)")


def test_invalid_variant_feedback_and_repair_logs_never_echo_secret_values(caplog):
    secret = "APIKEY=unique_private_sentinel_42"
    schema = {"type": "object", "properties": {"results": {"type": "array", "items": {"anyOf": [
        {"type": "object", "properties": {"verdict": {"const": "false_positive"},
                                           "reason": {"type": "string"}},
         "required": ["verdict", "reason"], "additionalProperties": False},
        {"type": "object", "properties": {"verdict": {"const": "confirmed"},
                                           "report": {"type": "object"}},
         "required": ["verdict", "report"], "additionalProperties": False},
    ]}}}, "required": ["results"], "additionalProperties": False}
    answer = json.dumps({"results": [{"verdict": "false_positive", "reason": secret, "extra": True}]})

    _, error = validate_schema_output(answer, schema, strict=False)
    assert "results[0]" in error
    assert secret not in error
    with caplog.at_level("WARNING"):
        repair_schema_output(answer, schema=schema, strict=False, resumable=True,
                             run_turn=lambda _prompt: (answer, [], None))
    assert secret not in caplog.text


_REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {"type": "array", "items": {"type": "object"}},
        "setup": {"type": "object"},
        "error": {"type": "string"},
    },
    "required": ["results", "setup", "error"],
}
_ITEM = '{"id":"a1","verdict":"real","reason":"%s"}' % ("long reason " * 30)


@pytest.mark.parametrize("answer, broken_at", [
    ('{"results":[' + _ITEM + ',"setup":{"kind":"local"},"error":""}', ':{"kind"'),
    ('{"results":[' + _ITEM + '}},"setup":{"kind":"local"},"error":""}', '}},"setup"'),
    ('{"results":[' + _ITEM + '];"setup":{"kind":"local"},"error":""}', ';"setup"'),
    ('{"results":[' + _ITEM + ']},"setup":{"kind":"local"},"error":""}', ',"setup"'),
    ('{"results":[' + _ITEM + ']}]} "setup":{"kind":"local"},"error":""}', ']} "setup"'),
    ('{"results":[' + _ITEM + ']},setup:{"kind":"local"},error:""}', ',setup'),
])
def test_an_answer_with_unbalanced_brackets_reports_its_syntax_not_the_fields_it_did_write(answer, broken_at):
    output, error = validate_schema_output(answer, _REPORT_SCHEMA, strict=False)

    assert output == answer
    assert "required property" not in error
    assert error.startswith("Invalid JSON output")

    prompts = []

    def run_turn(prompt):
        prompts.append(prompt)
        return json.dumps({"results": [json.loads(_ITEM)], "setup": {"kind": "local"}, "error": ""}), [], None

    repair_schema_output(answer, schema=_REPORT_SCHEMA, strict=False, resumable=True, run_turn=run_turn)
    for prompt in (prompts[0], MODULE.answer_repair_prompt(error, structured=True, answer=answer)):
        before, after = prompt.split("brackets there:\n")[1].split("<<<HERE>>>")
        assert answer.index(broken_at) == answer.index(after[:20])
        assert before.endswith(answer[:answer.index(broken_at)][-100:])
        assert len(before) + len(after.split("\n")[0]) < 400


@pytest.mark.parametrize("schema", [
    {"$defs": {"Report": _REPORT_SCHEMA}, "$ref": "#/$defs/Report"},
    {"$defs": {"Report Result": _REPORT_SCHEMA}, "$ref": "#/$defs/Report%20Result"},
    {"$defs": {"a": {"b": _REPORT_SCHEMA}}, "$ref": "#/$defs/a%2Fb"},
    {"allOf": [_REPORT_SCHEMA]},
])
def test_an_unbalanced_report_reports_its_syntax_however_its_schema_declares_the_fields(schema):
    answer = '{"results":[' + _ITEM + ',"setup":{"kind":"local"},"error":""}'

    _output, error = validate_schema_output(answer, schema, strict=False)

    assert error.startswith("Invalid JSON output")
    assert "required property" not in error


@pytest.mark.parametrize("answer", [
    '{"results":[{"id":"a1","error":"item-specific failure"},"setup":{"kind":"local"},"error":""}',
    '{"results":[{"id":"a","reason":"bad "quote""},{"error":"item failure"}',
])
def test_an_item_field_named_like_a_report_field_does_not_hide_the_syntax_error(answer):
    _output, error = validate_schema_output(answer, _REPORT_SCHEMA, strict=False)

    assert error.startswith("Invalid JSON output")
    assert "required property" not in error


def test_one_item_in_place_of_the_report_is_still_told_which_fields_are_missing():
    _output, error = validate_schema_output(_ITEM, _REPORT_SCHEMA, strict=False)

    assert "'results' is a required property" in error
    assert "3 other top-level keys" in error


@pytest.mark.parametrize(("existing", "repair_marker"), [
    (["<<<HERE>>>"], "<<<HERE_1>>>"),
    (["<<<HERE>>>", "<<<HERE_1>>>"], "<<<HERE_2>>>"),
])
def test_break_marker_is_distinct_from_the_answer_text(existing, repair_marker):
    answer = '{"results":[{"reason":"' + " ".join(existing) + '"},"setup":{},"error":""}'
    _output, error = validate_schema_output(answer, _REPORT_SCHEMA, strict=False)

    prompt = MODULE.schema_repair_prompt(error, _REPORT_SCHEMA, answer=answer)

    assert all(prompt.count(marker) == 1 for marker in existing)
    assert prompt.count(repair_marker) == 2


@pytest.mark.parametrize("strict", [True, False])
def test_an_answer_written_again_below_a_broken_draft_is_asked_for_once_more(strict):
    final = {"results": [], "setup": {}, "error": "rewritten"}
    answer = '{"results":[' + _ITEM + ',"set\n' + json.dumps(final)
    prompts = []

    def run_turn(prompt):
        prompts.append(prompt)
        return json.dumps(final), [], None

    _output, error = validate_schema_output(answer, _REPORT_SCHEMA, strict=strict)
    repaired, _steps, _raw = repair_schema_output(
        answer, schema=_REPORT_SCHEMA, strict=strict, resumable=True, run_turn=run_turn)

    assert error.startswith("Invalid JSON output")
    assert len(prompts) == 1 and "<<<HERE>>>results" in prompts[0]
    assert json.loads(repaired) == final


def test_an_answer_whose_first_key_is_unquoted_reports_the_syntax_error_at_that_key():
    answer = '{results:[{"id":"a1"}],"setup":{},"error":""}'
    prompts = []

    _output, error = validate_schema_output(answer, _REPORT_SCHEMA, strict=False)
    repair_schema_output(
        answer, schema=_REPORT_SCHEMA, strict=False, resumable=True,
        run_turn=lambda prompt: (prompts.append(prompt) or '{"results":[],"setup":{},"error":""}', [], None),
    )

    assert error.startswith("Invalid JSON output")
    assert "required property" not in error
    assert "{<<<HERE>>>results" in prompts[0]


def test_an_unquoted_tool_call_is_still_sent_back_to_finish_the_task():
    answer = '{command:"run",args:{"text":"the "broken" value"}}'
    _output, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert _first_turn_prompt(answer) == MODULE.unfinished_task_prompt(error, _FINDING_SCHEMA)


def test_an_unquoted_tool_call_with_an_answer_field_nested_in_its_arguments_is_sent_back_to_finish():
    answer = '{command:"run",args:{"text":"the "broken" value","result":1}}'
    _output, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert _first_turn_prompt(answer) == MODULE.unfinished_task_prompt(error, _FINDING_SCHEMA)


def test_an_unquoted_answer_field_after_nested_arguments_gets_the_reshape_repair():
    answer = '{command:"run",args:{"text":"done"},result:1}'
    _output, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert _first_turn_prompt(answer) == MODULE.schema_repair_prompt(error, _FINDING_SCHEMA, answer=answer)


@pytest.mark.parametrize("answer, unfinished", [
    ('{"command":"run","args":{"text":"done"} "result":{}}', False),
    ('{"command":"run","args":{"text":"done"}},"result":{}}', False),
    ('{"command":"run","args":{"text":"done"}} result:{}', False),
    ('{"command":"run" "result":{}}', False),
    ('{"command":"run","args":{"text":"the "last" one"} "result":{}}', False),
    ('{"command":"run","args":{"text":"" "result":{}}}', True),
    ('{"command":"run" "args":{"result":{},"text":"done"}}', True),
    ('{"command":"run","args":{"result":{},"text":"the "last" one"} "note":1}', True),
    ('{"command":"run","args":{"result":{},"text":"done"}}', True),
    ('{"command":"run","args":{"text":done","result":{}}}', True),
    ('{"command":"run","args":{"text":done"},"result":{}}', False),
    ('{"command":"run","args":{"text":"done"],"result":{}}}', True),
    ('{"command":"run","args":{"text":"done},"result":{}}', False),
])
def test_only_a_field_of_the_reply_itself_makes_a_broken_reply_an_answer(answer, unfinished):
    _output, error = validate_schema_output(answer, _FINDING_SCHEMA, strict=False)

    assert _first_turn_prompt(answer) == (
        MODULE.unfinished_task_prompt(error, _FINDING_SCHEMA) if unfinished
        else MODULE.schema_repair_prompt(error, _FINDING_SCHEMA, answer=answer)
    )


def test_a_complete_answer_followed_by_a_stray_field_or_a_note_is_still_accepted():
    answer = {"results": [], "setup": {}, "error": ""}
    for after in (',"note":{"results":[],"setup":{"other":1},"error":"x"}}', "\nDone.", '\n{"note":"done"}'):
        output, error = validate_schema_output(json.dumps(answer) + after, _REPORT_SCHEMA, strict=False)
        assert (json.loads(output), error) == (answer, "")


def test_break_marker_is_distinct_from_schema_and_error_text():
    answer = '{"results":[{},"setup":{},"error":""}'
    schema = {**_REPORT_SCHEMA, "description": "<<<HERE>>>"}
    _output, error = validate_schema_output(answer, schema, strict=False)

    schema_prompt = MODULE.schema_repair_prompt(error, schema, answer=answer)
    rejection_prompt = MODULE.answer_repair_prompt(
        "Invalid JSON output: stopped near <<<HERE>>>", structured=True, answer=answer
    )

    assert schema_prompt.count("<<<HERE>>>") == 1
    assert schema_prompt.count("<<<HERE_1>>>") == 2
    assert rejection_prompt.count("<<<HERE>>>") == 1
    assert rejection_prompt.count("<<<HERE_1>>>") == 2


@pytest.mark.parametrize("strict", [True, False])
def test_a_complete_answer_nested_in_a_broken_report_does_not_replace_it(strict):
    nested = '{"results":[],"setup":{"nested":true},"error":""}'
    answer = '{"results":[' + nested + ',{"id":"a2"},"setup":{"kind":"local"},"error":""}'
    turns = []

    output, error = validate_schema_output(answer, _REPORT_SCHEMA, strict=strict)
    repair_schema_output(
        answer, schema=_REPORT_SCHEMA, strict=strict, resumable=True,
        run_turn=lambda prompt: (turns.append(prompt) or answer, [], None),
    )

    assert output == answer
    assert error.startswith("Invalid JSON output")
    assert turns


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("prefix", [
    '{"results":[\n',
    '{"results":[\n{"id":"a2"}\n',
    '{"wrapper":\n',
    '{"results":[{"reason":"bad "quote"},\n',
    '{"results":[{"reason":"cut off\n',
])
def test_a_schema_shaped_object_on_a_nested_value_line_does_not_replace_the_broken_answer(prefix, strict):
    nested = '{"results":[],"setup":{"nested":true},"error":""}'
    answer = prefix + nested

    output, error = validate_schema_output(answer, _REPORT_SCHEMA, strict=strict)

    assert output == answer
    assert error.startswith("Invalid JSON output")


@pytest.mark.parametrize("schema", [
    {"$defs": {"Finding": _FINDING_SCHEMA}, "$ref": "#/$defs/Finding"},
    {"$defs": {"schemas": [_FINDING_SCHEMA]}, "$ref": "#/$defs/schemas/0"},
    {"$defs": {"a": {"b": _FINDING_SCHEMA}}, "$ref": "#/$defs/a%2Fb"},
    {"allOf": [_FINDING_SCHEMA]},
])
def test_a_broken_tool_call_stays_unfinished_with_referenced_or_composed_schema(schema):
    answer = '{command:"run",args:{"text":"the "broken" value"}}'
    _output, error = validate_schema_output(answer, schema, strict=False)
    prompts = []

    repair_schema_output(
        answer, schema=schema, strict=False, resumable=True,
        run_turn=lambda prompt: (prompts.append(prompt) or
                                 '{"result":{"assessment":"done","severity":2}}', [], None),
    )

    assert prompts == [MODULE.unfinished_task_prompt(error, schema)]


def test_a_wrong_answer_followed_by_a_prose_label_reports_the_field_error():
    answer = '{"id":"a1"}\nNote: this is incomplete.'

    _output, error = validate_schema_output(answer, _REPORT_SCHEMA, strict=False)

    assert error.startswith("'results' is a required property (at the top level)")
    assert "object ends before its last fields" not in error


def test_no_single_character_break_of_a_report_is_misreported_or_read_as_another_report():
    report = {
        "results": [{"id": "a", "reason": "x, y"}, {"id": "b", "reason": "z: {w}"}],
        "setup": {"kind": "k"}, "error": "",
    }
    # Its own schema: strict validation closes the objects of the one it is given.
    schema = {
        "type": "object",
        "properties": {"results": {"type": "array"}, "setup": {"type": "object"}, "error": {"type": "string"}},
        "required": ["results", "setup", "error"],
    }
    text = json.dumps(report)
    marks = '{}[]",:'
    broken = {text[:at] + text[at + 1:] for at in range(1, len(text)) if text[at] in marks}
    broken |= {text[:at] + mark + text[at:] for at in range(1, len(text) + 1) for mark in marks}

    for answer in sorted(broken):
        try:
            json.loads(answer)
            continue
        except json.JSONDecodeError:
            pass
        output, error = validate_schema_output(answer, schema, strict=False)
        if error:
            assert error.startswith("Invalid JSON output"), answer
        else:
            assert json.loads(output) == report, answer
