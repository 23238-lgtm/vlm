"""Tests for the instruction parser and structured task representation."""

from __future__ import annotations

import pytest

from vla_wm.language import (
    COLORS,
    EVAL_TEMPLATES,
    TRAIN_TEMPLATES,
    InstructionError,
    TaskSpec,
    parse_instruction,
    render_instruction,
    spec_vector,
)


@pytest.mark.parametrize("template", TRAIN_TEMPLATES + EVAL_TEMPLATES)
def test_all_templates_parse(template: str) -> None:
    for target in COLORS:
        for destination in COLORS:
            text = render_instruction(target, destination, template)
            spec = parse_instruction(text)
            assert (spec.target_color, spec.destination_color) == (target, destination)


@pytest.mark.parametrize(
    "text,target,destination",
    [
        ("Put the RED cube in the BLUE bin!", "red", "blue"),
        ("move the green block to the red container", "green", "red"),
        ("please put the blue cube into the green bucket", "blue", "green"),
        ("the red cube belongs in the tray that is red", "red", "red"),
        ("put the green block into the container of blue", "green", "blue"),
    ],
)
def test_paraphrases_and_case(text: str, target: str, destination: str) -> None:
    spec = parse_instruction(text)
    assert spec.target_color == target
    assert spec.destination_color == destination


def test_missing_object_raises() -> None:
    with pytest.raises(InstructionError, match="no target object"):
        parse_instruction("put it in the blue bin")


def test_missing_destination_raises() -> None:
    with pytest.raises(InstructionError, match="no destination"):
        parse_instruction("pick up the red cube")


def test_unknown_colour_is_not_grounded() -> None:
    # 'purple' is not a scene colour, so no cube binding is found
    with pytest.raises(InstructionError):
        parse_instruction("put the purple cube in the blue bin")


def test_ambiguous_target_raises() -> None:
    with pytest.raises(InstructionError, match="ambiguous target"):
        parse_instruction("put the red cube and the blue cube in the green bin")


def test_ambiguous_destination_raises() -> None:
    with pytest.raises(InstructionError, match="ambiguous destination"):
        parse_instruction("put the red cube in the blue bin or the green bin")


@pytest.mark.parametrize("verb", ["stack", "open", "push", "throw"])
def test_unsupported_tasks_rejected(verb: str) -> None:
    with pytest.raises(InstructionError, match="unsupported task verb"):
        parse_instruction(f"{verb} the red cube and the blue bin")


def test_empty_instruction_rejected() -> None:
    with pytest.raises(InstructionError):
        parse_instruction("   ")


def test_spec_vector_is_one_hot() -> None:
    spec = parse_instruction("put the red cube in the blue bin")
    vec = spec_vector(spec)
    assert len(vec) == 2 * len(COLORS)
    assert sum(vec) == 2.0
    assert vec[COLORS.index("red")] == 1.0
    assert vec[len(COLORS) + COLORS.index("blue")] == 1.0


def test_taskspec_roundtrip() -> None:
    spec = parse_instruction("put the red cube in the blue bin")
    assert TaskSpec.from_dict(spec.to_dict()) == spec


def test_taskspec_validates_colours() -> None:
    with pytest.raises(InstructionError):
        TaskSpec(instruction="x", target_color="purple", destination_color="blue")
