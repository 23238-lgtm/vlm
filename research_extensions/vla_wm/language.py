"""Instruction parsing and structured task representation.

Language understanding is a *separate, deterministic, unit-tested* stage: the parser
turns an instruction string into a validated :class:`TaskSpec` (target object,
destination, constraints). This mirrors how a VLA pipeline normally factors
"language -> task specification" from "specification + pixels -> action", and it means
the language module can be audited independently of any neural network.

The templates below form a small but genuinely compositional grammar: the instruction
never states positions, only colours, so a policy that succeeds must read the scene
image and bind the named colour to the cube/bins it sees.

NOTE: this parser is not a general-purpose language model. It handles the closed set of
colours the scene contains and reports a typed error for anything else. That limitation
is documented in ``docs/LIMITATIONS.md`` and measured in the paraphrase experiments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol


class _ColorPair(Protocol):
    """Anything carrying a (target, destination) colour pair, e.g. :class:`TaskSpec`."""

    @property
    def target_color(self) -> str: ...

    @property
    def destination_color(self) -> str: ...


COLORS = ("red", "green", "blue")

CUBE_NOUNS = ("cube", "block")
BIN_NOUNS = ("bin", "container", "bucket", "tray", "basket")

# "put the {obj} in the {dst}" style templates. {obj} = "<colour> cube",
# {dst} = "<colour> bin". Templates are split into train/eval groups so that
# experiments can measure generalisation to unseen phrasings.
TRAIN_TEMPLATES = (
    "put the {obj} in the {dst}",
    "pick up the {obj} and place it in the {dst}",
    "move the {obj} to the {dst}",
    "place the {obj} into the {dst}",
    "the {obj} belongs in the {dst}",
    "grasp the {obj} and drop it in the {dst}",
)

EVAL_TEMPLATES = (
    "could you put the {obj} inside the {dst}?",
    "please move the {obj} over to the {dst}",
    "I want the {obj} in the {dst}",
    "take the {obj} and put it into the {dst}",
)

NOUN_MAP = {
    "cube": "cube",
    "block": "cube",
    "bin": "bin",
    "container": "bin",
    "bucket": "bin",
    "tray": "bin",
    "basket": "bin",
}

UNSUPPORTED_VERBS = ("stack", "open", "close", "push", "pull", "throw", "wipe", "sweep")

CONSTRAINT_PATTERNS = {
    "avoid_other_objects": ("without touching", "without knocking", "avoid touching"),
    "careful": ("carefully", "slowly", "gently"),
}


class InstructionError(ValueError):
    """Raised when an instruction cannot be grounded in the current scene."""


@dataclass(frozen=True)
class TaskSpec:
    """Validated, machine-readable task description.

    Attributes
    ----------
    instruction:
        The raw natural-language string (kept for auditing / language encoders).
    target_color:
        Colour of the cube to move; always one of :data:`COLORS`.
    destination_color:
        Colour of the bin to move it to.
    constraints:
        Extra natural-language constraints recovered from the instruction. Stored so
        they can be reported in results; they do not change the reward.
    """

    instruction: str
    target_color: str
    destination_color: str
    constraints: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if self.target_color not in COLORS:
            raise InstructionError(f"unknown target colour {self.target_color!r}")
        if self.destination_color not in COLORS:
            raise InstructionError(f"unknown destination colour {self.destination_color!r}")

    def to_dict(self) -> dict:
        return {
            "instruction": self.instruction,
            "target_color": self.target_color,
            "destination_color": self.destination_color,
            "constraints": list(self.constraints),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> TaskSpec:
        return cls(
            instruction=payload["instruction"],
            target_color=payload["target_color"],
            destination_color=payload["destination_color"],
            constraints=tuple(payload.get("constraints", ())),
        )

    @property
    def spec_key(self) -> tuple[str, str]:
        """(target, destination) colours — the discrete grounding of the instruction."""
        return (self.target_color, self.destination_color)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def parse_instruction(text: str) -> TaskSpec:
    """Parse ``text`` into a :class:`TaskSpec`.

    Raises
    ------
    InstructionError
        If the instruction names no cube, no bin, an unknown colour, an unsupported
        verb, or is ambiguous between several colour groundings.
    """
    if not text or not text.strip():
        raise InstructionError("empty instruction")

    tokens = _tokens(text)
    if any(verb in tokens for verb in UNSUPPORTED_VERBS):
        verb = next(v for v in UNSUPPORTED_VERBS if v in tokens)
        raise InstructionError(f"unsupported task verb {verb!r}: only pick-and-place is supported")

    # Bind every colour mention to its *nearest* object/container noun, preferring a
    # preceding noun on ties. This is what disambiguates "put the purple cube in the
    # blue bin" (blue belongs to the bin, one token away) from "the red cube belongs in
    # the tray that is red" (post-modifier).
    noun_positions = [(i, NOUN_MAP[t]) for i, t in enumerate(tokens) if t in NOUN_MAP]
    bindings: list[tuple[str, str]] = []
    for i, token in enumerate(tokens):
        if token not in COLORS or not noun_positions:
            continue
        _, role = min(noun_positions, key=lambda n: (abs(n[0] - i), 0 if n[0] < i else 1))
        bindings.append((token, role))

    cube_bindings = [c for c, role in bindings if role == "cube"]
    bin_bindings = [c for c, role in bindings if role == "bin"]

    if not cube_bindings:
        raise InstructionError(
            "no target object found: an instruction must name a <colour> cube/block "
            f"(colours: {', '.join(COLORS)})"
        )
    if not bin_bindings:
        raise InstructionError(
            "no destination found: an instruction must name a <colour> bin/container"
        )
    if len(set(cube_bindings)) > 1:
        raise InstructionError(f"ambiguous target: several cubes named {sorted(set(cube_bindings))}")
    if len(set(bin_bindings)) > 1:
        raise InstructionError(
            f"ambiguous destination: several bins named {sorted(set(bin_bindings))}"
        )

    constraints = tuple(
        name
        for name, patterns in CONSTRAINT_PATTERNS.items()
        if any(p in text.lower() for p in patterns)
    )
    return TaskSpec(
        instruction=text.strip(),
        target_color=cube_bindings[0],
        destination_color=bin_bindings[0],
        constraints=constraints,
    )


def render_instruction(
    target_color: str,
    destination_color: str,
    template: str = TRAIN_TEMPLATES[0],
) -> str:
    """Fill a template with ``<colour> cube`` / ``<colour> bin`` noun phrases."""
    return template.format(obj=f"{target_color} cube", dst=f"{destination_color} bin")


def sample_instruction(
    rng,
    templates: tuple[str, ...] = TRAIN_TEMPLATES,
    spec: TaskSpec | None = None,
) -> TaskSpec:
    """Draw a random (spec, template) pair for demonstration collection."""
    if spec is None:
        target = COLORS[int(rng.integers(len(COLORS)))]
        destination = COLORS[int(rng.integers(len(COLORS)))]
    else:
        target, destination = spec.spec_key
    template = templates[int(rng.integers(len(templates)))]
    return TaskSpec(
        instruction=render_instruction(target, destination, template),
        target_color=target,
        destination_color=destination,
    )


def spec_vector(spec: _ColorPair) -> list[float]:
    """One-hot encoding of the task grounding (6-D), used as structured language input."""
    vec = [0.0] * (2 * len(COLORS))
    vec[COLORS.index(spec.target_color)] = 1.0
    vec[len(COLORS) + COLORS.index(spec.destination_color)] = 1.0
    return vec
