from __future__ import annotations

from dataclasses import dataclass
from random import Random

from .markers import MARKER_COUNT, MARKER_FARM, MARKER_FOOD, MARKER_SETTLEMENT, MARKER_WATER_ACCESS


SIGNAL_CHANNEL_COUNT = 6


@dataclass(frozen=True)
class Instruction:
    op: str
    args: tuple[int | float | str, ...] = ()


ACTION_OPS = {
    "MOVE_RANDOM",
    "MOVE_TOWARD_SIGNAL",
    "MOVE_TOWARD_MARKER",
    "GATHER",
    "GATHER_WATER",
    "DROP",
    "DRINK",
    "REST",
    "SIGNAL",
    "FOUND_SETTLEMENT",
    "NOOP",
}

CONTROL_OPS = {
    "SENSE_MARKER",
    "SENSE_SIGNAL",
    "SENSE_NEIGHBORS",
    "IF_ENERGY_LOW",
    "IF_HYDRATION_LOW",
    "JUMP",
}

VALID_OPS = ACTION_OPS | CONTROL_OPS
SURVIVAL_CHAIN_OPS = ("GATHER", "REST", "GATHER_WATER", "DRINK")
FOOD_CHAIN_INSTRUCTIONS = (
    Instruction("SENSE_MARKER", (MARKER_FOOD,)),
    Instruction("MOVE_TOWARD_MARKER", (MARKER_FOOD,)),
    Instruction("GATHER"),
    Instruction("REST"),
)
WATER_CHAIN_INSTRUCTIONS = (
    Instruction("SENSE_MARKER", (MARKER_WATER_ACCESS,)),
    Instruction("MOVE_TOWARD_MARKER", (MARKER_WATER_ACCESS,)),
    Instruction("GATHER_WATER"),
    Instruction("DRINK"),
)
SETTLEMENT_CHAIN_INSTRUCTIONS = (
    Instruction("SENSE_MARKER", (MARKER_SETTLEMENT,)),
    Instruction("MOVE_TOWARD_MARKER", (MARKER_SETTLEMENT,)),
    Instruction("DROP"),
)
FOUNDING_CHAIN_INSTRUCTIONS = (Instruction("FOUND_SETTLEMENT"),)
FARM_CHAIN_INSTRUCTIONS = (
    Instruction("SENSE_MARKER", (MARKER_FARM,)),
    Instruction("MOVE_TOWARD_MARKER", (MARKER_FARM,)),
    Instruction("GATHER"),
)
SIGNAL_CHAIN_INSTRUCTIONS = (
    Instruction("SIGNAL", (0,)),
    Instruction("SENSE_SIGNAL", (0,)),
    Instruction("MOVE_TOWARD_SIGNAL", (0,)),
)


INSTRUCTION_PALETTE = [
    Instruction("SENSE_MARKER", (0,)),
    Instruction("SENSE_SIGNAL", (0,)),
    Instruction("SENSE_NEIGHBORS"),
    Instruction("IF_ENERGY_LOW", (5, 0.35)),
    Instruction("IF_HYDRATION_LOW", (5, 0.45)),
    Instruction("MOVE_RANDOM"),
    Instruction("MOVE_TOWARD_SIGNAL", (0,)),
    Instruction("MOVE_TOWARD_MARKER", (0,)),
    Instruction("GATHER"),
    Instruction("GATHER_WATER"),
    Instruction("DROP"),
    Instruction("DRINK"),
    Instruction("REST"),
    Instruction("SIGNAL", (0,)),
    Instruction("FOUND_SETTLEMENT"),
    Instruction("NOOP"),
]


BASE_GENOME = [Instruction("MOVE_RANDOM"), Instruction("NOOP")]


def clone_genome(genome: list[Instruction] | None = None) -> list[Instruction]:
    return list(genome or BASE_GENOME)


def random_genome(rng: Random, min_len: int, max_len: int, require_survival_chain: bool = False) -> list[Instruction]:
    max_len = max(1, max_len)
    min_len = min(max(1, min_len), max_len)
    length = rng.randint(min_len, max_len)
    genome = [random_instruction(rng, length) for _ in range(length)]
    active_action_ops = ACTION_OPS - {"NOOP"}
    if not any(instruction.op in active_action_ops for instruction in genome):
        genome[rng.randrange(length)] = random_instruction_from_ops(rng, active_action_ops, length)
    if require_survival_chain:
        return ensure_ops(genome, rng, SURVIVAL_CHAIN_OPS, max_len)
    return normalize_genome(genome, max_len)


def ensure_ops(genome: list[Instruction], rng: Random, ops: tuple[str, ...], max_len: int) -> list[Instruction]:
    return ensure_instructions(genome, rng, tuple(Instruction(op) for op in ops), max_len)


def ensure_instructions(
    genome: list[Instruction],
    rng: Random,
    instructions: tuple[Instruction, ...],
    max_len: int,
) -> list[Instruction]:
    child = list(genome[:max_len])
    required = {(instruction.op, instruction.args) for instruction in instructions}
    for instruction in instructions:
        signature = (instruction.op, instruction.args)
        if any((item.op, item.args) == signature for item in child):
            continue
        if len(child) < max_len:
            child.insert(rng.randrange(len(child) + 1), instruction)
            continue
        protected = {index for index, item in enumerate(child) if (item.op, item.args) in required}
        choices = [index for index in range(len(child)) if index not in protected]
        child[rng.choice(choices or list(range(len(child))))] = instruction
    return normalize_genome(child, max_len)


def random_instruction_from_ops(rng: Random, ops: set[str], max_len: int) -> Instruction:
    choices = [instruction for instruction in INSTRUCTION_PALETTE if instruction.op in ops]
    instruction = rng.choice(choices)
    if instruction.op in {"SENSE_SIGNAL", "MOVE_TOWARD_SIGNAL", "SIGNAL"}:
        return Instruction(instruction.op, (rng.randrange(SIGNAL_CHANNEL_COUNT),))
    if instruction.op in {"SENSE_MARKER", "MOVE_TOWARD_MARKER"}:
        return Instruction(instruction.op, (rng.randrange(MARKER_COUNT),))
    if instruction.op == "JUMP":
        return Instruction("JUMP", (rng.randrange(max_len),))
    return instruction


def random_instruction(rng: Random, max_len: int) -> Instruction:
    instruction = rng.choice(INSTRUCTION_PALETTE)
    if instruction.op in {"IF_ENERGY_LOW", "IF_HYDRATION_LOW"}:
        return Instruction(instruction.op, (rng.randrange(max_len), rng.uniform(0.2, 0.6)))
    if instruction.op in {"SENSE_SIGNAL", "MOVE_TOWARD_SIGNAL", "SIGNAL"}:
        return Instruction(instruction.op, (rng.randrange(SIGNAL_CHANNEL_COUNT),))
    if instruction.op in {"SENSE_MARKER", "MOVE_TOWARD_MARKER"}:
        return Instruction(instruction.op, (rng.randrange(MARKER_COUNT),))
    if instruction.op == "JUMP":
        return Instruction("JUMP", (rng.randrange(max_len),))
    return instruction


def normalize_genome(genome: list[Instruction], max_len: int) -> list[Instruction]:
    normalized = list(genome[:max_len]) or clone_genome()[:max_len]
    length = len(normalized)
    result: list[Instruction] = []
    for instruction in normalized:
        if instruction.op == "JUMP" and instruction.args:
            result.append(Instruction("JUMP", (int(instruction.args[0]) % length,)))
        elif instruction.op in {"IF_ENERGY_LOW", "IF_HYDRATION_LOW"} and instruction.args:
            target = int(instruction.args[0]) % length
            threshold = float(instruction.args[1]) if len(instruction.args) > 1 else 0.35
            result.append(Instruction(instruction.op, (target, min(max(threshold, 0.05), 0.95))))
        elif instruction.op in {"SENSE_SIGNAL", "MOVE_TOWARD_SIGNAL", "SIGNAL"}:
            channel = int(instruction.args[0]) % SIGNAL_CHANNEL_COUNT if instruction.args else 0
            result.append(Instruction(instruction.op, (channel,)))
        elif instruction.op in {"SENSE_MARKER", "MOVE_TOWARD_MARKER"}:
            marker = int(instruction.args[0]) % MARKER_COUNT if instruction.args else 0
            result.append(Instruction(instruction.op, (marker,)))
        elif instruction.op in VALID_OPS:
            result.append(instruction)
        else:
            result.append(Instruction("NOOP"))
    return result


def mutate_genome(
    genome: list[Instruction],
    rng: Random,
    mutation_chance: float,
    max_len: int,
) -> list[Instruction]:
    child = list(genome)
    if rng.random() >= mutation_chance:
        return normalize_genome(child, max_len)

    operation = rng.choice(["replace", "insert", "delete", "swap", "arg"])
    if operation == "replace" and child:
        child[rng.randrange(len(child))] = random_instruction(rng, max(1, len(child)))
    elif operation == "insert" and len(child) < max_len:
        child.insert(rng.randrange(len(child) + 1), random_instruction(rng, max_len))
    elif operation == "delete" and len(child) > 3:
        del child[rng.randrange(len(child))]
    elif operation == "swap" and len(child) > 1:
        a, b = rng.sample(range(len(child)), 2)
        child[a], child[b] = child[b], child[a]
    elif operation == "arg" and child:
        channel_indices = [
            index
            for index, instruction in enumerate(child)
            if instruction.op in {"SENSE_SIGNAL", "MOVE_TOWARD_SIGNAL", "SIGNAL", "SENSE_MARKER", "MOVE_TOWARD_MARKER"}
        ]
        if channel_indices:
            channel = rng.randrange(SIGNAL_CHANNEL_COUNT)
            if rng.random() < 0.6:
                for index in channel_indices:
                    if child[index].op in {"SENSE_SIGNAL", "MOVE_TOWARD_SIGNAL", "SIGNAL"}:
                        child[index] = Instruction(child[index].op, (channel,))
                    else:
                        child[index] = Instruction(child[index].op, (rng.randrange(MARKER_COUNT),))
            else:
                index = rng.choice(channel_indices)
                if child[index].op in {"SENSE_SIGNAL", "MOVE_TOWARD_SIGNAL", "SIGNAL"}:
                    child[index] = Instruction(child[index].op, (channel,))
                else:
                    child[index] = Instruction(child[index].op, (rng.randrange(MARKER_COUNT),))
        else:
            child[rng.randrange(len(child))] = random_instruction(rng, max(1, len(child)))

    return normalize_genome(child, max_len)
