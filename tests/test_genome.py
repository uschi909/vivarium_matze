from __future__ import annotations

from random import Random

from vivarium.genome import ACTION_OPS, VALID_OPS, random_genome


def test_random_genome_uses_requested_lengths_and_valid_ops() -> None:
    rng = Random(1)

    genomes = [random_genome(rng, min_len=4, max_len=14) for _ in range(24)]

    assert all(4 <= len(genome) <= 14 for genome in genomes)
    assert all(instruction.op in VALID_OPS for genome in genomes for instruction in genome)
    assert all(any(instruction.op in ACTION_OPS - {"NOOP"} for instruction in genome) for genome in genomes)
    assert len({tuple((instruction.op, instruction.args) for instruction in genome) for genome in genomes}) > 1


def test_random_genome_can_require_survival_chain() -> None:
    rng = Random(1)

    genome = random_genome(rng, min_len=4, max_len=14, require_survival_chain=True)
    ops = {instruction.op for instruction in genome}

    assert "GATHER" in ops
    assert "REST" in ops
    assert "GATHER_WATER" in ops
    assert "DRINK" in ops
