from __future__ import annotations

from dataclasses import dataclass

from .actions import ActionProposal, ActionType
from .config import PlayerPolicy, SimulationConfig
from .entity import Entity
from .genome import ACTION_OPS, Instruction
from .markers import MARKER_SETTLEMENT
from .observation import Observation


ACTION_BY_OP = {
    "MOVE_RANDOM": ActionType.MOVE_RANDOM,
    "MOVE_TOWARD_SIGNAL": ActionType.MOVE_TOWARD_SIGNAL,
    "MOVE_TOWARD_MARKER": ActionType.MOVE_TOWARD_MARKER,
    "GATHER": ActionType.GATHER,
    "GATHER_WATER": ActionType.GATHER_WATER,
    "DROP": ActionType.DROP,
    "DRINK": ActionType.DRINK,
    "REST": ActionType.REST,
    "SIGNAL": ActionType.SIGNAL,
    "FOUND_SETTLEMENT": ActionType.FOUND_SETTLEMENT,
    "NOOP": ActionType.NOOP,
}


@dataclass
class GenomeVM:
    config: SimulationConfig
    policy: PlayerPolicy

    def decide(self, entity: Entity, observation: Observation) -> ActionProposal:
        if not entity.genome:
            return ActionProposal(ActionType.NOOP)

        candidates: list[ActionProposal] = []
        for _ in range(self.config.max_instructions_per_tick):
            instruction = entity.genome[entity.pc % len(entity.genome)]
            entity.pc = (entity.pc + 1) % len(entity.genome)
            proposal = self._execute_instruction(entity, observation, instruction)
            if proposal is not None:
                candidates.append(proposal)

        if not candidates:
            candidates.append(ActionProposal(ActionType.NOOP))

        return max(candidates, key=lambda proposal: self._score_action(entity, observation, proposal))

    def _execute_instruction(
        self,
        entity: Entity,
        observation: Observation,
        instruction: Instruction,
    ) -> ActionProposal | None:
        op = instruction.op

        if op == "SENSE_SIGNAL":
            channel = _instruction_channel(instruction, self.config.signal_channel_count)
            target = observation.nearest_signals.get(channel)
            if target is not None:
                entity.memory[f"signal:{channel}"] = {"pos": target, "age": entity.age}
            elif observation.nearest_signal is not None and observation.signal_channel is not None:
                entity.memory[f"signal:{observation.signal_channel}"] = {"pos": observation.nearest_signal, "age": entity.age}
            return None

        if op == "SENSE_MARKER":
            marker_id = _instruction_marker(instruction, self.config.marker_count)
            target = observation.nearest_markers.get(marker_id)
            if target is not None:
                entity.memory[f"marker:{marker_id}"] = {"pos": target, "age": entity.age}
            return None

        if op == "SENSE_NEIGHBORS":
            entity.memory["nearby_entities"] = observation.nearby_entities
            return None

        if op == "IF_ENERGY_LOW":
            target = int(instruction.args[0]) if instruction.args else 0
            threshold = float(instruction.args[1]) if len(instruction.args) > 1 else 0.35
            if observation.energy_ratio < threshold:
                entity.pc = target % len(entity.genome)
            return None

        if op == "IF_HYDRATION_LOW":
            target = int(instruction.args[0]) if instruction.args else 0
            threshold = float(instruction.args[1]) if len(instruction.args) > 1 else 0.45
            if observation.hydration_ratio < threshold:
                entity.pc = target % len(entity.genome)
            return None

        if op == "JUMP":
            target = int(instruction.args[0]) if instruction.args else 0
            entity.pc = target % len(entity.genome)
            return None

        if op in ACTION_OPS:
            action_type = ACTION_BY_OP[op]
            if action_type == ActionType.MOVE_TOWARD_SIGNAL:
                channel = _instruction_channel(instruction, self.config.signal_channel_count)
                target = observation.nearest_signals.get(channel) or _remembered_position(
                    entity.memory.get(f"signal:{channel}"),
                    entity.age,
                    self.config.signal_memory_ticks,
                )
                return ActionProposal(action_type, target if _is_position(target) else None, signal_channel=channel)
            if action_type == ActionType.MOVE_TOWARD_MARKER:
                marker_id = _instruction_marker(instruction, self.config.marker_count)
                target = observation.nearest_markers.get(marker_id) or _remembered_position(
                    entity.memory.get(f"marker:{marker_id}"),
                    entity.age,
                    self.config.marker_memory_ticks,
                )
                if target is None and marker_id == MARKER_SETTLEMENT:
                    target = entity.memory.get("storage") or entity.memory.get("settlement")
                return ActionProposal(action_type, target if _is_position(target) else None, marker_id=marker_id)
            if action_type == ActionType.SIGNAL:
                channel = _instruction_channel(instruction, self.config.signal_channel_count)
                return ActionProposal(action_type, signal_channel=channel)
            return ActionProposal(action_type)

        return None

    def _score_action(
        self,
        entity: Entity,
        observation: Observation,
        proposal: ActionProposal,
    ) -> float:
        weights = entity.weights
        action = proposal.action_type
        hunger = 1.0 - observation.energy_ratio
        thirst = 1.0 - observation.hydration_ratio
        inventory_ratio = min(entity.food / max(1, self.config.inventory_capacity), 1.0)
        water_inventory_ratio = min(entity.water / max(1, self.config.water_capacity), 1.0)
        carried = max(inventory_ratio, water_inventory_ratio)
        food_need, water_need = _settlement_needs(entity)
        food_here = 1.0 if observation.food_on_tile > 0 else 0.0
        food_nearby = 1.0 if observation.nearest_food is not None else 0.0
        water_nearby = 1.0 if observation.nearest_water is not None else 0.0
        near_water = 1.0 if observation.near_water else 0.0
        settlement_known = (
            1.0
            if observation.nearest_settlement
            or observation.nearest_storage
            or entity.memory.get("settlement")
            or entity.memory.get("storage")
            or entity.memory.get(f"marker:{MARKER_SETTLEMENT}")
            else 0.0
        )
        at_settlement = 1.0 if observation.at_settlement or observation.at_storage else 0.0
        neighbors = min(observation.nearby_entities / 6.0, 1.0)
        signal = min(observation.signal_strength / max(1, self.config.signal_ttl), 1.0)
        emergency_hunger = observation.energy_ratio <= self.config.settlement_food_emergency_energy_ratio
        emergency_thirst = observation.hydration_ratio <= self.config.settlement_water_emergency_hydration_ratio
        settlement_food_available = (
            observation.at_settlement
            and observation.settlement_food > 0
            and emergency_hunger
        )
        settlement_water_capacity = self.config.settlement_water_capacity + observation.settlement_level * self.config.settlement_water_capacity_per_level
        water_storage_full = observation.at_settlement and observation.settlement_water >= settlement_water_capacity
        can_rest = entity.food > 0 or settlement_food_available
        can_drop = at_settlement > 0.0 and (inventory_ratio > 0.0 or water_inventory_ratio > 0.0)
        can_found = (
            entity.age >= self.config.found_settlement_min_age
            and entity.energy >= self.config.found_settlement_min_energy
            and entity.food >= self.config.found_settlement_food_cost
            and entity.water >= self.config.found_settlement_water_cost
        )
        storage_distance = _known_storage_distance(entity, observation)
        far_from_known_storage = storage_distance is None or storage_distance >= self.config.settlement_min_distance
        expansion_site = can_found and near_water > 0.0 and far_from_known_storage
        founding_ready = can_found and settlement_known > 0.0 and not observation.at_settlement and not observation.at_storage

        score = weights.get(f"action:{action.value}", 0.0)
        score += self.policy.action_bias.get(action.value, 0.0)

        if action == ActionType.GATHER:
            score += weights.get("hunger", 0.0) * hunger
            score += weights.get("food_nearby", 0.0) * food_here * 2.0
            score += food_need * (1.0 - inventory_ratio) * 1.3
            score -= 1.4 if observation.food_on_tile <= 0 else 0.0
            score -= 2.0 if inventory_ratio >= 1.0 else 0.0
        elif action == ActionType.MOVE_TOWARD_SIGNAL:
            channel = proposal.signal_channel if proposal.signal_channel is not None else 0
            channel_strength = min(observation.signal_strengths.get(channel, 0) / max(1, self.config.signal_ttl), 1.0)
            signal_value = _association_value(entity, "signal_model", channel, hunger, thirst, carried)
            reason_to_follow = signal_value > 0.05 or hunger > 0.35 or thirst > 0.35 or carried > 0.25 or max(food_need, water_need) > 0.25
            score += signal_value * 3.0
            score += weights.get("cooperation", 0.0) * 0.5
            score += weights.get("signal", 0.0) * channel_strength * 0.6
            score += self.policy.action_bias.get("SIGNAL", 0.0) * 0.35
            sparse_unknown_signal = proposal.target is not None and not reason_to_follow and neighbors < 0.35
            score += (0.70 if reason_to_follow else 0.55 if sparse_unknown_signal else 0.05) if proposal.target is not None else -1.0
            score += max(food_need, water_need) * 0.45 if proposal.target is not None else 0.0
            score += carried * 0.35 if proposal.target is not None else 0.0
            score -= neighbors * (0.6 if reason_to_follow else 1.8)
            score -= 1.2 if neighbors > 0.55 and not reason_to_follow else 0.0
            score -= 0.5 if proposal.target == entity.pos else 0.0
        elif action == ActionType.MOVE_TOWARD_MARKER:
            marker_id = proposal.marker_id if proposal.marker_id is not None else 0
            marker_value = _association_value(entity, "marker_model", marker_id, hunger, thirst, carried)
            returning_to_settlement = marker_id == MARKER_SETTLEMENT and proposal.target is not None
            score += marker_value * 2.2
            score += weights.get("exploration", 0.0) * 0.35
            score += 0.2 if hunger > 0.35 or thirst > 0.35 else 0.0
            score += 0.25 if proposal.target is not None else -0.9
            score += carried * 0.75 if proposal.target is not None else 0.0
            score += (inventory_ratio + water_inventory_ratio) * 1.25 if returning_to_settlement else 0.0
            score += _needed_carry_value(inventory_ratio, water_inventory_ratio, food_need, water_need) * 1.5 if returning_to_settlement else 0.0
            score -= 3.2 if returning_to_settlement and founding_ready else 0.0
            score -= 0.5 if proposal.target == entity.pos else 0.0
        elif action == ActionType.DROP:
            score += weights.get("inventory", 0.0) * inventory_ratio * 2.0
            score += weights.get("water_inventory", 0.0) * water_inventory_ratio * 1.4
            score += weights.get("storage_nearby", 0.0) * at_settlement * 2.0
            score += weights.get("settlement_nearby", 0.0) * at_settlement * 2.0
            score += _needed_carry_value(inventory_ratio, water_inventory_ratio, food_need, water_need) * at_settlement * 2.0
            score -= 1.5 if inventory_ratio <= 0.0 and water_inventory_ratio <= 0.0 else 0.0
            score -= 3.0 if not at_settlement else 0.0
            score -= 4.0 if not can_drop else 0.0
            score -= 6.0 if water_storage_full and inventory_ratio <= 0.0 and water_inventory_ratio > 0.0 else 0.0
        elif action == ActionType.GATHER_WATER:
            score += weights.get("thirst", 0.0) * thirst * 2.2
            score += weights.get("water_nearby", 0.0) * near_water * 0.6
            score += water_need * (1.0 - water_inventory_ratio) * 1.45
            score += max(0.0, water_need - food_need) * near_water * 0.9
            score -= 1.4 if not observation.near_water else 0.0
            score -= 2.0 if water_inventory_ratio >= 1.0 else 0.0
            score -= 0.9 if observation.hydration_ratio > 0.7 and water_inventory_ratio > 0.25 else 0.0
        elif action == ActionType.DRINK:
            available = entity.water > 0 or (observation.at_settlement and observation.settlement_water > 0 and emergency_thirst)
            score += weights.get("thirst", 0.0) * thirst * 2.4
            score += 0.3 if available else -1.2
            score -= 1.2 if observation.hydration_ratio > 0.75 else 0.0
            score -= 1.2 if settlement_known and water_inventory_ratio > 0.0 and observation.hydration_ratio > 0.35 else 0.0
        elif action == ActionType.REST:
            score += weights.get("hunger", 0.0) * hunger * 1.5
            score += 0.8 if entity.food > 0 and hunger > 0.4 else 0.0
            score += 0.10 if entity.food > 0 and hunger <= 0.4 else 0.0
            score += 0.4 if settlement_food_available else 0.0
            score -= 1.8 if not can_rest else 0.0
            score -= 1.2 if entity.food > 0 and hunger < 0.55 and not at_settlement and settlement_known else 0.0
            score -= 1.2 if entity.food <= 0 and observation.at_settlement and not settlement_food_available else 0.0
        elif action == ActionType.SIGNAL:
            channel = proposal.signal_channel if proposal.signal_channel is not None else 0
            channel_strength = min(observation.signal_strengths.get(channel, 0) / max(1, self.config.signal_ttl), 1.0)
            call_need = max(food_need, water_need) if observation.at_settlement else 0.0
            water_context = observation.near_water
            food_context = observation.food_on_tile > 0
            local_resource = water_context or food_context
            water_call = water_need if water_context else 0.0
            food_call = food_need if food_context else 0.0
            discovery_call = 0.35 if local_resource and not observation.at_settlement and not settlement_known else 0.0
            cause_strength = max(call_need, water_call, food_call, discovery_call)
            useful_context = cause_strength > 0.10
            last_signal_age = entity.memory.get("last_signal_age")
            signal_cooldown = 0
            if isinstance(last_signal_age, int):
                signal_cooldown = max(0, min(24, self.config.signal_ttl // 5) - (entity.age - last_signal_age))
            score += weights.get("signal", 0.0) * 0.15
            score += weights.get("cooperation", 0.0) * max(cause_strength, carried * 0.25)
            score += cause_strength * 2.2
            score += max(0.0, water_call - food_call) * 1.0
            score += call_need * 0.6 if neighbors < 0.35 else 0.0
            score += 0.50 if entity.memory.get("recent_signal_teach_ttl", 0) > 0 else 0.0
            score -= 2.2 if not useful_context else 0.0
            score -= neighbors * (1.0 if useful_context else 2.0)
            score -= 1.5 if observation.at_settlement and call_need <= 0.15 else 0.0
            score -= signal_cooldown * 0.08
            score -= 0.7 if observation.energy_ratio < 0.45 or observation.hydration_ratio < 0.35 else 0.0
            score -= channel_strength * 0.75
            score -= signal * 0.15
        elif action == ActionType.FOUND_SETTLEMENT:
            score += weights.get("settlement", 0.0)
            score += weights.get("water_nearby", 0.0) * near_water * 1.2
            score += weights.get("food_nearby", 0.0) * food_nearby * 0.5
            if expansion_site:
                score += 9.0
                score += weights.get("inventory", 0.0) * inventory_ratio
                score += weights.get("water_inventory", 0.0) * water_inventory_ratio
                score += 1.5 if inventory_ratio > 0.0 and water_inventory_ratio > 0.0 else 0.0
            else:
                score += 0.6 if not settlement_known else -4.0
            score += 0.45 if entity.food > 0 or entity.water > 0 else 0.0
            score -= 6.0 if not can_found else 0.0
        elif action == ActionType.MOVE_RANDOM:
            score += weights.get("exploration", 0.0)
            score += 0.25 if observation.nearest_food is None and observation.nearest_water is None else 0.0
            score += 1.6 if founding_ready and not expansion_site else 0.0
            score -= carried * 0.4 if settlement_known and not founding_ready else inventory_ratio * 0.2
        elif action == ActionType.NOOP:
            score -= 1.0

        return score


def _is_position(value: object) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], int)
        and isinstance(value[1], int)
    )


def _remembered_position(value: object, current_age: int, max_age: int) -> tuple[int, int] | None:
    if _is_position(value):
        return value
    if not isinstance(value, dict):
        return None
    pos = value.get("pos")
    age = value.get("age")
    if not _is_position(pos):
        return None
    try:
        seen_age = int(age)
    except (TypeError, ValueError):
        return None
    if current_age - seen_age > max_age:
        return None
    return pos


def _instruction_channel(instruction: Instruction, channel_count: int) -> int:
    if not instruction.args:
        return 0
    return int(instruction.args[0]) % max(1, channel_count)


def _instruction_marker(instruction: Instruction, marker_count: int) -> int:
    if not instruction.args:
        return 0
    return int(instruction.args[0]) % max(1, marker_count)


def _association_value(
    entity: Entity,
    model_name: str,
    key: int,
    hunger: float,
    thirst: float,
    carried: float,
) -> float:
    model = entity.memory.get(model_name, {})
    values = model.get(key, {}) if isinstance(model, dict) else {}
    if not isinstance(values, dict):
        return 0.0
    confidence = float(values.get("confidence", 0.0))
    return (
        float(values.get("food", 0.0)) * hunger
        + float(values.get("hydration", 0.0)) * max(thirst, 0.25) * 1.4
        + float(values.get("settlement", 0.0)) * carried
        + confidence * 0.1
    )


def _settlement_needs(entity: Entity) -> tuple[float, float]:
    if int(entity.memory.get("settlement_need_ttl", 0)) <= 0:
        return 0.0, 0.0
    need = entity.memory.get("settlement_need")
    if not isinstance(need, dict):
        return 0.0, 0.0
    return _clamped_float(need.get("food", 0.0)), _clamped_float(need.get("water", 0.0))


def _known_storage_distance(entity: Entity, observation: Observation) -> int | None:
    target = observation.nearest_storage or observation.nearest_settlement
    if not _is_position(target):
        target = entity.memory.get("storage") or entity.memory.get("settlement") or entity.memory.get(f"marker:{MARKER_SETTLEMENT}")
    if isinstance(target, dict):
        target = target.get("pos")
    if not _is_position(target):
        return None
    return abs(observation.position[0] - target[0]) + abs(observation.position[1] - target[1])


def _needed_carry_value(food_ratio: float, water_ratio: float, food_need: float, water_need: float) -> float:
    return food_ratio * max(0.25, food_need) + water_ratio * water_need


def _clamped_float(value: object) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, numeric))
