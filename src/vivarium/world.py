from __future__ import annotations

from dataclasses import dataclass
from random import Random

from .actions import ActionProposal, ActionResult, ActionType, Position
from .config import SimulationConfig
from .entity import Entity
from .markers import MARKER_FARM, MARKER_FOOD, MARKER_FOREST, MARKER_OPEN, MARKER_SETTLEMENT, MARKER_WATER_ACCESS
from .observation import Observation
from .vm import GenomeVM


TERRAIN_GRASS = "grass"
TERRAIN_FOREST = "forest"
TERRAIN_FARM = "farm"
TERRAIN_WATER = "water"

@dataclass
class Tile:
    terrain: str
    food: int = 0
    water: int = 0
    water_capacity: int = 0
    storage: bool = False
    settlement_id: int | None = None
    farm_owner_id: int | None = None
    signal: int = 0
    signal_channel: int | None = None
    signal_sender_id: int | None = None

    @property
    def walkable(self) -> bool:
        return self.terrain != TERRAIN_WATER


@dataclass
class Settlement:
    settlement_id: int
    x: int
    y: int
    founded_tick: int
    stored_food: int = 0
    stored_water: int = 0
    level: int = 0
    visits: int = 0
    deposits: int = 0
    births: int = 0
    last_visit_tick: int = 0
    last_upkeep_tick: int = 0
    last_farm_water_tick: int = 0
    last_birth_tick: int = -10**9
    last_entry_tick: int = -10**9
    last_food_deposit_tick: int = -10**9
    last_water_deposit_tick: int = -10**9

    @property
    def pos(self) -> Position:
        return (self.x, self.y)


class World:
    def __init__(self, config: SimulationConfig, rng: Random):
        self.config = config
        self.rng = rng
        self.width = config.width
        self.height = config.height
        self.tick = 0
        self.deaths = 0
        self.births = 0
        self.settlement_degrades = 0
        self.settlements_abandoned = 0
        self.stored_food = 0
        self.stored_water = 0
        self.settlements: list[Settlement] = []
        self.next_settlement_id = 0
        self._active_entities: dict[int, Entity] = {}
        self.water_sources: set[Position] = set()
        self.active_water_sources: set[Position] = set()
        self.active_signals: set[Position] = set()
        self.grid = self._generate_grid()
        self._carve_water_features()
        self._index_water_sources()
        self._seed_initial_settlements()

    def _generate_grid(self) -> list[list[Tile]]:
        grid: list[list[Tile]] = []
        for y in range(self.height):
            row: list[Tile] = []
            for x in range(self.width):
                roll = self.rng.random()
                if roll < self.config.water_chance:
                    tile = self._water_tile(self._shallow_water_capacity())
                elif roll < self.config.water_chance + self.config.forest_chance:
                    food = self.rng.randint(1, self.config.max_food_per_tile) if self.rng.random() < self.config.initial_food_chance * 0.25 else 0
                    tile = Tile(TERRAIN_FOREST, food=food)
                else:
                    food = 1 if self.rng.random() < self.config.initial_food_chance * 0.08 else 0
                    tile = Tile(TERRAIN_GRASS, food=food)
                row.append(tile)
            grid.append(row)
        self._seed_food_clusters(grid)
        return grid

    def _water_tile(self, capacity: int) -> Tile:
        capacity = max(0, capacity)
        return Tile(TERRAIN_WATER, water=capacity, water_capacity=capacity)

    def _shallow_water_capacity(self) -> int:
        capacity = max(1, self.config.shallow_water_capacity)
        return self.rng.randint(max(1, capacity // 2), capacity)

    def _seed_food_clusters(self, grid: list[list[Tile]]) -> None:
        radius = max(0, self.config.food_cluster_radius)
        if radius <= 0 or self.config.food_cluster_count <= 0 or self.config.food_cluster_chance <= 0.0:
            return

        for _ in range(self.config.food_cluster_count):
            center = self._random_walkable_grid_position(grid)
            if center is None:
                return
            cx, cy = center
            for y in range(max(0, cy - radius), min(self.height, cy + radius + 1)):
                for x in range(max(0, cx - radius), min(self.width, cx + radius + 1)):
                    tile = grid[y][x]
                    if not tile.walkable:
                        continue
                    distance = abs(cx - x) + abs(cy - y)
                    if distance > radius:
                        continue
                    falloff = 1.0 - distance / (radius + 1)
                    if self.rng.random() >= self.config.food_cluster_chance * falloff:
                        continue
                    if tile.terrain == TERRAIN_GRASS and self.rng.random() < 0.35:
                        tile.terrain = TERRAIN_FOREST
                    tile.food = min(self.config.max_food_per_tile, max(tile.food, 1) + self.rng.randint(0, 1))

    def _random_walkable_grid_position(self, grid: list[list[Tile]]) -> Position | None:
        for _ in range(max(32, self.width * self.height)):
            x = self.rng.randrange(self.width)
            y = self.rng.randrange(self.height)
            if grid[y][x].walkable:
                return (x, y)
        return None

    def _carve_water_features(self) -> None:
        if self.config.water_source_count <= 0:
            return
        centers = [(self.width // 2 - 7, self.height // 2)]
        for _ in range(max(0, self.config.water_source_count - 1)):
            centers.append((self.rng.randrange(self.width), self.rng.randrange(self.height)))

        radius = self.config.water_source_radius
        for cx, cy in centers:
            for y in range(cy - radius, cy + radius + 1):
                for x in range(cx - radius, cx + radius + 1):
                    if not self.in_bounds((x, y)):
                        continue
                    distance = abs(cx - x) + abs(cy - y)
                    if distance <= radius and self.rng.random() < 0.85 - (distance * 0.12):
                        capacity = self._source_water_capacity(distance, radius)
                        existing = self.grid[y][x]
                        if existing.terrain == TERRAIN_WATER:
                            capacity = max(capacity, existing.water_capacity)
                        self.grid[y][x] = self._water_tile(capacity)

    def _source_water_capacity(self, distance: int, radius: int) -> int:
        source_capacity = max(self.config.shallow_water_capacity, self.config.water_source_capacity)
        if radius <= 0:
            return source_capacity
        falloff = 1.0 - distance / (radius + 1)
        return max(self.config.shallow_water_capacity, int(source_capacity * falloff))

    def _index_water_sources(self) -> None:
        self.water_sources = {
            (x, y)
            for y, row in enumerate(self.grid)
            for x, tile in enumerate(row)
            if tile.terrain == TERRAIN_WATER
        }
        self.active_water_sources = {pos for pos in self.water_sources if self.tile(pos).water > 0}
        self._refresh_water_access()

    def water_reservoirs(self) -> dict[Position, tuple[Position, float]]:
        reservoirs: dict[Position, tuple[Position, float]] = {}
        for component in self._water_components():
            total_capacity = sum(max(0, self.tile(pos).water_capacity) for pos in component)
            if total_capacity <= 0:
                continue
            fill = sum(max(0, self.tile(pos).water) for pos in component) / total_capacity
            reservoir_key = min(component)
            for pos in component:
                reservoirs[pos] = (reservoir_key, max(0.0, min(fill, 1.0)))
        return reservoirs

    def _refresh_water_access(self) -> None:
        self.water_access = [[False for _ in range(self.width)] for _ in range(self.height)]
        self.water_growth_access = [[False for _ in range(self.width)] for _ in range(self.height)]
        for sx, sy in self.active_water_sources:
            for y in range(max(0, sy - 2), min(self.height, sy + 3)):
                for x in range(max(0, sx - 2), min(self.width, sx + 3)):
                    distance = abs(sx - x) + abs(sy - y)
                    if distance > 2 or not self.grid[y][x].walkable:
                        continue
                    self.water_growth_access[y][x] = True
                    if distance <= 1:
                        self.water_access[y][x] = True

    def _seed_initial_settlements(self) -> None:
        for _ in range(self.config.initial_settlements):
            pos = self._find_settlement_site(prefer_center=True)
            if pos is not None:
                self.create_settlement(pos, level=1)

    def _find_settlement_site(self, prefer_center: bool = False) -> Position | None:
        candidates: list[Position] = []
        if prefer_center:
            cx, cy = self.width // 2, self.height // 2
            max_radius = max(self.width, self.height)
            for radius in range(max_radius):
                for y in range(cy - radius, cy + radius + 1):
                    for x in range(cx - radius, cx + radius + 1):
                        pos = (x, y)
                        if self._valid_settlement_site(pos):
                            return pos
        else:
            for y in range(self.height):
                for x in range(self.width):
                    pos = (x, y)
                    if self._valid_settlement_site(pos):
                        candidates.append(pos)
            if candidates:
                return self.rng.choice(candidates)
        return None

    def _valid_settlement_site(self, pos: Position) -> bool:
        if not self.in_bounds(pos):
            return False
        tile = self.tile(pos)
        if not tile.walkable or tile.storage:
            return False
        if tile.farm_owner_id is not None:
            return False
        if not self._near_water(pos, self.config.settlement_water_radius):
            return False
        for settlement in self.settlements:
            if self._distance(pos, settlement.pos) < self.config.settlement_min_distance:
                return False
        return True

    def create_settlement(self, pos: Position, level: int = 0) -> Settlement:
        settlement = Settlement(
            settlement_id=self.next_settlement_id,
            x=pos[0],
            y=pos[1],
            founded_tick=self.tick,
            level=level,
            last_visit_tick=self.tick,
            last_upkeep_tick=self.tick,
            last_farm_water_tick=self.tick,
        )
        self.next_settlement_id += 1
        self.settlements.append(settlement)
        tile = self.tile(pos)
        tile.terrain = TERRAIN_GRASS
        tile.storage = True
        tile.settlement_id = settlement.settlement_id
        tile.farm_owner_id = None
        tile.food = 0
        tile.water = 0
        tile.water_capacity = 0
        return settlement

    def in_bounds(self, pos: Position) -> bool:
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def tile(self, pos: Position) -> Tile:
        x, y = pos
        return self.grid[y][x]

    def settlement_at(self, pos: Position) -> Settlement | None:
        tile = self.tile(pos)
        if tile.settlement_id is None:
            return None
        return self._settlement_by_id(tile.settlement_id)

    def _storage_settlement_at(self, pos: Position) -> Settlement | None:
        settlement = self.settlement_at(pos)
        if settlement is not None:
            return settlement
        if self.config.storage_radius <= 0:
            return None
        best: Settlement | None = None
        best_distance: int | None = None
        for candidate in self.settlements:
            distance = self._distance(pos, candidate.pos)
            if distance > self.config.storage_radius:
                continue
            if best_distance is None or distance < best_distance:
                best = candidate
                best_distance = distance
        return best

    def _settlement_by_id(self, settlement_id: int | None) -> Settlement | None:
        if settlement_id is None:
            return None
        for settlement in self.settlements:
            if settlement.settlement_id == settlement_id:
                return settlement
        return None

    def farm_count(self, settlement: Settlement | None = None) -> int:
        owner_id = settlement.settlement_id if settlement is not None else None
        count = 0
        for row in self.grid:
            for tile in row:
                if tile.terrain != TERRAIN_FARM:
                    continue
                if owner_id is None or tile.farm_owner_id == owner_id:
                    count += 1
        return count

    def max_settlement_level(self) -> int:
        return max((settlement.level for settlement in self.settlements), default=0)

    def average_shelter_quality(self) -> float:
        if not self.settlements:
            return 0.0
        return sum(self._shelter_quality(settlement) for settlement in self.settlements) / len(self.settlements)

    def _tile_markers(self, pos: Position) -> list[int]:
        tile = self.tile(pos)
        if not tile.walkable:
            return []
        markers: list[int] = []
        if self._has_water_access(pos):
            markers.append(MARKER_WATER_ACCESS)
        if tile.food > 0:
            markers.append(MARKER_FOOD)
        if tile.storage:
            markers.append(MARKER_SETTLEMENT)
        if tile.terrain == TERRAIN_FARM:
            markers.append(MARKER_FARM)
        if tile.terrain == TERRAIN_FOREST:
            markers.append(MARKER_FOREST)
        elif tile.terrain == TERRAIN_GRASS and not tile.storage:
            markers.append(MARKER_OPEN)
        return markers

    def _distance(self, a: Position, b: Position) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _near_water(self, pos: Position, radius: int = 1, active_only: bool = True) -> bool:
        if active_only and self.in_bounds(pos):
            x, y = pos
            if radius <= 1:
                return self.water_access[y][x]
            if radius == 2:
                return self.water_growth_access[y][x]
        return self._nearest_water_source(pos, radius, active_only=active_only) is not None

    def _nearest_water_source(self, pos: Position, radius: int = 1, active_only: bool = True) -> Position | None:
        best: Position | None = None
        best_distance: int | None = None
        if radius > 2:
            sources = self.active_water_sources if active_only else self.water_sources
            for source in sources:
                distance = self._distance(pos, source)
                if distance > radius:
                    continue
                if best_distance is None or distance < best_distance:
                    best = source
                    best_distance = distance
            return best

        x, y = pos
        for yy in range(y - radius, y + radius + 1):
            for xx in range(x - radius, x + radius + 1):
                other = (xx, yy)
                if not self.in_bounds(other):
                    continue
                distance = self._distance(pos, other)
                if distance > radius:
                    continue
                tile = self.tile(other)
                if tile.terrain != TERRAIN_WATER:
                    continue
                if active_only and tile.water <= 0:
                    continue
                if best_distance is None or distance < best_distance:
                    best = other
                    best_distance = distance
        return best

    def _has_water_access(self, pos: Position) -> bool:
        if not self.in_bounds(pos):
            return False
        x, y = pos
        return self.water_access[y][x]

    def _near_settlement(self, pos: Position, radius: int) -> bool:
        for settlement in self.settlements:
            if self._distance(pos, settlement.pos) <= radius:
                return True
        return False

    def _shelter_level(self, pos: Position) -> int | None:
        shelter = self._best_shelter(pos)
        return shelter.level if shelter is not None else None

    def shelter_at(self, pos: Position) -> Settlement | None:
        return self._best_shelter(pos)

    def _best_shelter(self, pos: Position) -> Settlement | None:
        best: Settlement | None = None
        for settlement in self.settlements:
            radius = self.config.shelter_radius + settlement.level * self.config.shelter_radius_per_level
            if self._distance(pos, settlement.pos) <= radius:
                if best is None or settlement.level > best.level:
                    best = settlement
        return best

    def _shelter_quality(self, settlement: Settlement | None) -> float:
        if settlement is None:
            return 0.0
        target = self.config.shelter_stock_target + settlement.level * self.config.shelter_stock_target_per_level
        if target <= 0:
            return 1.0
        stock = settlement.stored_food + settlement.stored_water
        stock_quality = min(1.0, stock / target)
        quality = stock_quality * self._settlement_visit_quality(settlement)
        return min(1.0, max(self.config.shelter_min_quality, quality))

    def _settlement_visit_quality(self, settlement: Settlement) -> float:
        grace = self.config.settlement_visit_grace_ticks
        if grace <= 0:
            return 1.0 if self.tick <= settlement.last_visit_tick else self.config.shelter_min_quality
        elapsed = max(0, self.tick - settlement.last_visit_tick)
        fade = min(elapsed / grace, 1.0)
        return 1.0 - fade * (1.0 - self.config.shelter_min_quality)

    def _nearest_water_access(self, pos: Position, radius: int) -> Position | None:
        best: Position | None = None
        best_distance: int | None = None
        x, y = pos
        for yy in range(max(0, y - radius), min(self.height, y + radius + 1)):
            dy = abs(y - yy)
            reach = radius - dy
            for xx in range(max(0, x - reach), min(self.width, x + reach + 1)):
                if not self.water_access[yy][xx]:
                    continue
                distance = dy + abs(x - xx)
                if best_distance is None or distance < best_distance:
                    best = (xx, yy)
                    best_distance = distance
        return best

    def spawn_position(self) -> Position:
        cx, cy = self.width // 2, self.height // 2
        for _ in range(1000):
            x = min(max(cx + self.rng.randint(-8, 8), 0), self.width - 1)
            y = min(max(cy + self.rng.randint(-8, 8), 0), self.height - 1)
            if self.tile((x, y)).walkable:
                return (x, y)
        return (cx, cy)

    def observe(self, entity: Entity, entities: list[Entity]) -> Observation:
        radius = self.config.vision_radius
        signal_radius = radius + self.config.signal_radius_bonus
        nearest_food: Position | None = None
        nearest_food_distance: int | None = None
        nearest_storage: Position | None = None
        nearest_storage_distance: int | None = None
        nearest_water = self._nearest_water_access(entity.pos, radius)
        signal_strength = 0
        signal_channel: int | None = None
        nearest_signal: Position | None = None
        nearest_signal_distance: int | None = None
        nearest_signals: dict[int, Position] = {}
        nearest_signal_distances: dict[int, int] = {}
        signal_strengths: dict[int, int] = {}
        nearest_markers: dict[int, Position] = {}
        nearest_marker_distances: dict[int, int] = {}

        ex, ey = entity.pos
        for x, y in self.active_signals:
            distance = abs(ex - x) + abs(ey - y)
            if distance > signal_radius:
                continue
            tile = self.grid[y][x]
            if tile.signal <= 0:
                continue
            if tile.signal_channel is not None:
                channel = tile.signal_channel
                signal_strengths[channel] = max(signal_strengths.get(channel, 0), tile.signal)
                if channel not in nearest_signal_distances or distance < nearest_signal_distances[channel]:
                    nearest_signals[channel] = (x, y)
                    nearest_signal_distances[channel] = distance
                if nearest_signal_distance is None or distance < nearest_signal_distance or tile.signal > signal_strength:
                    nearest_signal = (x, y)
                    nearest_signal_distance = distance
                    signal_channel = channel
            if tile.signal > signal_strength:
                signal_strength = tile.signal

        for y in range(max(0, ey - radius), min(self.height, ey + radius + 1)):
            dy = abs(ey - y)
            reach = radius - dy
            for x in range(max(0, ex - reach), min(self.width, ex + reach + 1)):
                distance = dy + abs(ex - x)
                tile = self.grid[y][x]
                if not tile.walkable:
                    continue

                marker_ids: list[int] = []
                if self.water_access[y][x]:
                    marker_ids.append(MARKER_WATER_ACCESS)
                if tile.food > 0:
                    marker_ids.append(MARKER_FOOD)
                    if nearest_food_distance is None or distance < nearest_food_distance:
                        nearest_food = (x, y)
                        nearest_food_distance = distance
                if tile.storage:
                    marker_ids.append(MARKER_SETTLEMENT)
                if tile.terrain == TERRAIN_FARM:
                    marker_ids.append(MARKER_FARM)
                if tile.terrain == TERRAIN_FOREST:
                    marker_ids.append(MARKER_FOREST)
                elif tile.terrain == TERRAIN_GRASS and not tile.storage:
                    marker_ids.append(MARKER_OPEN)
                for marker_id in marker_ids:
                    if marker_id not in nearest_marker_distances or distance < nearest_marker_distances[marker_id]:
                        nearest_markers[marker_id] = (x, y)
                        nearest_marker_distances[marker_id] = distance
                if tile.storage:
                    if nearest_storage_distance is None or distance < nearest_storage_distance:
                        nearest_storage = (x, y)
                        nearest_storage_distance = distance

        nearby_entities = 0
        for other in entities:
            if other is entity or not other.alive:
                continue
            if abs(other.x - ex) + abs(other.y - ey) <= radius:
                nearby_entities += 1

        current_tile = self.tile(entity.pos)
        settlement = self._storage_settlement_at(entity.pos)
        return Observation(
            position=entity.pos,
            energy_ratio=max(0.0, min(entity.energy / self.config.max_energy, 1.0)),
            food_on_tile=current_tile.food,
            nearest_food=nearest_food,
            nearest_storage=nearest_storage,
            at_storage=current_tile.storage,
            nearby_entities=nearby_entities,
            signal_strength=signal_strength,
            signal_channel=signal_channel,
            nearest_signal=nearest_signal,
            nearest_signals=nearest_signals,
            signal_strengths=signal_strengths,
            nearest_markers=nearest_markers,
            hydration_ratio=max(0.0, min(entity.hydration / self.config.max_hydration, 1.0)),
            nearest_water=nearest_water,
            near_water=self._near_water(entity.pos),
            nearest_settlement=nearest_storage,
            at_settlement=settlement is not None,
            settlement_food=settlement.stored_food if settlement is not None else 0,
            settlement_water=settlement.stored_water if settlement is not None else 0,
            settlement_level=settlement.level if settlement is not None else 0,
        )

    def step(self, entities: list[Entity], vm: GenomeVM) -> None:
        self.tick += 1
        self._regenerate_food()
        self._regenerate_water()
        self._decay_signals()
        self._active_entities = {entity.entity_id: entity for entity in entities}

        for entity in entities:
            if not entity.alive:
                continue

            entity.age += 1
            entity.stats.visited.add(entity.pos)
            if entity.memory.get("recent_success_ttl", 0) > 0:
                entity.memory["recent_success_ttl"] -= 1
            if entity.memory.get("recent_signal_teach_ttl", 0) > 0:
                entity.memory["recent_signal_teach_ttl"] -= 1
            need_ttl = int(entity.memory.get("settlement_need_ttl", 0))
            if need_ttl > 0:
                entity.memory["settlement_need_ttl"] = need_ttl - 1
            else:
                entity.memory.pop("settlement_need", None)
            self._update_settlement_presence(entity)
            storage_settlement = self._storage_settlement_at(entity.pos)
            if storage_settlement is not None:
                entity.stats.storage_visits += 1
                entity.memory["storage"] = storage_settlement.pos
                entity.memory["settlement"] = storage_settlement.pos
                entity.memory[f"marker:{MARKER_SETTLEMENT}"] = {"pos": storage_settlement.pos, "age": entity.age}
                self._update_settlement_need_memory(entity, storage_settlement)
            self._apply_settlement_stay_pressure(entity, self._best_shelter(entity.pos))
            entity.energy -= self.config.metabolism_cost
            entity.hydration = max(0.0, entity.hydration - self.config.thirst_cost)
            self._apply_shelter_effects(entity)
            if entity.hydration <= 0:
                entity.energy -= self.config.dehydration_energy_cost
            if entity.energy <= 0:
                self._kill(entity)
                continue

            observation = self.observe(entity, entities)
            proposal = vm.decide(entity, observation)
            result = self.apply_action(entity, proposal)
            if not result.success:
                entity.stats.failed_actions += 1
            if entity.energy <= 0:
                self._kill(entity)

        self._develop_settlements()

    def apply_action(self, entity: Entity, proposal: ActionProposal) -> ActionResult:
        action = proposal.action_type
        if action == ActionType.MOVE_RANDOM:
            return self._move_random(entity)
        if action == ActionType.MOVE_TOWARD_SIGNAL:
            return self._move_toward(entity, proposal.target, "signal", signal_channel=proposal.signal_channel)
        if action == ActionType.MOVE_TOWARD_MARKER:
            return self._move_toward(entity, proposal.target, "marker", marker_id=proposal.marker_id)
        if action == ActionType.GATHER:
            return self._gather(entity)
        if action == ActionType.GATHER_WATER:
            return self._gather_water(entity)
        if action == ActionType.DROP:
            return self._drop(entity)
        if action == ActionType.DRINK:
            return self._drink(entity)
        if action == ActionType.REST:
            return self._rest(entity)
        if action == ActionType.SIGNAL:
            return self._signal(entity, proposal.signal_channel)
        if action == ActionType.FOUND_SETTLEMENT:
            return self._found_settlement(entity)
        return ActionResult(True, "noop")

    def _move_random(self, entity: Entity) -> ActionResult:
        directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        self.rng.shuffle(directions)
        for dx, dy in directions:
            result = self._try_move(entity, (entity.x + dx, entity.y + dy))
            if result.success:
                return result
        entity.energy -= self.config.move_cost * 0.5
        return ActionResult(False, "blocked", energy_delta=-self.config.move_cost * 0.5)

    def _move_toward(
        self,
        entity: Entity,
        target: Position | None,
        reason: str,
        signal_channel: int | None = None,
        marker_id: int | None = None,
    ) -> ActionResult:
        if target is None or target == entity.pos:
            return self._move_random(entity)

        ex, ey = entity.pos
        tx, ty = target
        candidates: list[Position] = []
        if tx > ex:
            candidates.append((ex + 1, ey))
        elif tx < ex:
            candidates.append((ex - 1, ey))
        if ty > ey:
            candidates.append((ex, ey + 1))
        elif ty < ey:
            candidates.append((ex, ey - 1))
        self.rng.shuffle(candidates)
        for candidate in candidates:
            result = self._try_move(entity, candidate)
            if result.success:
                if reason == "signal":
                    entity.stats.signal_follows += 1
                    if signal_channel is not None:
                        followed_signal = {"channel": signal_channel, "tick": self.tick}
                        sender_id = self._signal_sender_id(target)
                        if sender_id is not None and sender_id != entity.entity_id:
                            followed_signal["sender_id"] = sender_id
                        entity.memory["last_followed_signal"] = followed_signal
                        self._credit_signal_context(entity, followed_signal, target)
                elif reason == "marker":
                    entity.stats.marker_follows += 1
                    if marker_id is not None:
                        entity.memory["last_followed_marker"] = {"marker": marker_id, "tick": self.tick}
                return result
        return self._move_random(entity) if reason else ActionResult(False, "blocked")

    def _try_move(self, entity: Entity, target: Position) -> ActionResult:
        if not self.in_bounds(target) or not self.tile(target).walkable:
            return ActionResult(False, "invalid_move")
        entity.pos = target
        self._update_settlement_presence(entity)
        entity.energy -= self.config.move_cost
        entity.stats.moves += 1
        return ActionResult(True, "moved", energy_delta=-self.config.move_cost)

    def _gather(self, entity: Entity) -> ActionResult:
        tile = self.tile(entity.pos)
        if tile.food <= 0:
            entity.energy -= self.config.gather_cost * 0.25
            return ActionResult(False, "no_food", energy_delta=-self.config.gather_cost * 0.25)
        if entity.food >= self.config.inventory_capacity:
            return ActionResult(False, "inventory_full")
        markers = self._tile_markers(entity.pos)
        gathered_from_farm = tile.terrain == TERRAIN_FARM
        tile.food -= 1
        entity.set_food(entity.food + 1)
        entity.energy -= self.config.gather_cost
        entity.stats.gathered += 1
        if gathered_from_farm:
            entity.stats.gathered_farm += 1
        self._reinforce_associations(entity, "food", markers)
        return ActionResult(True, "gathered", energy_delta=-self.config.gather_cost, food_delta=1)

    def _gather_water(self, entity: Entity) -> ActionResult:
        source_pos = self._nearest_water_source(entity.pos)
        if source_pos is None:
            entity.energy -= self.config.gather_water_cost * 0.25
            return ActionResult(False, "no_water_source", energy_delta=-self.config.gather_water_cost * 0.25)
        if entity.water >= self.config.water_capacity:
            return ActionResult(False, "water_inventory_full")
        markers = self._tile_markers(entity.pos)
        source = self.tile(source_pos)
        source.water = max(0, source.water - 1)
        if source.water <= 0:
            self.active_water_sources.discard(source_pos)
            self._refresh_water_access()
        entity.set_water(entity.water + 1)
        entity.energy -= self.config.gather_water_cost
        entity.stats.gathered_water += 1
        self._reinforce_associations(entity, "hydration", markers)
        return ActionResult(True, "gathered_water", energy_delta=-self.config.gather_water_cost, water_delta=1)

    def _drop(self, entity: Entity) -> ActionResult:
        settlement = self._storage_settlement_at(entity.pos)
        if settlement is None:
            entity.energy -= self.config.drop_cost * 0.5
            return ActionResult(False, "not_at_settlement", energy_delta=-self.config.drop_cost * 0.5)
        food_amount = entity.food
        water_amount = entity.water
        if food_amount <= 0 and water_amount <= 0:
            return ActionResult(False, "empty_inventory")
        deposited_water = min(water_amount, self._settlement_water_room(settlement))
        self._record_deposit_need_alignment(entity, settlement, food_amount, deposited_water)
        if food_amount > 0:
            settlement.stored_food += food_amount
            self.stored_food += food_amount
            entity.stats.deposited += food_amount
            settlement.last_food_deposit_tick = self.tick
        if deposited_water > 0:
            settlement.stored_water += deposited_water
            self.stored_water += deposited_water
            entity.stats.deposited_water += deposited_water
            settlement.last_water_deposit_tick = self.tick
        settlement.deposits += food_amount + deposited_water
        if food_amount > 0 or deposited_water > 0:
            settlement.last_visit_tick = self.tick
            settlement.visits += 1
        entity.set_food(0)
        entity.set_water(0)
        entity.energy -= self.config.drop_cost
        self._reinforce_associations(entity, "settlement")
        return ActionResult(
            True,
            "dropped",
            energy_delta=-self.config.drop_cost,
            food_delta=-food_amount,
            water_delta=-water_amount,
            stored_delta=food_amount,
            stored_water_delta=deposited_water,
        )

    def _record_deposit_need_alignment(self, entity: Entity, settlement: Settlement, food_amount: int, water_amount: int) -> None:
        if food_amount <= 0 and water_amount <= 0:
            return
        food_target, water_target = self._settlement_need_targets(settlement)
        food_need = self._need_ratio(settlement.stored_food, food_target)
        water_need = self._need_ratio(settlement.stored_water, water_target)
        entity.stats.needed_deposits += food_amount * food_need + water_amount * water_need
        entity.stats.water_need_deposits += water_amount * water_need
        mismatch_margin = 0.20
        if food_amount > 0 and water_need > food_need + mismatch_margin:
            entity.stats.mismatched_deposits += food_amount * (water_need - food_need)
        if water_amount > 0 and food_need > water_need + mismatch_margin:
            entity.stats.mismatched_deposits += water_amount * (food_need - water_need)

    def _drink(self, entity: Entity) -> ActionResult:
        entity.energy -= self.config.drink_cost
        if entity.water > 0:
            entity.set_water(entity.water - 1)
            entity.hydration = min(self.config.max_hydration, entity.hydration + self.config.water_hydration)
            entity.stats.consumed_water += 1
            self._reinforce_associations(entity, "hydration")
            return ActionResult(True, "drank_inventory", energy_delta=-self.config.drink_cost, water_delta=-1)

        settlement = self._storage_settlement_at(entity.pos)
        if settlement is not None and settlement.stored_water > 0:
            emergency = entity.hydration / self.config.max_hydration <= self.config.settlement_water_emergency_hydration_ratio
            if not emergency:
                return ActionResult(False, "settlement_water_reserved", energy_delta=-self.config.drink_cost)
            settlement.stored_water -= 1
            self.stored_water -= 1
            entity.hydration = min(self.config.max_hydration, entity.hydration + self.config.water_hydration)
            entity.stats.consumed_water += 1
            self._reinforce_associations(entity, "hydration")
            return ActionResult(True, "drank_settlement", energy_delta=-self.config.drink_cost, stored_water_delta=-1)

        return ActionResult(False, "no_water_to_drink", energy_delta=-self.config.drink_cost)

    def _rest(self, entity: Entity) -> ActionResult:
        energy_cap = self._rest_energy_cap(entity)
        if entity.energy >= energy_cap:
            energy_delta = -self.config.rest_cost * 0.25
            entity.energy += energy_delta
            return ActionResult(False, "rest_not_needed", energy_delta=energy_delta)
        entity.energy -= self.config.rest_cost
        if entity.food > 0:
            entity.set_food(entity.food - 1)
            food_energy = self._rest_energy_gain(entity)
            entity.energy = min(energy_cap, entity.energy + food_energy)
            entity.stats.consumed += 1
            self._reinforce_associations(entity, "food")
            return ActionResult(True, "ate_inventory", energy_delta=food_energy - self.config.rest_cost, food_delta=-1)
        settlement = self._storage_settlement_at(entity.pos)
        if settlement is not None and settlement.stored_food > 0:
            emergency = entity.energy / self.config.max_energy <= self.config.settlement_food_emergency_energy_ratio
            if not emergency:
                return ActionResult(False, "settlement_food_reserved", energy_delta=-self.config.rest_cost)
            settlement.stored_food -= 1
            self.stored_food -= 1
            food_energy = self._rest_energy_gain(entity)
            entity.energy = min(energy_cap, entity.energy + food_energy)
            entity.stats.consumed += 1
            self._reinforce_associations(entity, "food")
            return ActionResult(True, "ate_storage", energy_delta=food_energy - self.config.rest_cost, stored_delta=-1)
        return ActionResult(False, "no_food_to_rest", energy_delta=-self.config.rest_cost)

    def _rest_energy_gain(self, entity: Entity) -> float:
        shelter = self._best_shelter(entity.pos)
        if shelter is None:
            multiplier = self.config.unsheltered_rest_multiplier * self._exposed_rest_factor(entity)
        else:
            quality = self._shelter_quality(shelter)
            full_multiplier = self.config.sheltered_rest_multiplier + shelter.level * self.config.settlement_level_rest_bonus
            multiplier = self.config.unsheltered_rest_multiplier + (full_multiplier - self.config.unsheltered_rest_multiplier) * quality
        if entity.hydration <= 0.0:
            multiplier *= self.config.dehydrated_food_energy_multiplier
        return self.config.food_energy * multiplier

    def _settlement_water_capacity(self, settlement: Settlement) -> int:
        return self.config.settlement_water_capacity + settlement.level * self.config.settlement_water_capacity_per_level

    def _settlement_water_room(self, settlement: Settlement) -> int:
        return max(0, self._settlement_water_capacity(settlement) - settlement.stored_water)

    def _update_settlement_need_memory(self, entity: Entity, settlement: Settlement) -> None:
        food_target, water_target = self._settlement_need_targets(settlement)
        food_need = self._need_ratio(settlement.stored_food, food_target)
        water_need = self._need_ratio(settlement.stored_water, water_target)
        entity.memory["settlement_need"] = {
            "food": food_need,
            "water": water_need,
            "tick": self.tick,
            "settlement_id": settlement.settlement_id,
        }
        entity.memory["settlement_need_ttl"] = self.config.settlement_need_memory_ticks

    def _settlement_need_targets(self, settlement: Settlement) -> tuple[int, int]:
        if settlement.level <= 0:
            return (
                self.config.settlement_level1_food_cost + self.config.farm_food_cost,
                self.config.settlement_level1_water_cost + self.config.farm_water_cost,
            )

        farm_capacity = settlement.level * self.config.farms_per_level
        missing_farms = max(0, farm_capacity - self.farm_count(settlement))
        farm_water = max(1, self.farm_count(settlement)) if farm_capacity > 0 else 0
        food_target = self.config.settlement_food_reserve + self.config.reproduction_food_cost + missing_farms * self.config.farm_food_cost
        water_target = (
            self.config.reproduction_water_cost
            + missing_farms * self.config.farm_water_cost
            + farm_water * self.config.farm_irrigation_water_cost
        )
        if settlement.level == 1:
            food_target = max(food_target, self.config.settlement_level2_food_cost + self.config.reproduction_food_cost)
            water_target = max(
                water_target,
                self.config.settlement_level2_water_cost + max(self.config.reproduction_water_cost, self.config.settlement_water_reserve),
            )
        elif settlement.level == 2:
            food_target = max(food_target, self.config.settlement_level3_food_cost + self.config.reproduction_food_cost)
            water_target = max(
                water_target,
                self.config.settlement_level3_water_cost + max(self.config.reproduction_water_cost, self.config.settlement_water_reserve),
            )
        water_target = max(water_target, self.config.settlement_water_reserve)
        return food_target, water_target

    def _need_ratio(self, stock: int, target: int) -> float:
        if target <= 0:
            return 0.0
        return min(1.0, max(0.0, (target - stock) / target))

    def _rest_energy_cap(self, entity: Entity) -> float:
        shelter = self._best_shelter(entity.pos)
        if shelter is None:
            return self.config.max_energy * self.config.unsheltered_rest_energy_cap_ratio * self._exposed_rest_factor(entity)
        quality = self._shelter_quality(shelter)
        return self.config.max_energy * (self.config.unsheltered_rest_energy_cap_ratio + (1.0 - self.config.unsheltered_rest_energy_cap_ratio) * quality)

    def _exposed_rest_factor(self, entity: Entity) -> float:
        streak = int(entity.memory.get("exposure_streak", 0))
        if streak <= 0:
            return 1.0
        if self.config.exposure_ramp_ticks <= 0:
            return self.config.exposed_rest_min_multiplier
        progress = min(streak / self.config.exposure_ramp_ticks, 1.0)
        return 1.0 - progress * (1.0 - self.config.exposed_rest_min_multiplier)

    def _apply_shelter_effects(self, entity: Entity) -> None:
        shelter = self._best_shelter(entity.pos)
        if shelter is not None:
            entity.stats.sheltered_ticks += 1
            quality = self._shelter_quality(shelter)
        else:
            quality = 0.0
        exposure = 1.0 - quality
        if shelter is not None:
            exposure *= self.config.shelter_exposure_multiplier
        if exposure <= 0.0:
            entity.memory["exposure_streak"] = 0
            return
        entity.stats.exposed_ticks += 1
        if entity.age <= self.config.shelter_grace_ticks:
            return
        streak = int(entity.memory.get("exposure_streak", 0)) + 1
        entity.memory["exposure_streak"] = streak
        ramp = self._exposure_multiplier(streak)
        entity.energy -= self.config.exposure_energy_cost * exposure * ramp
        entity.hydration = max(0.0, entity.hydration - self.config.exposure_thirst_cost * exposure * ramp)

    def _exposure_multiplier(self, streak: int) -> float:
        if self.config.exposure_ramp_ticks <= 0:
            return self.config.exposure_max_multiplier
        progress = max(0.0, (streak - 1) / self.config.exposure_ramp_ticks)
        return min(self.config.exposure_max_multiplier, 1.0 + progress * (self.config.exposure_max_multiplier - 1.0))

    def _is_sheltered(self, pos: Position) -> bool:
        return self._shelter_level(pos) is not None

    def _found_settlement(self, entity: Entity) -> ActionResult:
        if len(self.settlements) >= self.config.max_settlements:
            return ActionResult(False, "max_settlements")
        if entity.age < self.config.found_settlement_min_age:
            entity.energy -= self.config.found_settlement_cost * 0.2
            return ActionResult(False, "too_young_to_found", energy_delta=-self.config.found_settlement_cost * 0.2)
        if entity.energy < self.config.found_settlement_min_energy:
            entity.energy -= self.config.found_settlement_cost * 0.2
            return ActionResult(False, "too_weak_to_found", energy_delta=-self.config.found_settlement_cost * 0.2)
        if entity.food < self.config.found_settlement_food_cost or entity.water < self.config.found_settlement_water_cost:
            entity.energy -= self.config.found_settlement_cost * 0.2
            return ActionResult(False, "missing_settlement_supplies", energy_delta=-self.config.found_settlement_cost * 0.2)
        if not self._valid_settlement_site(entity.pos):
            entity.energy -= self.config.found_settlement_cost * 0.2
            return ActionResult(False, "invalid_settlement_site", energy_delta=-self.config.found_settlement_cost * 0.2)
        entity.set_food(entity.food - self.config.found_settlement_food_cost)
        entity.set_water(entity.water - self.config.found_settlement_water_cost)
        settlement = self.create_settlement(entity.pos)
        settlement.last_entry_tick = self.tick
        settlement.stored_food = self.config.found_settlement_food_cost
        settlement.stored_water = self.config.found_settlement_water_cost
        settlement.last_food_deposit_tick = self.tick
        settlement.last_water_deposit_tick = self.tick
        self.stored_food += settlement.stored_food
        self.stored_water += settlement.stored_water
        entity.energy -= self.config.found_settlement_cost
        entity.stats.settlements_founded += 1
        self._reinforce_associations(entity, "settlement")
        return ActionResult(
            True,
            "founded_settlement",
            energy_delta=-self.config.found_settlement_cost,
            food_delta=-self.config.found_settlement_food_cost,
            water_delta=-self.config.found_settlement_water_cost,
        )

    def _signal(self, entity: Entity, channel: int | None = None) -> ActionResult:
        entity.energy -= self.config.signal_cost
        signal_channel = (channel or 0) % max(1, self.config.signal_channel_count)
        tile = self.tile(entity.pos)
        tile.signal = self.config.signal_ttl
        tile.signal_channel = signal_channel
        tile.signal_sender_id = entity.entity_id
        self.active_signals.add(entity.pos)
        entity.stats.signals += 1
        entity.stats.signal_channels[signal_channel] = entity.stats.signal_channels.get(signal_channel, 0) + 1
        entity.memory["last_signal_age"] = entity.age
        return ActionResult(True, "signaled", energy_delta=-self.config.signal_cost)

    def _reinforce_associations(self, entity: Entity, outcome: str, markers: list[int] | None = None) -> None:
        markers = markers if markers is not None else self._tile_markers(entity.pos)
        for marker_id in markers:
            self._update_association(entity, "marker_model", marker_id, outcome)
            entity.stats.marker_successes += 1

        followed_marker = entity.memory.get("last_followed_marker")
        if isinstance(followed_marker, dict) and self.tick - int(followed_marker.get("tick", -9999)) <= self.config.learning_credit_ticks:
            self._update_association(entity, "marker_model", int(followed_marker.get("marker", 0)), outcome)

        followed_signal = entity.memory.get("last_followed_signal")
        if isinstance(followed_signal, dict):
            if self.tick - int(followed_signal.get("tick", -9999)) <= self.config.learning_credit_ticks:
                channel = int(followed_signal.get("channel", 0))
                self._update_association(entity, "signal_model", channel, outcome)
                if not bool(followed_signal.get("credited")):
                    entity.stats.signal_successes += 1
                    if outcome == "hydration":
                        entity.stats.water_signal_successes += 1
                    self._credit_signal_sender(entity, followed_signal, outcome)
            entity.memory.pop("last_followed_signal", None)

        entity.memory["last_success"] = {"outcome": outcome, "tick": self.tick}
        entity.memory["recent_success_ttl"] = min(30, self.config.learning_credit_ticks)

    def _update_association(self, entity: Entity, model_name: str, key: int, outcome: str) -> None:
        model = entity.memory.setdefault(model_name, {})
        values = model.setdefault(key, {"food": 0.0, "hydration": 0.0, "settlement": 0.0, "confidence": 0.0})
        rate = self.config.association_learning_rate
        values[outcome] = min(1.0, float(values.get(outcome, 0.0)) + rate)
        values["confidence"] = min(1.0, float(values.get("confidence", 0.0)) + rate * 0.5)

    def _signal_sender_id(self, pos: Position) -> int | None:
        if not self.in_bounds(pos):
            return None
        tile = self.tile(pos)
        return tile.signal_sender_id if tile.signal > 0 else None

    def _credit_signal_context(self, entity: Entity, followed_signal: dict, target: Position | None) -> None:
        if target is None or self._distance(entity.pos, target) > 1:
            return
        outcome = self._signal_context_outcome(entity.pos, target)
        if outcome is None:
            return
        channel = int(followed_signal.get("channel", 0))
        self._update_association(entity, "signal_model", channel, outcome)
        entity.stats.signal_successes += 1
        if outcome == "hydration":
            entity.stats.water_signal_successes += 1
        followed_signal["credited"] = True
        self._credit_signal_sender(entity, followed_signal, outcome)

    def _signal_context_outcome(self, pos: Position, target: Position) -> str | None:
        positions = [pos]
        if target != pos and self.in_bounds(target):
            positions.append(target)
        for candidate in positions:
            tile = self.tile(candidate)
            if tile.storage:
                return "settlement"
            if tile.food > 0 or tile.terrain == TERRAIN_FARM:
                return "food"
        if self._near_water(pos) or (self.in_bounds(target) and self._has_water_access(target)):
            return "hydration"
        return None

    def _credit_signal_sender(self, follower: Entity, followed_signal: dict, outcome: str) -> None:
        sender_id = followed_signal.get("sender_id")
        if not isinstance(sender_id, int) or sender_id == follower.entity_id:
            return
        sender = self._active_entities.get(sender_id)
        if sender is None:
            return
        sender.stats.signal_teaches += 1
        if outcome == "hydration":
            sender.stats.water_signal_teaches += 1
        sender.memory["recent_signal_teach_ttl"] = min(30, self.config.learning_credit_ticks)
        self._update_association(sender, "signal_model", int(followed_signal.get("channel", 0)), outcome)

    def _update_settlement_presence(self, entity: Entity) -> None:
        settlement = self._best_shelter(entity.pos) or self._storage_settlement_at(entity.pos)
        if settlement is None:
            entity.memory.pop("settlement_presence_id", None)
            return
        if entity.memory.get("settlement_presence_id") == settlement.settlement_id:
            return
        entity.memory["settlement_presence_id"] = settlement.settlement_id
        entity.memory["last_settlement_entry_tick"] = self.tick
        settlement.last_entry_tick = self.tick
        settlement.last_visit_tick = self.tick
        settlement.visits += 1

    def _apply_settlement_stay_pressure(self, entity: Entity, settlement: Settlement | None) -> None:
        if settlement is None:
            entity.memory.pop("settlement_stay_streak", None)
            return
        streak = int(entity.memory.get("settlement_stay_streak", 0)) + 1
        entity.memory["settlement_stay_streak"] = streak
        grace = self.config.settlement_stay_grace_ticks
        if streak <= grace:
            return
        if grace <= 0:
            multiplier = self.config.settlement_stay_max_multiplier
        else:
            progress = min((streak - grace) / grace, 1.0)
            multiplier = 1.0 + progress * (self.config.settlement_stay_max_multiplier - 1.0)
        entity.energy -= self.config.settlement_stay_energy_cost * multiplier

    def _develop_settlements(self) -> None:
        for settlement in list(self.settlements):
            if settlement not in self.settlements:
                continue
            self._apply_settlement_upkeep(settlement)
            if settlement not in self.settlements:
                continue
            self._maybe_upgrade_settlement(settlement)
            self._maintain_farms(settlement)
            self._maybe_create_farm(settlement)

    def _apply_settlement_upkeep(self, settlement: Settlement) -> None:
        if self.config.settlement_upkeep_ticks <= 0:
            return
        if self.tick - settlement.last_upkeep_tick < self.config.settlement_upkeep_ticks:
            return
        previous_upkeep_tick = settlement.last_upkeep_tick
        settlement.last_upkeep_tick = self.tick
        neglected = self.tick - settlement.last_visit_tick > self.config.settlement_visit_grace_ticks
        food_cost = self.config.settlement_upkeep_food + settlement.level * self.config.settlement_upkeep_food_per_level
        water_cost = self.config.settlement_upkeep_water + settlement.level * self.config.settlement_upkeep_water_per_level
        food_short = settlement.stored_food < food_cost
        water_short = settlement.stored_water < water_cost
        recent_food_deposit = settlement.last_food_deposit_tick > previous_upkeep_tick
        recent_water_deposit = settlement.last_water_deposit_tick > previous_upkeep_tick
        active_supply = (not food_short or recent_food_deposit) and (not water_short or recent_water_deposit)
        if neglected or not active_supply:
            self._degrade_settlement(settlement)
            return
        self._consume_settlement_stock(settlement, min(settlement.stored_food, food_cost), min(settlement.stored_water, water_cost))

    def _degrade_settlement(self, settlement: Settlement) -> None:
        if settlement.level <= 0:
            self._remove_settlement(settlement)
            return
        settlement.level -= 1
        self.settlement_degrades += 1
        self._remove_excess_farms(settlement)

    def _remove_settlement(self, settlement: Settlement) -> None:
        if settlement not in self.settlements:
            return
        self.stored_food -= settlement.stored_food
        self.stored_water -= settlement.stored_water
        self.settlements.remove(settlement)
        self.settlements_abandoned += 1
        tile = self.tile(settlement.pos)
        tile.storage = False
        tile.settlement_id = None
        tile.terrain = TERRAIN_GRASS
        for row in self.grid:
            for farm_tile in row:
                if farm_tile.farm_owner_id == settlement.settlement_id:
                    farm_tile.terrain = TERRAIN_GRASS
                    farm_tile.farm_owner_id = None

    def _remove_excess_farms(self, settlement: Settlement) -> None:
        max_farms = settlement.level * self.config.farms_per_level
        farms: list[Tile] = []
        for row in self.grid:
            for tile in row:
                if tile.farm_owner_id == settlement.settlement_id:
                    farms.append(tile)
        while len(farms) > max_farms:
            tile = farms.pop()
            tile.terrain = TERRAIN_GRASS
            tile.farm_owner_id = None

    def _maybe_upgrade_settlement(self, settlement: Settlement) -> None:
        if settlement.level == 0:
            if settlement.stored_food < self.config.settlement_level1_food_cost:
                return
            if settlement.stored_water < self.config.settlement_level1_water_cost:
                return
            self._consume_settlement_stock(
                settlement,
                self.config.settlement_level1_food_cost,
                self.config.settlement_level1_water_cost,
            )
            settlement.level = 1
        if settlement.level == 1:
            if settlement.births < self.config.settlement_level2_births:
                return
            if settlement.stored_food < self.config.settlement_level2_food_cost:
                return
            if settlement.stored_water < self.config.settlement_level2_water_cost:
                return
            if settlement.stored_water - self.config.settlement_level2_water_cost < self._settlement_water_reserve(settlement):
                return
            self._consume_settlement_stock(
                settlement,
                self.config.settlement_level2_food_cost,
                self.config.settlement_level2_water_cost,
            )
            settlement.level = 2
        if settlement.level == 2:
            if settlement.births < self.config.settlement_level3_births:
                return
            if settlement.stored_food < self.config.settlement_level3_food_cost:
                return
            if settlement.stored_water < self.config.settlement_level3_water_cost:
                return
            if settlement.stored_water - self.config.settlement_level3_water_cost < self._settlement_water_reserve(settlement):
                return
            self._consume_settlement_stock(
                settlement,
                self.config.settlement_level3_food_cost,
                self.config.settlement_level3_water_cost,
            )
            settlement.level = 3

    def _maintain_farms(self, settlement: Settlement) -> None:
        if self.config.farm_maintenance_ticks <= 0:
            return
        if self.tick - settlement.last_farm_water_tick < self.config.farm_maintenance_ticks:
            return
        settlement.last_farm_water_tick = self.tick
        farms = self.farm_count(settlement)
        if farms <= 0 or settlement.stored_water <= 0:
            return
        available_water = self._settlement_water_above_reserve(settlement)
        if available_water <= 0:
            return
        water_cost = max(1, farms)
        spent = min(available_water, water_cost)
        settlement.stored_water -= spent
        self.stored_water -= spent

    def _maybe_create_farm(self, settlement: Settlement) -> None:
        if settlement.level <= 0:
            return
        if self.farm_count(settlement) >= settlement.level * self.config.farms_per_level:
            return
        if settlement.stored_food - self.config.farm_food_cost < self.config.reproduction_food_cost:
            return
        if settlement.stored_water - self.config.farm_water_cost < max(self.config.reproduction_water_cost, self._settlement_water_reserve(settlement)):
            return
        pos = self._find_farm_site(settlement)
        if pos is None:
            return
        self._consume_settlement_stock(settlement, self.config.farm_food_cost, self.config.farm_water_cost)
        tile = self.tile(pos)
        tile.terrain = TERRAIN_FARM
        tile.farm_owner_id = settlement.settlement_id
        tile.food = 0

    def _find_farm_site(self, settlement: Settlement) -> Position | None:
        candidates: list[Position] = []
        radius = self.config.settlement_food_radius
        sx, sy = settlement.pos
        for y in range(max(0, sy - radius), min(self.height, sy + radius + 1)):
            for x in range(max(0, sx - radius), min(self.width, sx + radius + 1)):
                pos = (x, y)
                if self._distance(pos, settlement.pos) > radius:
                    continue
                tile = self.tile(pos)
                if tile.terrain != TERRAIN_GRASS or tile.storage or tile.farm_owner_id is not None:
                    continue
                candidates.append(pos)
        return self.rng.choice(candidates) if candidates else None

    def _consume_settlement_stock(self, settlement: Settlement, food: int, water: int) -> None:
        settlement.stored_food -= food
        settlement.stored_water -= water
        self.stored_food -= food
        self.stored_water -= water

    def _settlement_water_reserve(self, settlement: Settlement) -> int:
        return self.config.settlement_water_reserve

    def _settlement_water_above_reserve(self, settlement: Settlement) -> int:
        return max(0, settlement.stored_water - self._settlement_water_reserve(settlement))

    def _regenerate_food(self) -> None:
        rows_per_tick = max(1, min(self.height, self.config.food_regen_rows_per_tick))
        chance_scale = self.height / rows_per_tick
        row_indices = range(self.height) if rows_per_tick == self.height else self.rng.sample(range(self.height), rows_per_tick)
        for y in row_indices:
            row = self.grid[y]
            for x, tile in enumerate(row):
                food_cap = self.config.max_food_per_tile + (2 if tile.terrain == TERRAIN_FARM else 0)
                if not tile.walkable or tile.storage or tile.food >= food_cap:
                    continue
                if tile.terrain == TERRAIN_FARM:
                    self._regenerate_farm(tile, chance_scale)
                    continue
                terrain_multiplier = 2.0 if tile.terrain == TERRAIN_FOREST else 0.6
                water_multiplier = 1.8 if self._near_water((x, y), radius=2) else 1.0
                settlement_multiplier = (
                    self.config.settlement_food_regen_multiplier
                    if self._near_settlement((x, y), self.config.settlement_food_radius)
                    else 1.0
                )
                chance = (
                    self.config.food_regen_chance
                    * chance_scale
                    * self._wild_food_multiplier()
                    * terrain_multiplier
                    * water_multiplier
                    * settlement_multiplier
                )
                if self.rng.random() < chance:
                    tile.food += 1

    def _regenerate_water(self) -> None:
        if self.config.water_regen_chance <= 0.0:
            return
        changed_access = self._prune_water_sources()
        for component in self._water_components():
            component_size = len(component)
            for pos in component:
                tile = self.tile(pos)
                if tile.water >= tile.water_capacity:
                    continue
                if component_size <= 1:
                    multiplier = self._isolated_water_regen_multiplier(tile)
                else:
                    multiplier = self._connected_water_regen_multiplier(pos, component_size)
                changed_access = self._regenerate_water_tile(pos, tile, self.config.water_regen_chance * multiplier) or changed_access
        if changed_access:
            self._refresh_water_access()

    def _regenerate_water_tile(self, pos: Position, tile: Tile, chance: float) -> bool:
        if tile.water_capacity <= 0 or chance <= 0.0:
            return False
        units = int(chance)
        if self.rng.random() < chance - units:
            units += 1
        if units <= 0:
            return False
        was_empty = tile.water <= 0
        tile.water = min(tile.water_capacity, tile.water + units)
        if was_empty and tile.water > 0:
            self.active_water_sources.add(pos)
            return True
        return False

    def _prune_water_sources(self) -> bool:
        changed_access = False
        for pos in list(self.water_sources):
            if not self.in_bounds(pos) or self.tile(pos).terrain != TERRAIN_WATER:
                self.water_sources.discard(pos)
                self.active_water_sources.discard(pos)
                changed_access = True
        return changed_access

    def _water_components(self) -> list[list[Position]]:
        remaining = {
            pos
            for pos in self.water_sources
            if self.in_bounds(pos) and self.tile(pos).terrain == TERRAIN_WATER
        }
        components: list[list[Position]] = []
        while remaining:
            start = remaining.pop()
            component = [start]
            stack = [start]
            while stack:
                pos = stack.pop()
                for neighbor in self._water_neighbors(pos):
                    if neighbor not in remaining:
                        continue
                    remaining.remove(neighbor)
                    stack.append(neighbor)
                    component.append(neighbor)
            components.append(component)
        return components

    def _water_neighbors(self, pos: Position) -> list[Position]:
        x, y = pos
        neighbors: list[Position] = []
        for other in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if self.in_bounds(other) and self.tile(other).terrain == TERRAIN_WATER:
                neighbors.append(other)
        return neighbors

    def _water_component_size(self, pos: Position) -> int:
        if not self.in_bounds(pos) or self.tile(pos).terrain != TERRAIN_WATER:
            return 0
        visited = {pos}
        stack = [pos]
        while stack:
            current = stack.pop()
            for neighbor in self._water_neighbors(current):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                stack.append(neighbor)
        return len(visited)

    def _isolated_water_regen_multiplier(self, tile: Tile) -> float:
        if not self.config.shallow_water_regen and tile.water_capacity <= self.config.shallow_water_capacity:
            return 0.0
        return max(0.0, self.config.isolated_water_regen_multiplier)

    def _connected_water_regen_multiplier(self, pos: Position, component_size: int) -> float:
        connected_neighbors = self._connected_water_neighbors(pos)
        shore_edges = max(0, 4 - connected_neighbors)
        bonus = max(0.0, self.config.connected_water_regen_neighbor_bonus)
        reservoir_bonus = min(3.0, (max(0, component_size - 1) ** 0.5) * bonus)
        shore_bonus = shore_edges * bonus * 1.2
        neighbor_bonus = connected_neighbors * bonus * 0.2
        return 1.0 + reservoir_bonus + shore_bonus + neighbor_bonus

    def _water_regen_multiplier(self, pos: Position, tile: Tile) -> float:
        component_size = self._water_component_size(pos)
        if component_size <= 1:
            return self._isolated_water_regen_multiplier(tile)
        return self._connected_water_regen_multiplier(pos, component_size)

    def _connected_water_neighbors(self, pos: Position) -> int:
        return len(self._water_neighbors(pos))

    def _regenerate_farm(self, tile: Tile, chance_scale: float = 1.0) -> None:
        settlement = self._settlement_by_id(tile.farm_owner_id)
        if settlement is None:
            return
        chance = self._farm_regen_chance(tile) * chance_scale
        if self.rng.random() >= chance:
            return
        tile.food += 1

    def _farm_regen_chance(self, tile: Tile) -> float:
        settlement = self._settlement_by_id(tile.farm_owner_id)
        if settlement is None:
            return 0.0
        water_multiplier = 1.0 if settlement.stored_water > self._settlement_water_reserve(settlement) else 0.15
        level_multiplier = 1.0 + settlement.level * 0.25
        return self.config.food_regen_chance * self.config.farm_food_regen_multiplier * water_multiplier * level_multiplier

    def _wild_food_multiplier(self) -> float:
        if self.config.round_ticks <= 0:
            return 1.0
        progress = min(max(self.tick / self.config.round_ticks, 0.0), 1.0)
        return max(self.config.wild_food_min_multiplier, 1.0 - progress * (1.0 - self.config.wild_food_min_multiplier))

    def _decay_signals(self) -> None:
        for pos in list(self.active_signals):
            tile = self.tile(pos)
            if tile.signal <= 0:
                self.active_signals.discard(pos)
                continue
            tile.signal -= 1
            if tile.signal == 0:
                tile.signal_channel = None
                tile.signal_sender_id = None
                self.active_signals.discard(pos)

    def _kill(self, entity: Entity) -> None:
        if entity.alive:
            entity.alive = False
            entity.energy = 0.0
            self.deaths += 1
