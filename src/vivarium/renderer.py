from __future__ import annotations

from pathlib import Path

from .archive_analysis import format_archive_analysis
from .config import PlayerPolicy, SimulationConfig
from .feedback import (
    DEFAULT_ROUND_RATING,
    LIVE_CONTROLS,
    LiveControlProfile,
    RoundRatingLog,
    apply_live_controls,
    normalize_round_rating,
)
from .simulation import Simulation
from .world import TERRAIN_FARM, TERRAIN_FOREST, TERRAIN_GRASS, TERRAIN_WATER, Tile


TILE_COLORS = {
    TERRAIN_GRASS: (45, 82, 48),
    TERRAIN_FOREST: (32, 105, 45),
    TERRAIN_FARM: (86, 116, 42),
    TERRAIN_WATER: (32, 62, 92),
}
SIGNAL_COLORS = [
    (150, 80, 185),
    (215, 95, 120),
    (230, 170, 70),
    (105, 190, 145),
    (90, 165, 230),
    (195, 120, 220),
]

ROUND_RATING_TIMEOUT_MS = 5000
BASE_SIM_TICKS_PER_SECOND = 16.0
MAX_SIM_STEPS_PER_FRAME = 96
AGENT_SMOOTHING_HALF_LIFE_MS = 35.0
AGENT_SMOOTHING_SNAP_DISTANCE = 3.0
RESOURCE_SMOOTHING_HALF_LIFE_MS = 900.0
FOOD_DEPLETION_SMOOTHING_HALF_LIFE_MS = 90.0


def run_pygame(
    simulation: Simulation,
    base_config: SimulationConfig | None = None,
    base_policy: PlayerPolicy | None = None,
    controls: LiveControlProfile | None = None,
    control_path: Path | None = None,
    rating_log: RoundRatingLog | None = None,
    round_analysis: bool = False,
    analysis_top: int = 3,
) -> None:
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit("pygame-ce is not installed. Run: python -m pip install -e .") from exc

    pygame.init()
    tile_size = max(6, min(14, 960 // simulation.config.width, 720 // simulation.config.height))
    sidebar_width = 300
    width = simulation.config.width * tile_size + sidebar_width
    height = simulation.config.height * tile_size
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Vivarium")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 22)
    small_font = pygame.font.Font(None, 18)

    paused = False
    speed = 1
    running = True
    unlimited_ticks = False
    round_rating_active = False
    selected_control = 0
    rating_deadline_ms = 0
    rating_value = DEFAULT_ROUND_RATING
    controls = controls or LiveControlProfile.neutral()
    control_values = dict(controls.values)
    tick_budget = 0.0
    last_frame_ms = 1000.0 / 60.0
    draw_positions: dict[int, tuple[float, float]] = {}
    tile_resource_levels: dict[tuple[int, int], float] = {}
    unlimited_button_rect = pygame.Rect(0, 0, 0, 0)

    def apply_controls(save: bool = False) -> None:
        nonlocal controls
        controls.values = dict(control_values)
        if save and control_path is not None:
            controls.save(control_path)
        if base_config is None or base_policy is None:
            return
        config, policy = apply_live_controls(base_config, base_policy, controls)
        simulation.reconfigure(config, policy)

    def finish_round() -> None:
        nonlocal round_rating_active, paused, rating_value, rating_deadline_ms
        metrics = simulation.finalize_round()
        if round_analysis and simulation.archive is not None:
            print(format_archive_analysis(simulation.archive.path, latest_round=metrics.round_index, top_n=analysis_top))
        rating_value = DEFAULT_ROUND_RATING
        round_rating_active = True
        rating_deadline_ms = pygame.time.get_ticks() + ROUND_RATING_TIMEOUT_MS
        paused = True

    def submit_round_rating(source: str) -> None:
        nonlocal round_rating_active, paused, tick_budget
        metrics = simulation.pending_metrics or (simulation.history[-1] if simulation.history else None)
        rating = normalize_round_rating(rating_value)
        if metrics is not None:
            simulation.record_round_rating(metrics.round_index, rating)
            if rating_log is not None:
                rating_log.write(metrics.round_index, rating, simulation.policy.name, metrics=metrics, controls=controls, source=source)
        simulation.advance_round()
        round_rating_active = False
        paused = False
        tick_budget = 0.0
        draw_positions.clear()
        tile_resource_levels.clear()

    def toggle_unlimited_ticks() -> None:
        nonlocal unlimited_ticks, paused, tick_budget
        if not unlimited_ticks:
            unlimited_ticks = True
            return
        unlimited_ticks = False
        simulation.discard_round()
        paused = False
        tick_budget = 0.0
        draw_positions.clear()
        tile_resource_levels.clear()

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and not round_rating_active:
                if unlimited_button_rect.collidepoint(event.pos):
                    toggle_unlimited_ticks()
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif round_rating_active:
                    rating_deadline_ms = pygame.time.get_ticks() + ROUND_RATING_TIMEOUT_MS
                    if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        submit_round_rating("player")
                    elif event.key in (pygame.K_LEFT, pygame.K_a, pygame.K_DOWN, pygame.K_s):
                        rating_value = max(0.0, rating_value - 1.0)
                    elif event.key in (pygame.K_RIGHT, pygame.K_d, pygame.K_UP, pygame.K_w):
                        rating_value = min(10.0, rating_value + 1.0)
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_UP, pygame.K_w):
                    selected_control = (selected_control - 1) % len(LIVE_CONTROLS)
                elif event.key in (pygame.K_DOWN, pygame.K_s, pygame.K_TAB):
                    selected_control = (selected_control + 1) % len(LIVE_CONTROLS)
                elif event.key in (pygame.K_LEFT, pygame.K_a):
                    key = LIVE_CONTROLS[selected_control].key
                    control_values[key] = max(0.0, control_values.get(key, 0.5) - 0.05)
                    apply_controls(save=True)
                elif event.key in (pygame.K_RIGHT, pygame.K_d):
                    key = LIVE_CONTROLS[selected_control].key
                    control_values[key] = min(1.0, control_values.get(key, 0.5) + 0.05)
                    apply_controls(save=True)
                elif pygame.K_1 <= event.key <= pygame.K_5:
                    selected_control = event.key - pygame.K_1
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                    speed = min(speed * 2, 64)
                elif event.key in (pygame.K_MINUS, pygame.K_UNDERSCORE):
                    speed = max(speed // 2, 1)
                elif event.key == pygame.K_u:
                    toggle_unlimited_ticks()
                elif event.key == pygame.K_n:
                    finish_round()
                elif event.key == pygame.K_r:
                    simulation.restart()
                    draw_positions.clear()
                    tile_resource_levels.clear()

        if round_rating_active and pygame.time.get_ticks() >= rating_deadline_ms:
            submit_round_rating("default")

        if not paused and not round_rating_active:
            tick_budget += (last_frame_ms / 1000.0) * BASE_SIM_TICKS_PER_SECOND * speed
            steps = min(int(tick_budget), MAX_SIM_STEPS_PER_FRAME)
            tick_budget -= steps
            for _ in range(steps):
                if (not unlimited_ticks and simulation.world.tick >= simulation.config.round_ticks) or not any(entity.alive for entity in simulation.entities):
                    tick_budget = 0.0
                    finish_round()
                    break
                simulation.step()
        else:
            tick_budget = 0.0

        unlimited_button_rect = _draw(
            screen,
            simulation,
            tile_size,
            sidebar_width,
            font,
            small_font,
            paused,
            speed,
            control_values,
            selected_control,
            draw_positions,
            tile_resource_levels,
            last_frame_ms,
            unlimited_ticks,
        )
        if round_rating_active:
            seconds_remaining = max(0.0, (rating_deadline_ms - pygame.time.get_ticks()) / 1000.0)
            _draw_round_rating_overlay(screen, simulation, font, small_font, rating_value, seconds_remaining)
        pygame.display.flip()
        last_frame_ms = float(clock.tick(60))

    pygame.quit()


def _draw(
    screen,
    simulation: Simulation,
    tile_size: int,
    sidebar_width: int,
    font,
    small_font,
    paused: bool,
    speed: int,
    control_values: dict[str, float],
    selected_control: int,
    draw_positions: dict[int, tuple[float, float]],
    tile_resource_levels: dict[tuple[int, int], float],
    frame_ms: float,
    unlimited_ticks: bool,
):
    import pygame

    world = simulation.world
    reservoirs = world.water_reservoirs()
    screen.fill((12, 16, 18))
    for y, row in enumerate(world.grid):
        for x, tile in enumerate(row):
            reservoir = reservoirs.get((x, y))
            resource_key = reservoir[0] if reservoir is not None else (x, y)
            resource_target = reservoir[1] if reservoir is not None else _tile_resource_target(tile, simulation.config.max_food_per_tile)
            resource_level = _smoothed_resource_level(
                resource_key,
                resource_target,
                tile_resource_levels,
                frame_ms,
                speed,
                fall_half_life_ms=(RESOURCE_SMOOTHING_HALF_LIFE_MS if tile.terrain == TERRAIN_WATER else FOOD_DEPLETION_SMOOTHING_HALF_LIFE_MS),
            )
            color = _tile_color(tile, simulation.config.signal_ttl, resource_level, simulation.config.max_food_per_tile)
            rect = pygame.Rect(x * tile_size, y * tile_size, tile_size, tile_size)
            pygame.draw.rect(screen, color, rect)

    _draw_farm_overlays(screen, simulation, tile_size)
    _draw_settlement_footprints(screen, simulation, tile_size)

    alive_ids = {entity.entity_id for entity in simulation.entities if entity.alive}
    for entity_id in list(draw_positions):
        if entity_id not in alive_ids:
            del draw_positions[entity_id]

    for entity in simulation.entities:
        if not entity.alive:
            continue
        energy_ratio = max(0.0, min(entity.energy / simulation.config.max_energy, 1.0))
        hydration_ratio = max(0.0, min(entity.hydration / simulation.config.max_hydration, 1.0))
        color = (235, int(95 + 130 * energy_ratio), int(65 + 110 * hydration_ratio))
        center = _smoothed_agent_center(entity, draw_positions, frame_ms, speed, tile_size)
        radius = max(2, tile_size // 3)
        pygame.draw.circle(screen, color, center, radius)
        if entity.food > 0:
            pygame.draw.circle(screen, (255, 236, 130), center, max(1, radius // 2))
        if entity.water > 0:
            pygame.draw.circle(screen, (90, 190, 255), (center[0] + radius, center[1]), max(1, radius // 2))

    sidebar_x = world.width * tile_size
    pygame.draw.rect(screen, (20, 24, 27), pygame.Rect(sidebar_x, 0, sidebar_width, world.height * tile_size))
    return _draw_sidebar(
        screen,
        simulation,
        sidebar_x + 16,
        sidebar_width - 32,
        font,
        small_font,
        paused,
        speed,
        control_values,
        selected_control,
        unlimited_ticks,
    )


def _smoothed_agent_center(
    entity,
    draw_positions: dict[int, tuple[float, float]],
    frame_ms: float,
    speed: int,
    tile_size: int,
) -> tuple[int, int]:
    target = (float(entity.x), float(entity.y))
    previous = draw_positions.get(entity.entity_id)
    if previous is None:
        draw_positions[entity.entity_id] = target
        previous = target

    dx = target[0] - previous[0]
    dy = target[1] - previous[1]
    distance = abs(dx) + abs(dy)
    if distance > AGENT_SMOOTHING_SNAP_DISTANCE:
        current = target
    else:
        half_life = max(14.0, AGENT_SMOOTHING_HALF_LIFE_MS / max(1.0, speed**0.35))
        blend = min(1.0, 1.0 - 0.5 ** (max(frame_ms, 0.0) / half_life))
        current = (previous[0] + dx * blend, previous[1] + dy * blend)

    draw_positions[entity.entity_id] = current
    return (int(current[0] * tile_size + tile_size // 2), int(current[1] * tile_size + tile_size // 2))


def _tile_color(tile: Tile, signal_ttl: int = 80, resource_level: float | None = None, max_food_per_tile: int = 3) -> tuple[int, int, int]:
    if tile.storage:
        return (151, 104, 47)
    if resource_level is None:
        resource_level = _tile_resource_target(tile, max_food_per_tile)
    if tile.signal > 0:
        signal_color = SIGNAL_COLORS[(tile.signal_channel or 0) % len(SIGNAL_COLORS)]
        alpha = min(max(tile.signal / max(1, signal_ttl), 0.0), 1.0)
        return _blend_color(_base_tile_color(tile, resource_level, max_food_per_tile), signal_color, alpha)
    return _base_tile_color(tile, resource_level, max_food_per_tile)


def _tile_resource_target(tile: Tile, max_food_per_tile: int = 3) -> float:
    if tile.storage:
        return 0.0
    if tile.terrain == TERRAIN_WATER and tile.water_capacity > 0:
        return max(0.0, min(tile.water / tile.water_capacity, 1.0))
    food_cap = max(1, max_food_per_tile + (2 if tile.terrain == TERRAIN_FARM else 0))
    return max(0.0, min(tile.food / food_cap, 1.0))


def _smoothed_resource_level(
    key: tuple[int, int],
    target: float,
    resource_levels: dict[tuple[int, int], float],
    frame_ms: float,
    speed: int,
    fall_half_life_ms: float | None = None,
) -> float:
    target = max(0.0, min(target, 1.0))
    previous = resource_levels.get(key)
    if previous is None:
        resource_levels[key] = target
        return target
    half_life = fall_half_life_ms if target < previous and fall_half_life_ms is not None else RESOURCE_SMOOTHING_HALF_LIFE_MS
    blend = min(1.0, 1.0 - 0.5 ** (max(frame_ms, 0.0) / half_life))
    current = previous + (target - previous) * blend
    if target <= 0.0 and current < 0.005:
        resource_levels[key] = 0.0
        return 0.0
    resource_levels[key] = current
    return current


def _base_tile_color(tile: Tile, resource_level: float | None = None, max_food_per_tile: int = 3) -> tuple[int, int, int]:
    if resource_level is None:
        resource_level = _tile_resource_target(tile, max_food_per_tile)
    resource_level = max(0.0, min(resource_level, 1.0))
    if tile.terrain == TERRAIN_WATER and tile.water_capacity > 0:
        return _blend_color((42, 47, 50), (45, 94, 138), resource_level)
    base = TILE_COLORS.get(tile.terrain, (40, 40, 40))
    if tile.walkable:
        lush = (98, 176, 66) if tile.terrain != TERRAIN_FARM else (145, 178, 70)
        return _blend_color(base, lush, resource_level * 0.9)
    return base


def _blend_color(background: tuple[int, int, int], foreground: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    return tuple(int(background[index] * (1.0 - alpha) + foreground[index] * alpha) for index in range(3))


def _draw_settlement_footprints(screen, simulation: Simulation, tile_size: int) -> None:
    import pygame

    overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    for settlement in simulation.world.settlements:
        radius = max(0, settlement.level)
        alpha = 48 + settlement.level * 28
        fill = (194, 139, 62, min(alpha, 122))
        outline = (255, 219, 116, min(alpha + 70, 190))
        sx, sy = settlement.pos
        for y in range(sy - radius, sy + radius + 1):
            for x in range(sx - radius, sx + radius + 1):
                pos = (x, y)
                distance = abs(sx - x) + abs(sy - y)
                if not simulation.world.in_bounds(pos) or distance > radius:
                    continue
                if not simulation.world.tile(pos).walkable:
                    continue
                rect = pygame.Rect(x * tile_size, y * tile_size, tile_size, tile_size)
                pygame.draw.rect(overlay, fill, rect)
                if distance == radius:
                    pygame.draw.rect(overlay, outline, rect, width=max(1, tile_size // 7))

        core_rect = pygame.Rect(sx * tile_size, sy * tile_size, tile_size, tile_size)
        pygame.draw.rect(overlay, (221, 151, 67, 170), core_rect)
        pygame.draw.rect(overlay, (255, 234, 154, 235), core_rect, width=max(2, tile_size // 5))
        if settlement.level >= 2:
            inner = core_rect.inflate(-max(2, tile_size // 3), -max(2, tile_size // 3))
            if inner.width > 1 and inner.height > 1:
                pygame.draw.rect(overlay, (255, 249, 198, 230), inner, width=1)
    screen.blit(overlay, (0, 0))


def _draw_farm_overlays(screen, simulation: Simulation, tile_size: int) -> None:
    import pygame

    overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    border_width = max(1, tile_size // 7)
    for y, row in enumerate(simulation.world.grid):
        for x, tile in enumerate(row):
            if tile.terrain != TERRAIN_FARM:
                continue
            rect = pygame.Rect(x * tile_size, y * tile_size, tile_size, tile_size)
            pygame.draw.rect(overlay, (141, 176, 70, 82), rect)
            pygame.draw.rect(overlay, (218, 214, 109, 185), rect, width=border_width)
            if tile_size >= 8:
                pygame.draw.line(overlay, (234, 222, 126, 120), rect.bottomleft, rect.topright, width=1)
                pygame.draw.line(overlay, (72, 118, 52, 110), rect.topleft, rect.bottomright, width=1)
    screen.blit(overlay, (0, 0))


def _draw_sidebar(
    screen,
    simulation: Simulation,
    x: int,
    width: int,
    font,
    small_font,
    paused: bool,
    speed: int,
    control_values: dict[str, float],
    selected_control: int,
    unlimited_ticks: bool,
):
    import pygame

    alive = sum(1 for entity in simulation.entities if entity.alive)
    deposited = sum(entity.stats.deposited for entity in simulation.entities)
    consumed = sum(entity.stats.consumed for entity in simulation.entities)
    deposited_water = sum(entity.stats.deposited_water for entity in simulation.entities)
    consumed_water = sum(entity.stats.consumed_water for entity in simulation.entities)
    founded = sum(entity.stats.settlements_founded for entity in simulation.entities)
    offspring = sum(entity.stats.offspring for entity in simulation.entities)
    signals = sum(entity.stats.signals for entity in simulation.entities)
    signal_successes = sum(entity.stats.signal_successes for entity in simulation.entities)
    signal_channels = len({channel for entity in simulation.entities for channel in entity.stats.signal_channels})
    marker_follows = sum(entity.stats.marker_follows for entity in simulation.entities)
    marker_successes = sum(entity.stats.marker_successes for entity in simulation.entities)
    sheltered_ticks = sum(entity.stats.sheltered_ticks for entity in simulation.entities)
    exposed_ticks = sum(entity.stats.exposed_ticks for entity in simulation.entities)
    avg_hydration = sum(entity.hydration for entity in simulation.entities if entity.alive) / max(1, alive)
    best = simulation.best_current_fitness()
    last_best = simulation.history[-1].best_fitness if simulation.history else None

    tick_limit = "∞" if unlimited_ticks else str(simulation.config.round_ticks)
    lines = [
        "Vivarium",
        f"round {simulation.round_index} | tick {simulation.world.tick}/{tick_limit}",
        f"{speed}x | {'paused' if paused else 'running'} | {'unlimited' if unlimited_ticks else 'timed'}",
        "",
        f"alive {alive}/{len(simulation.entities)} | deaths {simulation.world.deaths}",
        f"settlements {len(simulation.world.settlements)} | lvl {simulation.world.max_settlement_level()} | farms {simulation.world.farm_count()} | q {simulation.world.average_shelter_quality():.2f}",
        f"degraded {simulation.world.settlement_degrades} | abandoned {simulation.world.settlements_abandoned}",
        f"founded {founded} | born {offspring}",
        f"food stock {simulation.world.stored_food} | dep {deposited} | eat {consumed}",
        f"water stock {simulation.world.stored_water} | dep {deposited_water} | drink {consumed_water}",
        f"shelter {sheltered_ticks} | exposed {exposed_ticks}",
        f"signals {signals} | ok {signal_successes} | ch {signal_channels}",
        f"markers follow {marker_follows} | learn {marker_successes}",
        f"fitness {best:.0f} | last {last_best:.0f}" if last_best is not None else f"fitness {best:.0f} | last -",
        "",
        "Live controls:",
    ]

    y = 18
    unlimited_button_rect = pygame.Rect(0, 0, 0, 0)
    for index, line in enumerate(lines):
        active_font = font if index == 0 else small_font
        color = (231, 226, 211) if line else (231, 226, 211)
        if line:
            screen.blit(active_font.render(line, True, color), (x, y))
        if index == 1:
            unlimited_button_rect = _draw_unlimited_button(screen, x + width - 38, y - 2, small_font, unlimited_ticks)
        y += 24 if index == 0 else 20

    y = _draw_live_controls(screen, x, y + 2, small_font, control_values, selected_control)

    legend_height = 132
    legend_top_limit = screen.get_height() - legend_height - 8
    controls = _control_help_lines(max(0, legend_top_limit - y))
    if controls:
        y += 8
        for line in controls:
            screen.blit(small_font.render(line, True, (231, 226, 211)), (x, y))
            y += 18

    legend_y = max(y + 8, legend_top_limit)
    _draw_legend(screen, x, legend_y, width, small_font)
    return unlimited_button_rect


def _control_help_lines(available_height: int) -> list[str]:
    if available_height >= 70:
        return ["Arrows adjust sliders", "U tick max | N end round", "+/- speed | Space pause | Q quit"]
    if available_height >= 52:
        return ["Arrows sliders | U tick max", "+/- speed | N round | Q quit"]
    if available_height >= 34:
        return ["U tick max | N round | Q quit"]
    return []


def _draw_unlimited_button(screen, x: int, y: int, small_font, enabled: bool):
    import pygame

    rect = pygame.Rect(x, y, 36, 18)
    fill = (76, 54, 39) if enabled else (42, 48, 50)
    outline = (248, 176, 84) if enabled else (116, 128, 132)
    text_color = (255, 235, 178) if enabled else (214, 218, 205)
    pygame.draw.rect(screen, fill, rect, border_radius=5)
    pygame.draw.rect(screen, outline, rect, width=1, border_radius=5)
    label = "U∞" if enabled else "U"
    screen.blit(small_font.render(label, True, text_color), (x + 10, y + 2))
    return rect


def _draw_live_controls(screen, x: int, y: int, small_font, values: dict[str, float], selected_control: int) -> int:
    import pygame

    bar_width = 106
    for index, control in enumerate(LIVE_CONTROLS):
        value = values.get(control.key, 0.5)
        selected = index == selected_control
        color = (255, 246, 178) if selected else (214, 218, 205)
        if selected:
            highlight = pygame.Rect(x - 6, y - 3, 268, 18)
            pygame.draw.rect(screen, (74, 63, 36), highlight, border_radius=5)
            pygame.draw.rect(screen, (242, 204, 92), highlight, width=1, border_radius=5)
        label = f"{index + 1}. {control.label}"
        screen.blit(small_font.render(label, True, color), (x, y))
        track = pygame.Rect(x + 120, y + 5, bar_width, 6)
        pygame.draw.rect(screen, (42, 48, 50), track, border_radius=3)
        fill = pygame.Rect(x + 120, y + 5, int(bar_width * value), 6)
        fill_color = (142, 225, 205) if selected else (114, 172, 164)
        pygame.draw.rect(screen, fill_color, fill, border_radius=3)
        handle_color = (255, 244, 128) if selected else (246, 230, 169)
        pygame.draw.circle(screen, handle_color, (x + 120 + int(bar_width * value), y + 8), 7 if selected else 6)
        screen.blit(small_font.render(f"{1 + value * 4:.1f}", True, color), (x + 236, y - 1))
        y += 19
    return y


def _draw_legend(screen, x: int, y: int, width: int, small_font) -> None:
    import pygame

    legend_items = [
        ("Grass", TILE_COLORS[TERRAIN_GRASS], "square"),
        ("Forest", TILE_COLORS[TERRAIN_FOREST], "square"),
        ("Water", TILE_COLORS[TERRAIN_WATER], "square"),
        ("Shelter", (151, 104, 47), "square"),
        ("Farm", TILE_COLORS[TERRAIN_FARM], "square"),
        ("Food tile", (90, 150, 55), "square"),
        ("Entity", (235, 190, 120), "circle"),
        ("Carry food", (255, 236, 130), "dot"),
        ("Carry water", (90, 190, 255), "dot"),
    ]

    panel = pygame.Rect(x - 6, y - 4, width + 12, 132)
    pygame.draw.rect(screen, (20, 24, 27), panel)

    screen.blit(small_font.render("Legend", True, (231, 226, 211)), (x, y))
    y += 18
    column_width = max(110, width // 2)
    for index, (label, color, shape) in enumerate(legend_items):
        column = index % 2
        row = index // 2
        item_x = x + column * column_width
        item_y = y + row * 18
        _draw_legend_symbol(screen, item_x, item_y, color, shape)
        screen.blit(small_font.render(label, True, (196, 202, 190)), (item_x + 16, item_y))

    y += ((len(legend_items) + 1) // 2) * 18 + 4
    screen.blit(small_font.render("Signals:", True, (231, 226, 211)), (x, y))
    signal_x = x + 62
    for index, color in enumerate(SIGNAL_COLORS):
        item_x = signal_x + index * 32
        _draw_legend_symbol(screen, item_x, y, color, "square")
        screen.blit(small_font.render(str(index), True, (196, 202, 190)), (item_x + 14, y))


def _draw_legend_symbol(screen, x: int, y: int, color: tuple[int, int, int], shape: str) -> None:
    import pygame

    if shape == "circle":
        pygame.draw.circle(screen, color, (x + 5, y + 8), 6)
    elif shape == "dot":
        pygame.draw.circle(screen, color, (x + 5, y + 8), 4)
    else:
        pygame.draw.rect(screen, color, pygame.Rect(x, y + 3, 10, 10), border_radius=2)


def _draw_round_rating_overlay(
    screen,
    simulation: Simulation,
    font,
    small_font,
    rating_value: float,
    seconds_remaining: float,
) -> None:
    import pygame

    width, height = screen.get_size()
    overlay = pygame.Surface((width, height), pygame.SRCALPHA)
    overlay.fill((6, 9, 12, 210))
    screen.blit(overlay, (0, 0))

    panel_width = min(760, width - 80)
    panel_height = min(560, height - 80)
    panel = pygame.Rect((width - panel_width) // 2, (height - panel_height) // 2, panel_width, panel_height)
    pygame.draw.rect(screen, (27, 32, 37), panel, border_radius=12)
    pygame.draw.rect(screen, (190, 170, 120), panel, width=2, border_radius=12)

    x = panel.x + 36
    y = panel.y + 28
    last_metrics = simulation.history[-1] if simulation.history else None
    title = "Rate Final World"
    screen.blit(font.render(title, True, (242, 233, 205)), (x, y))
    y += 30
    if last_metrics is not None:
        summary = (
            f"round {last_metrics.round_index} | alive {last_metrics.alive}/{last_metrics.population} | "
            f"settlements {last_metrics.settlements} | best fitness {last_metrics.best_fitness:.1f}"
        )
        screen.blit(small_font.render(summary, True, (194, 198, 185)), (x, y))
        y += 46

    body = "Give this final map state one score. Later, opponents will rate each other's worlds this way."
    screen.blit(small_font.render(body, True, (194, 198, 185)), (x, y))
    y += 60

    rating_text = font.render(f"{rating_value:.0f} / 10", True, (248, 222, 150))
    screen.blit(rating_text, (x, y))
    y += 42

    bar_x = x
    bar_width = panel_width - 72
    value = rating_value / 10.0
    track = pygame.Rect(bar_x, y, bar_width, 12)
    pygame.draw.rect(screen, (76, 82, 83), track, border_radius=6)
    fill = pygame.Rect(bar_x, y, int(bar_width * value), 12)
    pygame.draw.rect(screen, (114, 172, 164), fill, border_radius=6)
    handle_x = int(bar_x + bar_width * value)
    pygame.draw.circle(screen, (246, 230, 169), (handle_x, y + 6), 13)
    y += 30
    screen.blit(small_font.render("0 = poor / broken", True, (170, 174, 165)), (bar_x, y))
    high = small_font.render("10 = excellent / compelling", True, (170, 174, 165))
    screen.blit(high, (bar_x + bar_width - high.get_width(), y))

    timeout = f"Auto-submit default/current rating in {seconds_remaining:.1f}s"
    screen.blit(small_font.render(timeout, True, (185, 194, 178)), (x, panel.bottom - 64))
    controls = "Left/Right adjust | Enter submit | Q quit"
    screen.blit(small_font.render(controls, True, (220, 211, 184)), (x, panel.bottom - 42))
