# Vivarium

Vivarium is a Python prototype for a constrained artificial-life city simulation.

The first MVP focuses on one player, a grid world, resource pressure, simple entities, an interpretable genome VM, weighted action choice, and evolution between rounds.

## Run

Install locally:

```bash
python -m pip install -e ".[dev]"
```

Run the visual prototype:

```bash
vivarium
```

Run a headless experiment:

```bash
vivarium --headless --rounds 5 --ticks 1500 --profile storage
```

Analyze the saved genome archive without starting a simulation:

```bash
vivarium --analyze-archive
```

Strong agents are saved to `data/genomes/best.jsonl` and loaded by future runs. Disable that with:

```bash
vivarium --no-agent-persistence
```

Start the training process over by deleting the persisted agent archive, live controls, and rating log before launch:

```bash
vivarium --reset-training
```

Live god/mayor controls are saved to `data/preferences/live_controls.json` and loaded by future runs. Set initial controls from the command line:

```bash
vivarium --headless --rounds 3 --controls survival=4,exploration=2,settlement=5,social=3,innovation=4
```

Final world ratings are a single `0-10` score. Ask for one after each headless round:

```bash
vivarium --headless --rounds 5 --ask-rating
```

Without input, ratings default to `5`.

## Controls

- `Space`: pause/resume
- `+` / `-`: change simulation speed. `1x` targets a calmer base simulation rate, and higher multipliers scale simulation ticks per second.
- `N`: end the current round and evolve
- `U`: toggle unlimited round ticks. Turning it off discards that long trial and resumes timed rounds without archiving or breeding from it.
- `R`: restart with a fresh population
- `Q` or `Esc`: quit

Live control sliders:

- `Up` / `Down`: select slider
- `Left` / `Right`: adjust selected slider
- `1`-`5`: jump to a slider

Round rating overlay:

- `Left` / `Right`: adjust `0-10` rating
- `Enter`: submit rating and continue
- No input for 5 seconds: submit default/current rating

## Design Rules

- Entities never directly change the world.
- Entities propose actions.
- The world validates and resolves actions.
- Genome instructions are interpreted by a small VM.
- Weights tune preferences but do not replace the symbolic genome.
- Evolution starts with weight mutation and only rarely mutates instructions.
- Water and settlements are world systems, not magic agent-side state changes.

## MVP Scope

- Single-player policy profiles instead of multiplayer.
- Food and water economy.
- Hydration pressure.
- Water-adjacent settlement/stockpile structures.
- Shelter pressure around settlements.
- Settlement levels and automatic farming.
- Settlement-gated in-round reproduction with mutation.
- Local perception and imperfect memory.
- Rounds with selection and mutation.
- Persistent best-agent archive across runs.
- Live god/mayor controls during simulation.
- Simple `0-10` final world ratings.
- Pygame-based visualization.

## Live Controls

The sidebar sliders are gameplay controls, not end-of-round ratings. They shape current behavior scoring and future selection/mutation pressure.

```text
SURVIVAL
Neglect -------- Sustain

EXPLORATION
Stay Local -------- Explore

SETTLEMENT
Wander -------- Settle

SOCIAL
Isolated -------- Cooperative

INNOVATION
Stable -------- Mutative
```

At round end, the final world gets one `0-10` rating. Those ratings are stored in `data/ratings/rounds.jsonl` for later world/style evolution and multiplayer opponent ratings.

## Current Simulation Systems

Entities now need both energy and hydration. Food restores energy through `REST`; water restores hydration through `DRINK`. Food is less abundant than in earlier builds, and eating is more efficient at shelter than in the open.

Settlements are shared shelters and stockpiles on valid walkable tiles near water. Entities can found settlements only when they are mature enough, healthy enough, and carrying a larger bundle of food and water. Founding transfers those carried supplies into the new camp stockpile. Afterward, entities can carry more supplies back, deposit resources, and later consume stored supplies.

Settlements start as camps. Stored food and water automatically upgrade camps into stronger settlements. A heavily stocked level 2 settlement with many births can become level 3. Mature settlements spend stored supplies to create nearby farms. Farms regenerate food more reliably than wild tiles, but they consume stored settlement water when irrigation produces food.

Settlements are not permanent. Periodically, each settlement needs both recent visits and stockpiled food/water upkeep. If upkeep fails, a developed settlement loses a level and excess farms are abandoned. If an already-basic camp fails upkeep, it disappears.

Wild food regeneration decays during a round, so early foraging is useful but long-running worlds increasingly depend on shelter, stockpiles, and farms.

Shelter is a world pressure, not a semantic agent command. Agents outside settlement shelter after the grace period pay small extra exposure costs. Agents still discover shelter only through generic marker/signal behavior and selection.

Shelter quality depends on stored food, stored water, and recent visits. Well-stocked, recently used settlements provide full protection and better rest efficiency. Low-stock or neglected settlements still help, but only weakly, so overcrowded or poorly supplied settlements become less attractive over time. Exposure also ramps up when an entity stays exposed for a long continuous stretch. Eating in the open is intentionally capped below full strength, so long-term survival should depend on maintaining shelter rather than endless solo foraging.

If a settlement has enough stored food and water, mature agents there can produce mutated offspring during the round. Reproduction consumes settlement supplies, costs parent energy, respects a cooldown, and stops at a hard living-population cap.

Water sources are non-walkable terrain. Entities collect water from adjacent walkable tiles. Small sources run dry quickly, while larger discovered sources hold more water and recover slowly.

The archive at `data/genomes/best.jsonl` stores the best genomes and weights after each round. New games seed part of the starting population from that archive, so repeated play can improve the initial population over time. Archive analysis is quiet by default; run `vivarium --analyze-archive` manually, or add `--round-analysis` if you explicitly want per-round console summaries.

Fresh untrained agents intentionally start from short random genomes. They can wander, try primitive actions, sense generic markers/signals, and signal, but they do not start with semantic movement commands like "go to water" or "go to food". Resource-seeking behavior should emerge through marker learning, signal learning, mutation, and selection.

Markers are generic environmental cues, not semantic commands. A marker may correlate with water access, food, settlement structure, or terrain, but agents only learn that through outcomes. If following marker `1` often leads to successful gathering, that marker gains food value in the entity's memory. If following marker `0` leads to drinking or water collection, that marker gains hydration value.

Signals are evolvable channels rather than fixed messages. A genome can mutate toward `SIGNAL <channel>`, `SENSE_SIGNAL <channel>`, or `MOVE_TOWARD_SIGNAL <channel>`. Dialect mutations can shift all signal-related instructions in one genome to a new channel, making sender/follower pairs easier to discover. If a population happens to use a channel in a useful way, such as indirectly marking food, water, or settlement activity, the resulting survival and storage gains can make that signal dialect persist.

In the renderer, fading full-tile squares are signal trails colored by channel. Entities are round dots. Carry-food and carry-water indicators are small dots drawn on top of entities; they are not terrain trails.

Settlement levels are shown visually as a warm footprint around the center tile. Higher-level settlements span more tiles on the map, but agents still discover them through generic marker/signal behavior rather than semantic settlement commands.
