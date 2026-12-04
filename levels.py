"""levels.py - the story and the settings of every chapter.

Everything about a level is DATA here, so you can change the story, the
number of keys, the fog, etc. without touching the game code.
"""

TITLE = "THE HOLLOW WOODS"

INTRO = (
    "You don't remember dying.\n\n"
    "Only the cold, the fog, and a lantern that will not go out.\n\n"
    "The castle on the mountain keeps what is left of you, locked away in its soul flames. "
    "Gather the flames. Cross the gorge. Break what binds you."
)

ENDING = (
    "The last flame returns to your lantern, and the castle falls silent.\n\n"
    "For the first time in a hundred winters, the fog begins to lift.\n\n"
    "Some lights are worth carrying into the dark."
)

LEVELS = [
    # ------------------------------------------------------------------ 1
    dict(
        name="Chapter I",
        subtitle="The Forest Path",
        objective="Leave the path. Find 3 soul flames in the ruins to open the gate.",
        hint="WASD move  -  MOUSE look  -  SHIFT run  -  F lantern.   The flames move - watch your map.",
        seed=11,
        layout="forest_path",       # keys and notes hidden at landmarks along the path
        half_size=75,              # the playable area is a square 150 x 150 units
        ground="ground_grass",
        terrain_amp=1.4,
        water_level=None,
        snow=0.3,                  # how much of the ground is covered in snow (0..1)
        path_width=2.3,
        lamps=[0.1, 0.24, 0.38, 0.52, 0.66, 0.8, 0.92],
        fog_color=(0.39, 0.41, 0.44),
        fog_density=0.03,
        sky_visibility=0.75,
        ambient=(0.29, 0.31, 0.35),
        ambient_ground=(0.1, 0.095, 0.09),
        moon_color=(0.22, 0.22, 0.24),
        look=dict(saturation=0.42, contrast=1.12, exposure=0.9, grade=(0.97, 1.0, 1.04), grain=0.045, vignette=0.55),
        pine_trees=180,
        dead_trees=105,
        tree_gap=6.0,                       # no open patch wider than this without a tree
        rocks=50,
        logs=13,
        bushes=200,
        grass=2900,
        graves=0,
        cabin=False,
        keys=3,
        batteries=6,
        battery_drain=0.5,          # % per second while the lantern burns (a full lantern lasts ~3.3 minutes)
        creatures=0,
        creature_speed=0.0,
        fireflies=110,
        firefly_color=(0.75, 1.0, 0.45),
        notes=[],
        reward=dict(
            id="wick",
            title="The Everburning Wick",
            text="Behind the gate, a wick that never burns down.\n"
                 "Your lantern now uses its oil much more slowly.",
        ),
    ),
    # ------------------------------------------------------------- the ride
    dict(
        name="The Crossing",
        subtitle="The Old Mountain Line",
        objective="The flames have woken something. Ride the old line... and listen.",
        hint="Sit back. MOUSE to look around.",
        seed=51,
        layout="ride",              # ride.py: the trailer ride, no walking
        half_size=150,
        ground="ground_grass",
        terrain_amp=0.0,
        water_level=None,
        snow=0.0,
        snowfall=0.55,
        castle_distance=295,        # the castle's mountain, where the line ends
        fog_color=(0.33, 0.35, 0.39),
        fog_density=0.05,           # very thick: the castle only shows when it thins
        fog_surge_chance=0.0,
        swoop=False,                # the ride decides when the dragon comes
        sky_visibility=0.5,
        ambient=(0.25, 0.27, 0.31),
        ambient_ground=(0.1, 0.1, 0.11),
        moon_color=(0.24, 0.24, 0.27),
        look=dict(saturation=0.34, contrast=1.15, exposure=0.92, grade=(0.95, 0.99, 1.06), grain=0.05,
                  vignette=0.6),
        pine_trees=0, dead_trees=0, rocks=0, graves=0, cabin=False,
        keys=0, batteries=0, battery_drain=0.0,
        creatures=0, creature_speed=0.0,
        fireflies=0, firefly_color=(1, 1, 1),
        notes=[],
        reward=None,
    ),
    # ------------------------------------------------------------------ 2
    dict(
        name="Chapter II",
        subtitle="The Drowned Marsh",
        objective="Take 4 soul flames. Something follows you now.",
        hint="It cannot move while your light is on it - but light costs battery.",
        seed=23,
        half_size=62,
        ground="ground_swamp",
        terrain_amp=2.2,
        water_level=-0.55,          # dips in the ground fill with water
        snow=0.1,
        fog_color=(0.36, 0.39, 0.37),
        fog_density=0.04,
        sky_visibility=0.55,
        ambient=(0.26, 0.28, 0.28),
        ambient_ground=(0.13, 0.14, 0.12),
        moon_color=(0.26, 0.28, 0.27),
        look=dict(saturation=0.38, contrast=1.14, exposure=0.88, grade=(0.95, 1.02, 1.0), grain=0.05, vignette=0.6),
        pine_trees=45,
        dead_trees=80,
        rocks=30,
        graves=0,
        cabin=False,
        keys=4,
        batteries=4,
        battery_drain=0.6,
        creatures=1,
        creature_speed=4.0,
        fireflies=110,
        firefly_color=(0.5, 1.0, 0.7),
        notes=[],
        reward=dict(
            id="map",
            title="The Ranger's Map",
            text="A folded map, marked with tiny circles in red pencil.\n"
                 "Your MINIMAP now shows where the keys are.",
        ),
    ),
    # ------------------------------------------------------------------ 3
    dict(
        name="Chapter III",
        subtitle="The Hollow Graveyard",
        objective="Take the last 5 soul flames and open the castle gate.",
        hint="Two of them now. Keep moving.",
        seed=37,
        half_size=66,
        ground="ground_grave",
        terrain_amp=1.0,
        water_level=None,
        snow=0.55,
        castle_distance=90,
        fog_color=(0.37, 0.38, 0.41),
        fog_density=0.034,
        sky_visibility=0.7,
        ambient=(0.27, 0.28, 0.31),
        ambient_ground=(0.14, 0.14, 0.15),
        moon_color=(0.3, 0.3, 0.33),
        look=dict(saturation=0.3, contrast=1.16, exposure=0.88, grade=(0.96, 0.98, 1.05), grain=0.05, vignette=0.6),
        pine_trees=40,
        dead_trees=60,
        rocks=20,
        graves=70,
        snow_drifts=70,             # small hills of snow
        snowfall=1.0,               # falling snow (0 = none, 1 = steady)
        cabin=True,
        keys=5,
        batteries=5,
        battery_drain=0.65,
        creatures=2,
        creature_speed=4.4,
        fireflies=50,
        firefly_color=(0.6, 0.7, 1.0),
        notes=[],
        reward=None,                # the last chapter ends the game
    ),
]
