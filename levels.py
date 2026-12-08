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
        far_mountains=False,        # (the ride has its own ring of mountains: ride.py)
        fog_color=(0.24, 0.26, 0.3),
        fog_density=0.05,           # very thick: the castle only shows when it thins
        fog_surge_chance=0.0,
        swoop=False,                # the ride decides when the dragon comes
        sky_visibility=0.5,
        ambient=(0.19, 0.2, 0.24),
        ambient_ground=(0.08, 0.08, 0.09),
        moon_color=(0.2, 0.2, 0.23),
        look=dict(saturation=0.34, contrast=1.15, exposure=0.8, grade=(0.95, 0.99, 1.06), grain=0.05,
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
        subtitle="The Frozen Mere",
        objective="Find the three souls hidden in the mere. Listen to the greater spirit - its riddles never lie.",
        hint="The souls are hidden INSIDE things.   T  hears the riddle again.",
        seed=23,
        layout="frozen_mere",       # mere.py: seven landmarks, three seals, the spirit's riddles
        frozen=True,                # the water is ICE: you float over it
        half_size=62,
        ground="ground_swamp",
        terrain_amp=2.2,
        water_level=-0.15,          # dips in the ground fill with water (frozen): a wide sheet of ice
        snow=0.75,
        snowfall=0.6,
        fog_color=(0.42, 0.45, 0.5),
        fog_density=0.042,
        sky_visibility=0.55,
        ambient=(0.27, 0.29, 0.33),
        ambient_ground=(0.15, 0.16, 0.18),
        moon_color=(0.28, 0.3, 0.34),
        look=dict(saturation=0.3, contrast=1.15, exposure=0.9, grade=(0.93, 0.99, 1.08), grain=0.05, vignette=0.6),
        pine_trees=40,
        dead_trees=110,
        rocks=55,
        logs=14,
        snow_drifts=60,             # small drifts against trees and stones
        snow_hills=16,              # wide hills of snow you float over
        graves=0,
        cabin=False,
        keys=3,                     # the three seals (each holds a soul flame)
        batteries=4,
        battery_drain=0.6,
        creatures=1,
        chasers=2,                  # Harvesters that appear far away and fly at you
        creature_speed=4.2,
        fireflies=60,
        firefly_color=(0.6, 0.8, 1.0),
        notes=[],
        reward=dict(
            id="ring",
            title="Elinor's Ring",
            text="Under the last seal, a thin silver ring, cold as the ice it lay in.\n"
                 "Something in you remembers putting it on her finger.",
        ),
    ),
    # ------------------------------------------------------------------ 3
    dict(
        name="Chapter III",
        subtitle="Blackmere Keep",
        objective="Find the two souls held in the keep. Then go down, to the heart.",
        hint="T  hears the riddle again.   The Harvesters pass through the walls here.",
        seed=37,
        layout="keep",              # keep.py: the inside of the castle, built from a modular kit
        half_size=50,
        ground="ground_grave",
        terrain_amp=0.0,
        water_level=None,
        snow=0.0,
        snowfall=0.0,
        fog_color=(0.05, 0.042, 0.038),
        fog_density=0.026,
        fog_surge_chance=0.0,
        sky_visibility=0.0,
        ambient=(0.17, 0.155, 0.14),               # (middle: not as black as it was, Miro 8 Dec)
        ambient_ground=(0.08, 0.072, 0.064),
        moon_color=(0.0, 0.0, 0.0),
        look=dict(saturation=0.55, contrast=1.15, exposure=1.0, grade=(1.03, 0.98, 0.92), grain=0.05, vignette=0.6),
        pine_trees=0, dead_trees=0, rocks=0, graves=0, cabin=False,
        keys=2,                     # Elinor's and Wren's soul flames
        batteries=0,
        battery_drain=0.65,
        creatures=0,                # no Harvesters in the keep (Miro, 8 Dec)
        chasers=0,
        creature_speed=4.5,
        fireflies=0,
        firefly_color=(1, 1, 1),
        notes=[],
        reward=None,
    ),
]
