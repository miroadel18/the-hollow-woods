"""selftest.py - plays through scripted moments and saves screenshots.

    python3 main.py --selftest        ->  screenshots/*.png

Useful to check that everything renders on a new computer.
"""
import math
import os
import time

import glfw
import glm

from glutils import create_window

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")


def main():
    from main import Game
    os.makedirs(OUT, exist_ok=True)
    window = create_window(1280, 720, "selftest")
    game = Game(window, selftest=True)

    def frames(n, dt=1 / 30):
        t0 = time.time()
        for _ in range(n):
            game.frame(dt)
        glfw.swap_buffers(window)
        glfw.poll_events()
        return (time.time() - t0) / n

    def shot(name):
        game.frame(1 / 30)              # draw a fresh frame: after a buffer swap the old one is undefined
        game.screenshot(os.path.join(OUT, name + ".png"))
        print("  saved", name)

    def look_at(target, pitch=-0.1):
        p = game.player.pos
        game.camera.yaw = math.atan2(target.x - p.x, target.z - p.z)
        game.camera.pitch = pitch
        game.player.yaw = game.camera.yaw

    def stand(x, z):
        w = game.world
        game.player.pos = glm.vec3(x, w.ground(x, z), z)

    # ---- title ----------------------------------------------------------
    game.fade = 0
    frames(20)
    shot("01_title")
    game.advance()
    frames(3)
    shot("02_intro")
    game.advance()
    frames(3)
    shot("03_chapter_card")
    game.advance()
    game.fade = 0

    # ---- chapter I ----------------------------------------------------------
    game.test_input = (1, 0, False)
    ms = frames(30)
    print(f"  average frame time {ms * 1000:.1f} ms")
    shot("04_play_walking")
    game.test_input = (0, 0, False)
    w = game.world
    i = game.lit[0]
    s = w.sticks[i]
    stand(s.x - 4, s.z - 4)
    look_at(s, 0.0)
    frames(10)
    shot("05_soul_flame")
    for name in ("well", "watchtower", "chapel", "collapsed", "statues", "camp", "stairs", "house"):
        c = w.corner_spots[name]
        stand(c.x, c.z - 13)
        q = game.player.pos
        q2 = w.collide(q, 0.3)
        stand(q2.x, q2.z)
        look_at(c, -0.1)
        frames(20)
        shot(f"06_corner_{name}")
    cp, cd = w.landmark_spots["cart"]
    stand(cp.x + 5, cp.z + 2)
    look_at(cp, -0.15)
    frames(5)
    shot("07_cart")
    game.camera.first_person = True
    frames(5)
    shot("08_first_person")
    game.camera.first_person = False

    # take all flames -> gate opens
    while game.lit:
        s = game.flame_pos(game.lit[0])
        stand(s.x, s.z)
        frames(2)
    g = w.gate
    stand(g.x + 2, g.z - 10)
    look_at(g + glm.vec3(0, 4, 0), 0.08)
    frames(90)
    shot("09_gate_open")
    stand(g.x, g.z + 2)
    frames(2)
    shot("10_level_done")

    # ---- the ride (trailer) ----------------------------------------------------
    game.advance()                              # level_done -> the ride's title card
    game.advance()                              # -> riding
    game.fade = 0
    r = game.ride
    for s, name in ((r.reveal[1] + 5, "11a_ride_castle"), (r.spirit_s - 8, "11b_ride_spirit")):
        while r.s < s and game.state == "play":
            game.frame(1 / 30)
        shot(name)
    while game.state == "play":                 # ride to the end: it opens Chapter II by itself
        game.frame(1 / 30)
    print("  ride finished ->", game.cfg["name"])
    sp, pp = game.world.spawn, game.player.pos
    assert math.hypot(sp.x - pp.x, sp.z - pp.z) < 1.0, "after the ride the player must start at the chapter's spawn"

    # ---- chapter II: the creature --------------------------------------------
    game.advance()
    game.fade = 0
    frames(2)
    c = game.creatures[0]
    c.active = True
    p = game.player.pos
    c.pos = glm.vec3(p.x, game.world.ground(p.x, p.z + 9), p.z + 9)
    look_at(c.pos, 0.05)
    frames(15)
    shot("11_creature_in_light")
    print("  creature lit:", game.creature_lit(c, game.flashlight()))
    game.player.light_on = False
    c.pos = glm.vec3(p.x + 1, game.world.ground(p.x, p.z + 4), p.z + 4)
    frames(4)
    shot("12_creature_close_dark")
    game.player.light_on = True
    # find some water
    w = game.world
    import numpy as np
    xs = np.linspace(-w.L + 8, w.L - 8, 60)
    spot = min(((x, z) for x in xs for z in xs), key=lambda q: w.ground(*q))
    stand(spot[0] - 5, spot[1] - 5)
    c.pos = glm.vec3(w.L, 0, -w.L)
    c.active = False
    look_at(glm.vec3(spot[0], 0, spot[1]), -0.2)
    frames(10)
    shot("13_frozen_ice")
    # the three seals (mere.py): stand at one, then break them all - the gate must open
    m = game.mere
    q = m.pos[m.names[0]]
    stand(q.x - 3.5, q.z - 3.5)
    look_at(q, -0.3)
    frames(10)
    shot("14_seal")
    for n in list(m.names):
        m.break_seal(n)
        frames(3)
    assert game.flames_taken == 3 and w.gate_unlocked, "breaking the three seals must open the gate"
    print("  seals broken, gate open")

    # ---- chapter III: graveyard, cabin, Adam ----------------------------------
    game.load_level(3)
    game.state = "play"
    game.fade = 0
    for cr in game.creatures:
        cr.active = False
        cr.pos = glm.vec3(0, -50, 0)
    w = game.world
    cab = w.cabin
    stand(cab.x - 6, cab.z - 10)
    look_at(cab, 0.0)
    frames(10)
    shot("15_cabin")
    g = w.gate
    w.gate_unlocked = True
    stand(g.x - 3, g.z - 12)
    look_at(g, 0.02)
    frames(100)
    shot("16_graveyard_gate_adam")
    stand(g.x, g.z + 2)
    frames(2)
    frames(3)
    shot("17_ending")
    glfw.terminate()
    print("selftest done ->", OUT)


if __name__ == "__main__":
    main()
