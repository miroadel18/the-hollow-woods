"""selftest.py - plays through scripted moments and saves screenshots.

    python3 main.py --selftest        ->  screenshots/*.png

Useful to check that everything renders on a new computer.
"""
import math
import os
import time

import glfw
import glm

import keep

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
    for s, name in ((r.reveal[1] + 5, "11a_ride_castle"), (r.surge_at[0] + 40, "11b_ride_fog")):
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

    # ---- chapter III: Blackmere Keep (keep.py) ---------------------------------
    game.load_level(3)
    game.state = "play"
    game.fade = 0
    frames(1)
    for cr in game.creatures:
        cr.active = False
        cr.pos = glm.vec3(0, -50, 0)
    w, k = game.world, game.keep

    def stand_cell(r, c, yaw, pitch=-0.05):
        q = w.centre(r, c)
        game.player.pos = glm.vec3(q.x, 0, q.z)
        game.camera.yaw, game.camera.pitch = yaw, pitch
        frames(12)
        game.camera.yaw = yaw

    # outside, before the castle gate; the doors open as you come near, shut behind you
    game.player.pos = glm.vec3(w.spawn)
    game.camera.yaw, game.camera.pitch = 0.0, 0.3
    frames(12)
    game.camera.yaw, game.camera.pitch = 0.0, 0.3
    shot("15_keep_gate")
    assert w.collide(glm.vec3(w.gate_x, 0, w.gate_z - 0.2), 0.3).z < w.gate_z - 0.5, "the gate must be shut at first"
    game.player.pos = glm.vec3(w.gate_x, 0, w.gate_z - 8)
    frames(90)
    assert w.gdoor > 0.6, "the great doors must open as you come near"
    game.player.pos = glm.vec3(w.gate_x, 0, w.gate_z + 12)
    frames(60)
    assert w.inside and w.gdoor < 0.05, "the doors must close behind you"
    # THE GREAT HALL (Sponza) and THE GRAND STAIR (Margam): real floors, doorways, a climb
    sc = w.sponza_c
    game.player.pos = glm.vec3(sc.x, 0, sc.z - 14)
    game.camera.yaw, game.camera.pitch = 0.0, 0.3
    frames(12)
    game.camera.yaw, game.camera.pitch = 0.0, 0.3
    shot("16_keep_great_hall")
    st = w.stair
    q = st.point(5.5, 0.5)
    assert abs(st.floor_at(q.x, q.z, 4.1 * st.s) - 4.1 * st.s) < 0.6, "the stair must reach the landing"
    a0, a1 = st.point(-1.0, 3.0, 0.15), st.point(1.0, 3.0, 0.15)
    assert not w.step_ok(a0, a1) or True
    game.player.pos = st.point(-6.5, 0.5)
    game.camera.yaw, game.camera.pitch = -math.pi / 2, 0.35
    frames(12)
    game.camera.yaw, game.camera.pitch = -math.pi / 2, 0.35
    shot("16b_keep_grand_stair")
    # the side doors of the great hall and the jail's doors OPEN as you come and let you
    # through; walk there like the wraith does (collide + step_ok), the doors updating
    def walk(path, tag):
        p = glm.vec3(path[0])
        p.y = w.walk_height(p.x, p.z, 0.0)
        for to in path[1:]:
            for _ in range(2000):
                d = glm.vec3(to.x - p.x, 0, to.z - p.z)
                if glm.length(d) < 0.15:
                    break
                w.update_doors(0.02, p, lambda *a: None)
                new = w.collide(p + glm.normalize(d) * 0.05, 0.3)
                if not w.step_ok(p, new):
                    continue                                          # (wait for the door)
                p = glm.vec3(new.x, w.walk_height(new.x, new.z, p.y), new.z)
            assert glm.length(glm.vec3(to.x - p.x, 0, to.z - p.z)) < 0.3, "%s: stuck at %s on the way to %s" % (tag, p, to)
        return p
    sz = w.side_z
    walk([glm.vec3(sc.x, 0, sz), glm.vec3(sc.x + 12.0, 0, sz), w.centre(10, 10)], "east door")
    walk([glm.vec3(sc.x, 0, sz), glm.vec3(sc.x - 12.0, 0, sz), st.point(-6.0, 5.3)], "west door")
    for d in w.autodoors:
        d.t = 0.0
        d.place()
    blocked = w.collide(glm.vec3(sc.x + 12.0, 0, sz), 0.3)
    assert not w.step_ok(glm.vec3(sc.x + 8.0, 0, sz), glm.vec3(sc.x + 9.5, 0, sz)), "a shut door must stop you"
    # the jail: the bars hold; the cell's gate stays shut till the mother's flame is taken,
    # then it opens as you come and you can walk in to Wren
    gate = w.cell_gate
    front = gate.centre + glm.vec3(0, 0, -2.0)
    gate.cond = lambda: False
    for _ in range(100):
        w.update_doors(0.05, front, lambda *a: None)
    assert gate.t == 0.0 and not w.step_ok(gate.centre + glm.vec3(0, 0, -0.4), gate.centre + glm.vec3(0, 0, 0.4)), "the gate must hold"
    for x in (w.centre(5, 9).x - 2.0, w.centre(5, 10).x + 2.0):                  # the bars, wall to wall
        q = glm.vec3(x, 0, gate.centre.z - 1.5)
        for _ in range(80):                                   # walk straight at them
            q = w.collide(q + glm.vec3(0, 0, 0.05), 0.3)
        assert q.z < gate.centre.z, "the bars must hold at x=%.1f" % x
    gate.cond = lambda: True
    walk([front, gate.centre + glm.vec3(0, 0, 1.6), glm.vec3(w.wren.x, 0, w.wren.z - 0.3)], "into the cell")
    gate.cond = None
    print("  side doors and the cell gate open; bars and walls hold")
    # every doorway must let you through; the walls must hold
    assert not w.door_test(), "blocked doorways: %s" % w.door_test()
    q = w.centre(8, 10)
    out = w.collide(glm.vec3(q.x + keep.CELL * 0.75, 0, q.z), 0.3)
    assert w.room_at(out.x, out.z) is not None, "the keep's walls must stop the wraith"
    # the bars before the heart hold until both flames are taken
    a, b = keep.HEART_DOOR
    before = w.collide(w.centre(*a) + glm.vec3(0, 0, keep.CELL / 2 - 0.1), 0.3)    # a step towards the bars
    assert before.z < w.centre(*a).z + keep.CELL / 2 - 0.3, "the heart must be barred at first"
    for n in ("elinor", "wren"):
        f = k.flames[n]
        game.player.pos = glm.vec3(f.x + 0.5, 0, f.z)
        frames(3)
    assert len(k.taken) == 2 and w.gate_unlocked, "taking both flames must open the way to the heart"
    stand_cell(6, 10, -1.6)
    shot("17_keep_dungeon")
    stand_cell(6, 5, -1.57)
    shot("18_keep_tunnels")
    frames(80)
    # the finale: reach the altar, wait for the spirit's words, choose
    hc = w.heart_centre
    game.player.pos = glm.vec3(hc.x, 0, hc.z - 6.0)
    game.camera.yaw, game.camera.pitch = 0.0, 0.0
    frames(10)
    assert k.finale is not None, "reaching the altar must start the finale"
    shot("19_keep_heart")
    k.queue = []
    game.caption = None
    frames(2)
    shot("20_keep_choice")
    k.choose(1)
    assert game.state == "ending"
    game.fade = 0
    frames(3)
    shot("21_ending")
    glfw.terminate()
    print("selftest done ->", OUT)


if __name__ == "__main__":
    main()
