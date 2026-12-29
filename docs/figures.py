"""Build the research figures from the archive. Requires Pillow and rsvg-convert."""
import base64
from html import escape
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "evidence"
OUT = ROOT / "docs" / "figures"
INK, MUTED, GRID = "#f3f7fc", "#afbed1", "#2a4059"
CYAN, GOLD, ROSE, IRIS = "#60e9d3", "#ffd288", "#ff957d", "#afa7ff"
W = 1000


def read(name):
    return json.loads((E / (name + ".json")).read_text())


def journal(name):
    return [json.loads(s) for s in (E / (name + ".jsonl")).read_text().splitlines()]


class Plate:
    """SVG with a fixed view box. Rasterize for consistent GitHub fonts and images."""
    def __init__(self, height, index, topic, title, note, color=CYAN):
        self.bits = [f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
        width="{W}" height="{height}" viewBox="0 0 {W} {height}">
        <defs><linearGradient id="bg" x2="92%" y2="75%">
        <stop stop-color="#112337"/><stop offset="1" stop-color="#09121f"/></linearGradient>
        <pattern id="dots" width="18" height="18" patternUnits="userSpaceOnUse">
        <circle cx="1" cy="1" r=".85" fill="#9cb6d9" opacity=".17"/></pattern></defs>''']
        self.box(0, 0, W, height, "url(#bg)")
        self.box(0, 0, W, height, "url(#dots)")
        self.box(36, 30, 25, 4, color)
        self.label(74, 38, f"{str(index).zfill(2)}   /   {topic.upper()}", color)
        self.label(962, 38, note, MUTED, "end")
        self.text(36, 89, title, 35, INK, bold=True)
        self.line(36, 111, 964, 111, GRID)

    def text(self, x, y, value, size=20, color=INK, anchor="start", bold=False, mono=False):
        family = "Menlo,DejaVu Sans Mono,monospace" if mono else "Arial,Liberation Sans,sans-serif"
        weight = 700 if bold else 400
        self.bits.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-family="{family}" '
                         f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def label(self, x, y, s, color=MUTED, anchor="start", size=16):
        self.text(x, y, s, size, color, anchor, True, True)

    def box(self, x, y, w, h, color, radius=0, opacity=1):
        self.bits.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                         f'fill="{color}" opacity="{opacity}"/>')

    def line(self, x, y, u, v, color, width=1.5):
        self.bits.append(f'<path d="M{x},{y} L{u},{v}" stroke="{color}" stroke-width="{width}"/>')

    def dot(self, x, y, radius, color):
        self.bits.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>')

    def image(self, x, y, w, h, path):
        payload = base64.b64encode((E / path).read_bytes()).decode()
        self.bits.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" xlink:href="data:image/png;base64,{payload}"/>')

    def save(self, name):
        svg = "".join(self.bits) + "</svg>"
        subprocess.run(["rsvg-convert", "-z", "2", "-o", str(OUT / (name + ".png"))],
                       input=svg.encode(), check=True)


def split(report):
    row = report["steering"]["pairs"][0]
    seed, tick = row["seed"], row["first_difference"]
    p = Plate(554, 1, "Steering intervention", f'{tick-1} matching inputs. Then a different turn.',
              f'RUN 006   /   SEED {seed}')
    p.image(37, 139, 256, 192, f"steering/hybrid-seed{seed}/steer-{tick}.png")
    p.label(165, 359, f"QWEN VIEW   /   TICK {tick}", MUTED, "middle")
    p.line(293, 235, 348, 235, MUTED, 3)
    for i, (who, key, outcome, end, color) in enumerate([
            ("SPECIALIST", row["specialist"], "Exit", row["specialist_exit"], CYAN),
            ("QWEN 4", row["qwen"], "First death", row["hybrid_first_death"], ROSE)]):
        y = 176 + i * 119
        p.bits.append(f'<path d="M348,235 C395,235 385,{y} 434,{y} H460" stroke="{color}" stroke-width="3" fill="none"/>')
        p.dot(460, y, 6, color)
        p.label(485, y-9, who, color)
        p.text(485, y+29, key.title(), 32, INK, bold=True)
        p.line(640, y+1, 695, y+1, GRID, 3)
        p.label(726, y-9, f"TICK {end}", color)
        p.text(726, y+29, outcome, 32, INK, bold=True)
    p.dot(348, 235, 9, INK)
    p.text(962, 361, "No exit by tick 1,150 with handoffs", 19, MUTED, "end")
    p.line(36, 382, 964, 382, GRID)
    p.label(36, 415, "ACCEPTED KEYS")
    colors = {"w": CYAN, "a": IRIS, "d": GOLD, "e": INK, ".": INK}
    for x, k, name in [(428, "w", "Forward"), (580, "a", "Left"), (690, "d", "Right"), (804, "e", "Use / wait")]:
        p.box(x, 401, 13, 13, colors[k], 2)
        p.text(x+22, 414, name, 18)
    for i, (arm, title) in enumerate([("visual", "Specialist"), ("hybrid", "Handoffs")]):
        rows = journal(f"steering/{arm}-seed{seed}/turns")
        y = 439 + i * 38
        p.text(36, y+18, title, 19)
        # Both strips cover the same time interval up to the end of the shorter run.
        n = row["specialist_exit"]
        for j, r in enumerate(rows[:n]):
            p.box(167+j*795/n, y, 795/n+.12, 22, colors[r["key"]])
    x = 167 + 795*(tick-1)/n
    p.line(x, 431, x, 508, ROSE, 3)
    p.label(167, 532, "1")
    p.label(x, 532, f"{tick}  /  SPLIT", ROSE, "middle")
    p.label(962, 532, f"{n}", MUTED, "end")
    p.save("01-turn")


def continuity():
    trace = read("guest/trace")
    a = trace["primary"]
    b = trace["changed_immediate_control"]
    n = len(set(a["layer_calls"]))
    p = Plate(586, "02A", "Guest execution", "Can a program survive an interruption?",
              "QWEN 3.8   /   QWEN 4", IRIS)
    for j in range(n):
        y = 263 - 11*j
        p.bits.append(f'<path d="M47,{y} l95,-27 102,27 -95,27 z" stroke="{IRIS}" '
                      f'stroke-width="1.6" fill="#2b2955" fill-opacity=".88"/>')
    p.label(146, 323, f"{n} GUEST LAYERS", IRIS, "middle")
    p.label(146, 354, "SEPARATE STATE", MUTED, "middle")
    p.line(277, 132, 277, 366, GRID)
    labels = ["Guest step 1", "Process image", "Resume guest", "Program output"]
    values = [a["steps"][0]["output"], f'{a["prefill"]["image_tokens"]} image tokens',
              a["steps"][1]["output"], a["steps"][2]["output"]]
    p.line(322, 153, 322, 288, GRID, 3)
    for j, (name, value) in enumerate(zip(labels, values)):
        y = 154 + j*45
        c = GOLD if j == 1 else CYAN
        p.dot(322, y, 7, c)
        p.text(348, y+7, name, 23)
        p.label(948, y+7, value, c, "end", 21)
    p.line(314, 318, 962, 318, GRID)
    p.text(318, 358, "Change one instruction", 21, MUTED)
    p.label(948, 358, b["steps"][-1]["output"], IRIS, "end", 21)
    p.line(36, 391, 964, 391, GRID)
    p.label(36, 427, "TWO EXECUTION PATHS", MUTED)
    for i, (kind, first, second, last, color) in enumerate([
            ("Neural guest", "Guest tokens", "Machine state", "Display", IRIS),
            ("Playable game", "Native CPU", "Screenshot", "Action", CYAN)]):
        y = 474 + i*65
        p.text(36, y, kind, 21, color, bold=True)
        for j, name in enumerate((first, second, last)):
            x = 370 + j*247
            p.box(x-101, y-30, 202, 44, color, 5, .09)
            p.text(x, y, name, 20, INK, "middle")
            if j < 2:
                p.text(x+123, y, "→", 24, MUTED, "middle")
    p.save("02-guest")


def navigation(report):
    history = report["history"]["qwen38"]
    controls = read("qwen38/ablations")
    p = Plate(354, "02B", "QwenAuto", "Could a recording finish the same route?",
              "QWEN 3.8   /   RUN 135")
    p.label(36, 148, "STARTING INPUTS")
    for x, title in [(492, "LIVE VIEW"), (699, "REPLAY"), (879, "FROZEN VIEW")]:
        p.label(x, 148, title, MUTED, "middle")
    names = {"f": "Fire", "df": "Right, Fire", "ssddwwa": "Seven new inputs"}
    for i, (k, tick) in enumerate(history["finishes"].items()):
        y = 192+i*48
        p.line(36, y-30, 964, y-30, GRID, 1)
        p.text(36, y, names[k], 22)
        p.text(492, y, f"Exit at {tick}", 22, CYAN, "middle", True)
        for x, arm in [(699, "tape"), (879, "frozen")]:
            result = "Exit" if controls[k][arm]["intermission"] else "No exit"
            p.text(x, y, result, 21, ROSE, "middle")
    p.text(36, 332, f'Live navigation finished {len(controls)} of {history["starts"]} starts. We ran both controls on those {len(controls)} successes.', 20, MUTED)
    p.save("02b-navigation")


def display():
    frame = read("doorway/frame-verified")
    lcd = (E / "doorway/guest-lcd.bin").read_bytes()
    img = Image.open(E / "doorway/after-use.png").convert("RGB")
    # Recover the indexed display palette from the same archived frame.
    pixels = list(img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata())
    palette = dict(zip(lcd, pixels))
    if img.size != (320, 240) or any(palette[k] != rgb for k, rgb in zip(lcd, pixels)):
        raise ValueError("Inconsistent screen palette")
    p = Plate(488, 3, "QwenMirror", "One frame at two resolutions", "NEURAL GUEST   /   M5 MAX")
    p.image(69, 167, 320, 240, "doorway/after-use.png")
    p.label(229, 148, "GUEST DISPLAY", INK, "middle")
    p.label(769, 148, "COMPACT SAMPLE", CYAN, "middle")
    for j in range(24):
        for i in range(32):
            index = lcd[(j*10+5)*320+i*10+5]
            p.box(609+10*i, 167+10*j, 10, 10, "#%02x%02x%02x" % palette[index])
    p.label(229, 440, "320 × 240", INK, "middle", 21)
    p.label(769, 440, "32 × 24", CYAN, "middle", 21)
    p.text(499, 266, "1 in 100", 28, CYAN, "middle", True)
    p.text(499, 293, "pixels kept", 19, MUTED, "middle")
    p.line(435, 315, 562, 315, GRID, 2)
    p.text(499, 471, f'{frame["tokens"]:,} guest tokens    /    {frame["reads"]:,} disk reads    /    one rendered frame', 19, MUTED, "middle")
    p.save("03-display")


def comparison():
    base = journal("assisted/transferred")
    trial = journal("exit-switch/turns")
    p = Plate(431, 4, "Transfer and intervention", "Same pictures, different machine state",
              "RUN 005   /   722 INPUTS", GOLD)
    p.label(36, 149, "COMPARE")
    p.label(963, 149, "DIFFERENCES", MUTED, "end")
    for i, (name, field) in enumerate([("Input key", "key"), ("Frame", "frame"), ("RAM", "ram"),
                                       ("CPU state", "state"), ("Disk", "disk"), ("Console", "console")]):
        y = 169 + i*34
        p.text(36, y+16, name, 19)
        diff = []
        for a, b in zip(base, trial):
            diff.append(a["key"] != b["key"] if field == "key" else a["after"][field] != b["sha256"][field])
        p.box(176, y, len(diff), 20, "#205254")
        for index, changed in enumerate(diff):
            if changed:
                p.box(176+index, y, 1, 20, GOLD)
        if sum(diff) == 1:
            p.dot(176+diff.index(True), y+10, 5, GOLD)
        p.label(963, y+16, sum(diff), GOLD if any(diff) else CYAN, "end", 19)
    p.label(176, 397, "1")
    p.label(898, 397, "722", MUTED, "end")
    first = next(r["turn"] for r, b in zip(trial, base) if r["key"] != b["key"])
    x = 176+first-1

    p.line(x, 362, x, 378, GOLD, 1)
    p.label(x, 397, f"{first}  /  WAIT", GOLD, "middle")
    p.box(285, 136, 14, 14, "#205254")
    p.text(310, 149, "Match", 18)
    p.box(424, 136, 14, 14, GOLD)
    p.text(449, 149, "Difference", 18)
    p.save("04-transfer")


def pairs(report):
    data = report["steering"]
    p = Plate(498, 5, "Paired outcomes", "What changed on the three successful seeds?",
              "RUN 006   /   ONE SAVE", CYAN)
    screen = read("steering/sampling-audit")
    for item in screen:
        x = 48 + item["seed"]*25.77
        won = item["first_intermission"] is not None
        p.dot(x, 149, 8, CYAN if won else "#41556d")
        if won:
            p.label(x, 183, item["seed"], CYAN, "middle")
    p.text(36, 190, f'{data["finished"]} of {data["screened"]} specialist runs finished', 20)
    p.line(36, 211, 964, 211, GRID)
    p.label(36, 242, "SEED")
    start, end = 143, 961
    def pos(t):
        return start + (end-start)*t/1150
    for t in [0, 250, 500, 750, 1000, 1150]:
        p.line(pos(t), 255, pos(t), 431, GRID)
        p.label(pos(t), 242, t, MUTED, "middle" if t != 1150 else "end")
    for i, row in enumerate(data["pairs"]):
        y = 279+i*62
        p.label(36, y+7, row["seed"], INK, "start", 21)
        a, b, c = [row[k] for k in ("first_difference", "specialist_exit", "hybrid_first_death")]
        p.line(start, y, pos(a), y, MUTED, 4)
        p.line(pos(a), y-11, pos(b), y-11, CYAN, 3)
        p.line(pos(a), y+11, pos(c)+8, y+11, ROSE, 2)
        p.line(pos(c)+51, y+11, end, y+11, ROSE, 2)
        p.line(pos(a), y-11, pos(a), y+11, GOLD, 3)
        p.dot(pos(a), y, 5, GOLD)
        p.dot(pos(b), y-11, 6, CYAN)
        for s in (1, -1):
            p.line(pos(c)-6, y+11+s*6, pos(c)+6, y+11-s*6, ROSE, 3)
        p.label(pos(a)-9, y-9, a, GOLD, "end")
        p.label(pos(b)+12, y-6, b, CYAN)
        p.label(pos(c)+12, y+18, c, ROSE)
    p.line(36, 443, 964, 443, GRID)
    p.text(36, 477, "First split", 20, GOLD, bold=True)
    p.text(215, 477, "Specialist exit", 20, CYAN, bold=True)
    p.text(448, 477, "×  First death with handoffs", 20, ROSE, bold=True)
    p.label(961, 477, "GAME TICKS", MUTED, "end")
    p.save("05-pairs")


def proposal():
    p = Plate(344, 6, "Synapse   /   proposed study", "Should the same memory change this decision?",
              "DESIGN ONLY", IRIS)
    p.text(36, 151, "Alex climbs on Tuesdays at 7 a.m. A new appointment is proposed for 7 a.m.", 22)
    for i, (context, day, answer) in enumerate([
            ("Usual week", "Tuesday", "Conflict"), ("Usual week", "Wednesday", "No conflict"),
            ("Climb canceled", "Tuesday", "No conflict"), ("Following week", "Tuesday", "Conflict")]):
        x = 37+i*236
        p.box(x, 182, 216, 4, IRIS if i>=2 else GRID)
        p.text(x, 220, context, 21, INK, bold=True)
        p.text(x, 250, day, 19, MUTED)
        p.label(x, 294, answer.upper(), IRIS, size=20)
    p.label(961, 326, "EXPECTED ANSWERS   /   NO MODEL SCORES", MUTED, "end", 14)
    p.save("06-synapse")


if __name__ == "__main__":
    report = json.loads(subprocess.check_output([sys.executable, str(ROOT / "verify.py"), "--json"]))
    OUT.mkdir(exist_ok=True)
    split(report)
    continuity()
    navigation(report)
    display()
    comparison()
    pairs(report)
    proposal()
