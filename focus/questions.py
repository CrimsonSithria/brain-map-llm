"""Question sets for the thinking trace: five kinds of question, four options each, answers computed by this file.
  recall   a fact to remember          sums    two-step arithmetic        physics  one formula, numbers plugged in
  code     what a short program prints  logic   ordering from three clues
build() is deterministic. Each item: kind, question, options (4), answer letter."""
import random
SYSTEM = "Answer the multiple-choice question. Reply with the letter of the correct option only."
FACTS = [("What is the chemical symbol for sodium?", "Na", ["So", "Sd", "N"]), ("What is the chemical symbol for potassium?", "K", ["P", "Po", "Pt"]),
 ("What is the chemical symbol for iron?", "Fe", ["Ir", "I", "Fr"]), ("What is the chemical symbol for gold?", "Au", ["Ag", "Go", "Gd"]),
 ("What is the capital of Australia?", "Canberra", ["Sydney", "Melbourne", "Perth"]), ("What is the capital of Canada?", "Ottawa", ["Toronto", "Montreal", "Vancouver"]),
 ("What is the capital of Turkey?", "Ankara", ["Istanbul", "Izmir", "Antalya"]), ("What is the capital of Brazil?", "Brasilia", ["Rio de Janeiro", "Sao Paulo", "Salvador"]),
 ("Which planet is closest to the Sun?", "Mercury", ["Venus", "Mars", "Earth"]), ("Which planet has the most mass?", "Jupiter", ["Saturn", "Neptune", "Earth"]),
 ("What is the SI unit of electrical resistance?", "ohm", ["volt", "ampere", "watt"]), ("What is the SI unit of force?", "newton", ["joule", "pascal", "watt"]),
 ("What is the SI unit of power?", "watt", ["joule", "newton", "volt"]), ("What is the SI unit of pressure?", "pascal", ["newton", "joule", "tesla"]),
 ("Which gas makes up most of Earth's atmosphere?", "nitrogen", ["oxygen", "carbon dioxide", "argon"]), ("Which organ pumps blood around the human body?", "heart", ["liver", "lung", "kidney"]),
 ("Which particle carries a negative electric charge?", "electron", ["proton", "neutron", "photon"]), ("What is the hardest natural material?", "diamond", ["quartz", "granite", "steel"]),
 ("Which data structure removes items in first-in, first-out order?", "queue", ["stack", "tree", "heap"]), ("Which data structure removes items in last-in, first-out order?", "stack", ["queue", "graph", "set"]),
 ("Who proposed the theory of general relativity?", "Einstein", ["Newton", "Bohr", "Maxwell"]), ("Who formulated the three laws of motion?", "Newton", ["Galileo", "Kepler", "Faraday"]),
 ("What is the freezing point of water in degrees Celsius?", "0", ["32", "100", "-10"]), ("How many bits are in one byte?", "8", ["4", "16", "10"]),
 ("Which metal is liquid at room temperature?", "mercury", ["lead", "tin", "zinc"]), ("What is the largest organ of the human body?", "skin", ["liver", "brain", "lung"]),
 ("Which element has atomic number 1?", "hydrogen", ["helium", "oxygen", "carbon"]), ("Which element has atomic number 6?", "carbon", ["oxygen", "nitrogen", "boron"]),
 ("What kind of bond shares electron pairs between atoms?", "covalent", ["ionic", "metallic", "hydrogen"]), ("Which logic gate outputs 1 only when both inputs are 1?", "AND", ["OR", "XOR", "NOR"]),
 ("Which part of a cell contains most of its DNA?", "nucleus", ["ribosome", "membrane", "cytoplasm"]), ("Which colour of visible light has the longest wavelength?", "red", ["blue", "green", "violet"]),
 ("What is the capital of Egypt?", "Cairo", ["Alexandria", "Giza", "Luxor"]), ("What is the capital of Kenya?", "Nairobi", ["Mombasa", "Kisumu", "Nakuru"]),
 ("Which vitamin does skin make in sunlight?", "D", ["A", "C", "K"]), ("Which blood cells carry oxygen?", "red", ["white", "platelet", "plasma"]),
 ("What is the SI unit of frequency?", "hertz", ["second", "metre", "radian"]), ("What is the SI unit of electric charge?", "coulomb", ["ampere", "volt", "farad"]),
 ("Which ocean is the largest?", "Pacific", ["Atlantic", "Indian", "Arctic"]), ("Which protocol is used to load web pages?", "HTTP", ["FTP", "SMTP", "SSH"])]

def _near(r, x, n=3):
    out = set()
    while len(out) < n:
        y = x + r.choice([-1, 1]) * r.choice([1, 2, 3, 5, 10]) * max(1, abs(x) // 10 if r.random() < .5 else 1)
        if y != x and y >= 0: out.add(y)
    return [str(v) for v in out]

def _sums(r):
    a, b, c = r.randint(3, 19), r.randint(3, 19), r.randint(2, 9); k = r.randrange(3)
    q, v = [(f"What is ({a} + {b}) × {c}?", (a + b) * c), (f"What is {a} × {c} − {b}?", a * c - b), (f"What is {a} + {b} × {c}?", a + b * c)][k]
    return q, str(v), _near(r, v)
def _physics(r):
    k = r.randrange(6)
    if k == 0: i, R = r.randint(2, 9), r.randint(3, 25); q, v = f"A current of {i} A flows through a {R} ohm resistor. What is the voltage across it, in volts?", i * R
    elif k == 1: m, a = r.randint(2, 30), r.randint(2, 9); q, v = f"A {m} kg mass accelerates at {a} m/s². What net force acts on it, in newtons?", m * a
    elif k == 2: s, t = r.randint(4, 30), r.randint(2, 12); q, v = f"A car travels at a steady {s} m/s for {t} seconds. How far does it go, in metres?", s * t
    elif k == 3: m, vv = 2 * r.randint(1, 10), r.randint(2, 9); q, v = f"What is the kinetic energy, in joules, of a {m} kg object moving at {vv} m/s?", m * vv * vv // 2
    elif k == 4: V, i = r.randint(5, 24), r.randint(2, 9); q, v = f"A device draws {i} A from a {V} V supply. How much power does it use, in watts?", V * i
    else: m, h = r.randint(2, 20), r.randint(2, 15); q, v = f"How much potential energy, in joules, does a {m} kg object gain when lifted {h} m? Take g as 10 m/s².", m * 10 * h
    return q, str(v), _near(r, v)
def _code(r):
    k = r.randrange(4)
    if k == 0: n, s = r.randint(3, 6), r.randint(1, 4); src = f"x = {s}\nfor i in range({n}):\n    x = x + i\nprint(x)"
    elif k == 1: a, b = r.randint(2, 5), r.randint(2, 4); src = f"x = 1\nfor i in range({b}):\n    x = x * {a}\nprint(x)"
    elif k == 2: xs = [r.randint(1, 9) for _ in range(5)]; t = r.randint(3, 6); src = f"xs = {xs}\nn = 0\nfor v in xs:\n    if v > {t}:\n        n = n + v\nprint(n)"
    else: a, b = r.randint(10, 40), r.randint(3, 7); src = f"a = {a}\nb = {b}\nwhile a > b:\n    a = a - b\nprint(a)"
    import io, contextlib; buf = io.StringIO()
    with contextlib.redirect_stdout(buf): exec(src, {})
    v = int(buf.getvalue()); return f"What does this Python program print?\n{src}", str(v), _near(r, v)
def _logic(r):
    names = r.sample(["Asha", "Ben", "Chen", "Dita", "Emre", "Faye", "Goran", "Hana"], 4); order = names[:]   # tallest first
    clues = [f"{order[i]} is taller than {order[i + 1]}." for i in range(3)]; r.shuffle(clues); k = r.randrange(3)
    q = ["Who is the tallest?", "Who is the shortest?", "Who is the second tallest?"][k]; ans = [order[0], order[3], order[1]][k]
    return " ".join(clues) + " " + q, ans, [n for n in names if n != ans]

def build(n=40):
    out = []
    for kind in ("recall", "sums", "physics", "code", "logic"):
        for i in range(n):
            r = random.Random(f"q/{kind}/{i}")
            q, ans, wrong = FACTS[i % len(FACTS)] if kind == "recall" else {"sums": _sums, "physics": _physics, "code": _code, "logic": _logic}[kind](r)
            opts = list(wrong); pos = i % 4; opts.insert(pos, ans)
            user = q + "\n" + "\n".join(f"{l}. {o}" for l, o in zip("ABCD", opts)) + "\nAnswer:"
            out.append(dict(id=f"{kind}-{i}", kind=kind, system=SYSTEM, user=user, answer="ABCD"[pos]))
    return out

if __name__ == "__main__":
    it = build(); print(len(it))
    for x in it[::41]: print("-" * 40, x["id"], x["answer"]); print(x["user"])
