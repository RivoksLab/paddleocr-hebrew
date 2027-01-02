"""Print order (left to right, as printed) to reading order, for one line of text.

The v2 reader writes what it sees from left to right. `reading` turns that into the order in
which the text is typed and stored. The rules follow Unicode's bidirectional algorithm (UAX #9)
for a line without direction marks; only the standard library is used.

A line with a Hebrew letter runs right to left; any other line is the same in both orders. The
algorithm is its own inverse, except where two reading orders print alike ("View34 543" and
"543 View34" in a Hebrew line): the picture can't tell those apart.
"""
import unicodedata

_PAIRS = {"(": ")", "[": "]", "{": "}"}
_MIRROR = str.maketrans("()[]{}<>«»≤≥‹›", ")(][}{><»«≥≤›‹")
_CLASS = {"R": "R", "AL": "R", "L": "L", "EN": "EN", "AN": "AN", "ES": "ES", "ET": "ET", "CS": "CS"}


def has_hebrew(text):
    return any("א" <= c <= "ת" for c in text)


def _side(kind):
    """Numbers count as right-to-left when neutral signs look at their neighbours."""
    return "R" if kind in ("EN", "AN", "R") else kind


def _brackets(units, kinds, base):
    """Rule N0: a pair of brackets takes the direction of what it holds."""
    open_, pairs = [], []
    for i, c in enumerate(units):
        if kinds[i] != "ON":
            continue
        if c in _PAIRS:
            open_.append((_PAIRS[c], i))
        elif c in _PAIRS.values():
            for k in range(len(open_) - 1, -1, -1):
                if open_[k][0] == c:
                    pairs.append((open_[k][1], i))
                    del open_[k:]
                    break
    for a, z in sorted(pairs):
        inner = {_side(kinds[i]) for i in range(a + 1, z)} & {"R", "L"}
        if base in inner:
            kinds[a] = kinds[z] = base
        elif inner:
            before = next((_side(kinds[i]) for i in range(a - 1, -1, -1)
                           if _side(kinds[i]) in ("R", "L")), base)
            kinds[a] = kinds[z] = before if before in inner else base


def display(text, rtl=True):
    """How a line looks in print, from left to right. rtl: the line's own direction."""
    units = []                                  # a letter and the marks on it stay together
    for c in text:
        if units and unicodedata.bidirectional(c) == "NSM":
            units[-1] += c
        else:
            units.append(c)
    n, level = len(units), int(rtl)
    base = "R" if rtl else "L"
    kinds = [_CLASS.get(unicodedata.bidirectional(u[0]), "ON") for u in units]

    for i in range(1, n - 1):                   # W4: one separator between two numbers
        if kinds[i] in ("ES", "CS") and kinds[i - 1] == kinds[i + 1] == "EN":
            kinds[i] = "EN"
    i = 0
    while i < n:                                # W5: signs such as % and ₪ next to a number
        j = i
        while j < n and kinds[j] == "ET":
            j += 1
        if j > i and ((i and kinds[i - 1] == "EN") or (j < n and kinds[j] == "EN")):
            kinds[i:j] = ["EN"] * (j - i)
        i = max(j, i + 1)
    kinds = ["ON" if k in ("ES", "ET", "CS") else k for k in kinds]
    strong = base
    for i in range(n):                          # W7: a number after a Latin letter belongs to it
        if kinds[i] in ("R", "L"):
            strong = kinds[i]
        elif kinds[i] == "EN" and strong == "L":
            kinds[i] = "L"
    _brackets(units, kinds, base)
    i = 0
    while i < n:                                # N1, N2: other signs go with their neighbours
        j = i
        while j < n and kinds[j] == "ON":
            j += 1
        if j > i:
            left = _side(kinds[i - 1]) if i else base
            right = _side(kinds[j]) if j < n else base
            kinds[i:j] = [left if left == right else base] * (j - i)
        i = max(j, i + 1)

    if rtl:
        levels = [1 if k == "R" else 2 for k in kinds]
    else:
        levels = [{"L": 0, "R": 1}.get(k, 2) for k in kinds]
    for i in range(n - 1, -1, -1):              # L1: spaces at the end of the line
        if not units[i].isspace():
            break
        levels[i] = level
    units = [u.translate(_MIRROR) if v % 2 else u for u, v in zip(units, levels)]
    order = list(range(n))
    for depth in range(max(levels, default=0), 0, -1):      # L2: turn runs round, deepest first
        i = 0
        while i < n:
            j = i
            while j < n and levels[order[j]] >= depth:
                j += 1
            if j > i:
                order[i:j] = order[i:j][::-1]
            i = max(j, i + 1)
    return "".join(units[i] for i in order)


def reading(printed):
    """Print order to reading order."""
    return display(printed, True) if has_hebrew(printed) else printed
