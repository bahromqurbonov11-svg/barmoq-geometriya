"""Tayyor iqtisodiy modellar. Koordinatalar 0..1, boshi chap pastda."""
import numpy as np

X0, Y0, W, H = 260, 630, 900, 520  # oqlar joylashuvi (ekran pikseli)


def to_screen(u, v):
    return np.c_[X0 + np.asarray(u) * W, Y0 - np.asarray(v) * H].astype(float)


def curve(label, f, a, b, color, role=None, n=120):
    u = np.linspace(a, b, n)
    return dict(kind="curve", pts=to_screen(u, f(u)), label=label,
                color=color, role=role)


def segment(label, p, q, color, role=None):
    u = np.linspace(p[0], q[0], 80)
    v = np.linspace(p[1], q[1], 80)
    return dict(kind="curve", pts=to_screen(u, v), label=label,
                color=color, role=role)


BLUE, RED, GREEN, ORANGE = (230, 120, 30), (60, 60, 230), (60, 160, 40), (0, 140, 255)


def supply_demand():
    return ("P (narx)", "Q (miqdor)", "Talab va taklif",
            [segment("D", (0, .9), (.9, 0), BLUE, "D"),
             segment("S", (0, .1), (.85, .95), RED, "S")])


def laffer():
    return ("T (soliq tushumi)", "t (stavka, %)", "Lafer egri chizigi (sxema)",
            [curve("Lafer", lambda u: 3.4 * u * (1 - u), 0, 1, RED),
             segment("t*", (.5, 0), (.5, .85), GREEN)])


def ppf():
    return ("Y tovar", "X tovar", "Ishlab chiqarish imkoniyatlari",
            [curve("PPF", lambda u: .85 * np.sqrt(np.clip(1 - (u / .85) ** 2, 0, 1)),
                   0, .85, BLUE, n=300)])


def costs():
    def s(f):  # q: 0..5, xarajat: 0..24
        return lambda u: f(u * 5) / 24
    return ("Xarajat", "Q", "Xarajat egri chiziqlari",
            [curve("MC", s(lambda q: 3 * q ** 2 - 12 * q + 15), .04, .94, RED),
             curve("ATC", s(lambda q: q ** 2 - 6 * q + 15 + 8 / q), .12, 1, BLUE),
             curve("AVC", s(lambda q: q ** 2 - 6 * q + 15), .04, 1, GREEN)])


def ad_as():
    return ("P (narxlar darajasi)", "Y (real YaIM)", "AD - AS modeli",
            [segment("AD", (.1, .9), (.9, .1), BLUE, "D"),
             segment("SRAS", (.1, .1), (.9, .9), RED, "S"),
             segment("LRAS", (.5, 0), (.5, .95), GREEN)])


def lorenz():
    return ("Daromad ulushi", "Aholi ulushi", "Lorens egri chizigi",
            [dict(segment("Tenglik", (0, 0), (.9, .95), GREEN), at=40),
             dict(curve("Lorens", lambda u: .95 * (u / .9) ** 2.4, 0, .9, RED), at=85),
             segment("", (.9, 0), (.9, .95), (130, 130, 130))])


def consumer():
    return ("Y tovar", "X tovar", "Byudjet va befarqlik",
            [segment("Byudjet", (0, .8), (.8, 0), BLUE),
             curve("U", lambda u: .16 / u, .19, .9, RED)])


def empty():
    return ("Y", "X", "Bosh oqlar", [])


MODELS = [("Talab-taklif", supply_demand), ("Lafer", laffer), ("PPF", ppf),
          ("Xarajatlar", costs), ("AD-AS", ad_as), ("Lorens", lorenz),
          ("Byudjet", consumer), ("Bosh oqlar", empty)]


def intersect(a, b):
    """Ikki siniq chiziqning birinchi kesishish nuqtasi yoki None."""
    p, r = a[:-1], np.diff(a, axis=0)
    q, s = b[:-1], np.diff(b, axis=0)
    den = r[:, None, 0] * s[None, :, 1] - r[:, None, 1] * s[None, :, 0]
    d = q[None, :, :] - p[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (d[..., 0] * s[None, :, 1] - d[..., 1] * s[None, :, 0]) / den
        u = (d[..., 0] * r[:, None, 1] - d[..., 1] * r[:, None, 0]) / den
    eps = 1e-9
    hit = np.argwhere((np.abs(den) > eps) & (t >= -eps) & (t <= 1 + eps)
                      & (u >= -eps) & (u <= 1 + eps))
    if not len(hit):
        return None
    i, j = hit[0]
    return p[i] + t[i, j] * r[i]


def extend(pts):
    """Siljitilgan togri chiziqni oqlargacha chozish (soha yopiq qolishi uchun)."""
    a, d = pts[0], pts[-1] - pts[0]
    lo, hi = -1e9, 1e9
    for k, (mn, mx) in enumerate([(X0, X0 + W * 1.04), (Y0 - H - 36, Y0)]):
        if abs(d[k]) > 1e-9:
            t1, t2 = sorted(((mn - a[k]) / d[k], (mx - a[k]) / d[k]))
            lo, hi = max(lo, t1), min(hi, t2)
    if hi - lo <= 0:
        return pts
    return a + np.linspace(lo, hi, len(pts))[:, None] * d
