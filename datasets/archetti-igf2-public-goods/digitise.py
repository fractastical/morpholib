#!/usr/bin/env python3
"""Read the numbers of Archetti, Ferraro & Christofori (2015) off the published figures.

Source: Archetti M, Ferraro DA, Christofori G (2015) PNAS 112(6):1833-1838,
doi:10.1073/pnas.1414653112, PMC4330744. The paper has no reuse licence and deposits no raw
data (see SOURCES.json, "raw_data_check"), so every measured value the model is compared with
exists only as a drawing. This script reads those drawings.

The figure files are NOT in this repository. They are loaded from a cache directory
(default: ./cache, git-ignored) and each is checked against the SHA-256 recorded in
SOURCES.json; a missing or changed file is refused. To fill the cache:

    cd datasets/archetti-igf2-public-goods/cache
    B=https://cdn.ncbi.nlm.nih.gov/pmc/blobs/d7b8/4330744
    curl -O $B/5fba40913102/pnas.1414653112fig01.jpg   # and fig02..fig05, URLs in SOURCES.json
    # SI PDF: https://pmc.ncbi.nlm.nih.gov/articles/instance/4330744/bin/pnas.201414653SI.pdf
    #   (served behind a browser check: open it in a browser and save it)
    swift ../render.swift pnas.201414653SI.pdf 6 hi     # page images for Fig. S1 (macOS PDFKit)

Usage:  python digitise.py [--cache DIR] [--out reference.json]

Reading-error rule (pre-registered, prereg.json "reading_error_rule"): every value read off a
bitmap carries an assumed error of 2 % of the plotted span of its axis, or 2 pixels if larger.
Each reading below records the pixel coordinates used.

Nothing here is a measurement by this project: these are readings of somebody else's plot.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
Image.MAX_IMAGE_PIXELS = None


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_sources():
    with open(os.path.join(HERE, 'SOURCES.json')) as f:
        return {s['cache_name']: s for s in json.load(f)['files'] if s.get('cache_name')}


def open_checked(cache, name, sources):
    path = os.path.join(cache, name)
    if not os.path.exists(path):
        sys.exit(f'missing cached file {path}; see the header of digitise.py')
    want = sources[name]['sha256']
    got = sha256(path)
    if got != want:
        sys.exit(f'REFUSED: {name} has SHA-256 {got}, SOURCES.json records {want}')
    return path


def rgb(path):
    return np.asarray(Image.open(path).convert('RGB')).astype(int)


def runs(idx):
    idx = np.asarray(idx)
    if len(idx) == 0:
        return []
    return [(int(r[0]), int(r[-1])) for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)]


def disc(r):
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


def err(span_units, px_per_unit):
    """Assumed reading error: 2 % of the axis span or 2 px, whichever is larger (in axis units)."""
    return float(max(0.02 * span_units, 2.0 / px_per_unit))


# ---------------------------------------------------------------------------------------------
# Fig. S1: growth rate of -/- cells against exogenous IGF-II (log axis), mean and SD
# ---------------------------------------------------------------------------------------------
def fig_s1(cache, sources):
    pdf = open_checked(cache, 'pnas.201414653SI.pdf', sources)
    page = os.path.join(cache, 'hi', 'si_page2.png')
    if not os.path.exists(page):
        import subprocess
        os.makedirs(os.path.join(cache, 'hi'), exist_ok=True)
        subprocess.run(['swift', os.path.join(HERE, 'render.swift'), pdf, '6', os.path.join(cache, 'hi')], check=True)
    ORIGIN = (947, 2348)
    SIZE = (1649, 1268)
    im = Image.open(page).convert('RGB').crop((ORIGIN[0], ORIGIN[1], ORIGIN[0] + SIZE[0], ORIGIN[1] + SIZE[1]))
    a = np.asarray(im).astype(int)
    dark = a.sum(2) / 3 < 128
    cs, rs = dark.sum(0), dark.sum(1)
    fc = runs([c for c in range(a.shape[1]) if cs[c] > 600])
    fr = runs([r for r in range(a.shape[0]) if rs[r] > 900])
    assert len(fc) == 2 and len(fr) == 2, ('Fig. S1 frame not found', fc, fr)
    left, right, top, bottom = fc[0][1], fc[1][0], fr[0][1], fr[1][0]
    # inward ticks: dark runs just inside the left frame (y) and just above the bottom frame (x)
    yt = [(r0 + r1) / 2 for r0, r1 in runs(np.where(dark[top + 3:bottom - 2, left + 4])[0] + top + 3)]
    xt = [(c0 + c1) / 2 for c0, c1 in runs(np.where(dark[bottom - 4, left + 3:right - 2])[0] + left + 3)]
    # dots: discs that survive an opening with a radius-8 disc
    op = ndi.binary_opening(dark[top + 3:bottom - 2, left + 3:right - 2], structure=disc(8))
    lab, n = ndi.label(op)
    dots = []
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        dots.append((xs.mean() + left + 3, ys.mean() + top + 3))
    dots.sort()
    assert len(dots) == 7, ('Fig. S1: expected 7 dots', dots)
    # the y ticks that sit at the labels 0, 5, 10, 15, 20 are the five lowest-density ones: use the
    # tick rows nearest to the rows of the printed labels (label rows found from the glyph column)
    # Simpler and checked by eye: the labelled ticks are equally spaced; take the longest ticks.
    tick_len = []
    for r in yt:
        row = int(round(r))
        c = left + 3
        while dark[row, c]:
            c += 1
        tick_len.append(c - left - 3)
    major = [r for r, L in zip(yt, tick_len) if L >= max(tick_len) - 2]
    major.sort()
    return {'a': a, 'dark': dark, 'frame': [left, right, top, bottom], 'yticks_all': yt, 'ytick_len': tick_len,
            'yticks_major': major, 'xticks': xt, 'dots': dots, 'origin': ORIGIN}


def read_s1(cache, sources):
    g = fig_s1(cache, sources)
    dark = g['dark']
    left, right, top, bottom = g['frame']
    major = g['yticks_major']           # tick rows found on the left frame, top to bottom: 20, 15 and 0
    assert len(major) == 3, ('Fig. S1: expected the ticks 20, 15 and 0', major, g['yticks_all'], g['ytick_len'])
    px_per_unit = (major[-1] - major[0]) / 20.0
    assert abs((major[1] - major[0]) / 5.0 - px_per_unit) < 0.2, 'Fig. S1: the ticks 20, 15, 0 are not on one linear scale'
    val = lambda row: (major[-1] - row) / px_per_unit
    conc = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    out = []
    for (cx, cy), C in zip(g['dots'], conc):
        col = int(round(cx))
        rows = np.where(dark[top + 3:bottom - 2, col])[0] + top + 3
        rr = [r for r in runs(rows) if r[0] <= cy <= r[1]][0]      # error bar through the dot
        out.append({'igf2_ng_per_ml': C, 'growth_rate': round(val(cy), 3), 'sd_upper': round(val(rr[0] + 0.5) - val(cy), 3),
                    'sd_lower': round(val(cy) - val(rr[1] - 0.5), 3),
                    'pixel': {'dot_col': round(cx, 1), 'dot_row': round(cy, 1), 'bar_top_row': rr[0], 'bar_bottom_row': rr[1]}})
    span = val(top) - val(bottom)
    return {'figure': 'Fig. S1', 'what': 'growth rate of pure -/- cultures against exogenous IGF-II; dot = mean, bar = SD as drawn (the SI caption says error bars are SD; n per point is not stated)',
            'x_axis': 'IGF-II, ng/mL, logarithmic, 0.001 to 1000', 'y_axis': 'growth rate (relative change in cell density; no unit given)',
            'calibration': {'crop_origin_in_page2_render_at_scale_6': list(g['origin']), 'y_tick_rows_20_15_0': [round(r, 1) for r in major],
                            'px_per_unit': round(px_per_unit, 3), 'x_tick_cols': [round(c, 1) for c in g['xticks']], 'frame_left_right_top_bottom': g['frame']},
            'axis_span_units': round(span, 2), 'reading_error': round(err(span, px_per_unit), 3), 'points': out}


# ---------------------------------------------------------------------------------------------
# Fig. 3C: +/+ frequency at day 1 and day 5 for 11 initial frequencies x 11 media
# ---------------------------------------------------------------------------------------------
X1 = [76.5, 138.5, 200.0, 262.0, 323.5, 385.5, 448.0, 509.0, 570.0, 631.5, 717.0]     # day-1 dot columns
X5 = [104.0, 166.0, 227.0, 289.5, 351.0, 413.0, 475.0, 536.0, 597.5, 658.5, 745.0]    # day-5 dot columns
MEDIA = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '5+IGF-II']               # % FBS


def read_3c(cache, sources):
    im = rgb(open_checked(cache, 'pnas.1414653112fig03.jpg', sources))
    R, G, B = im[:, :, 0], im[:, :, 1], im[:, :, 2]
    gray = im.sum(2) / 3
    # axis: inward ticks on the first panel's left frame; top tick = 1, bottom tick = 0
    fcol = [c for c in range(40, 75) if (gray[545:890, c] < 100).sum() > 300]
    assert fcol, 'Fig. 3C: left frame of the first panel not found'
    tick_rows = [(a + b) / 2 for a, b in runs(np.where(gray[547:887, fcol[-1] + 3] < 140)[0] + 547)]   # between the frame edges
    assert len(tick_rows) == 6, ('Fig. 3C: expected 6 y ticks', tick_rows)
    Y1, Y0 = tick_rows[0], tick_rows[-1]
    fq = lambda row: (Y0 - row) / (Y0 - Y1)
    red = (R > 150) & (G < 95) & (B < 95)
    blue = (B > 150) & (R < 95) & (G < 95)
    lred = ndi.maximum_filter(((R - B > 18) & (R - G > 18)).astype(float), size=(3, 1))
    lblue = ndi.maximum_filter(((B - R > 18) & (B - G > 18)).astype(float), size=(3, 1))
    white = (R > 232) & (G > 232) & (B > 232)

    def dots(mask, xc):
        lab, n = ndi.label(mask[540:896, int(xc) - 5:int(xc) + 7])
        out = []
        for k in range(1, n + 1):
            ys, xs = np.where(lab == k)
            if len(ys) >= 5:
                out.append(ys.mean() + 540)
        return out

    conditions = []
    for p, medium in enumerate(MEDIA):
        d1 = sorted([(y, 'red') for y in dots(red, X1[p])] + [(y, 'blue') for y in dots(blue, X1[p])])
        d5 = {'red': dots(red, X5[p]), 'blue': dots(blue, X5[p])}
        assert len(d1) == 11, (f'Fig. 3C panel {medium}: expected 11 day-1 dots', len(d1))
        for y1, colour in d1:
            lm = lred if colour == 'red' else lblue
            ts = np.linspace(0.18, 0.82, 40)
            cand = np.arange(545.0, 890.0, 0.5)
            score = []
            for ye in cand:
                xs = X1[p] + ts * (X5[p] - X1[p])
                ys = y1 + ts * (ye - y1)
                score.append(lm[np.round(ys).astype(int), np.round(xs).astype(int)].mean())
            score = np.array(score)
            best = cand[score >= score.max() - 1e-9]
            line_end = float(best.mean())
            near = [d for d in d5[colour] if abs(d - line_end) <= 4.0]
            y5 = min(near, key=lambda d: abs(d - line_end)) if near else line_end
            # quartile box: non-white vertical run through the day-5 point, beside the dot
            tops, bots = [], []
            for dx in (-7, -6, 6, 7):
                c = int(round(X5[p])) + dx
                r = int(round(y5))
                if white[r, c]:
                    continue
                t = r
                while not white[t - 1, c]:
                    t -= 1
                b = r
                while not white[b + 1, c]:
                    b += 1
                tops.append(t)
                bots.append(b)
            if tops:
                q75, q25 = fq(np.median(tops) - 0.5), fq(np.median(bots) + 0.5)
            else:
                q75 = q25 = fq(y5)
            conditions.append({'medium_pct_fbs': medium, 'line_colour': colour, 'initial': round(fq(y1), 4), 'final': round(fq(y5), 4),
                               'q25': round(min(q25, fq(y5)), 4), 'q75': round(max(q75, fq(y5)), 4), 'line_score': round(float(score.max()), 2),
                               'pixel': {'day1_col': X1[p], 'day1_row': round(y1, 1), 'day5_col': X5[p], 'line_end_row': round(line_end, 1),
                                         'day5_row': round(y5, 1), 'snapped_to_dot': bool(near)}})
    span_px = Y0 - Y1
    return {'figure': 'Fig. 3C', 'what': '+/+ frequency after 1 and 5 days of co-culture, 11 initial frequencies in each of 11 media; dot = central value as drawn, box = 25 % and 75 % quartiles (caption); the number of replicates is not stated',
            'y_axis': 'fraction of +/+ cells, 0 to 1',
            'calibration': {'row_of_1': Y1, 'row_of_0': Y0, 'tick_rows': tick_rows, 'day1_dot_cols': X1, 'day5_dot_cols': X5},
            'axis_span_units': 1.0, 'reading_error': round(err(1.0, span_px), 4),
            'method': 'each day-1 dot is followed along its line (pale red or pale blue pixels) to the day-5 column; the end row is snapped to the nearest saturated dot of the same colour within 4 px; the box is the non-white vertical run through that point 6-7 px beside the dot',
            'known_defects': ['where two day-5 boxes overlap the run joins them, so both conditions get the joined box (wider than drawn for each)',
                              'the central dot is used as the central value; a median line cannot be told from the dot at this resolution'],
            'conditions': conditions}


# ---------------------------------------------------------------------------------------------
# Fig. 3B: gain curve (benefit difference) and rest points for c = 0.05, 0.2, 0.4
# ---------------------------------------------------------------------------------------------
def read_3b(cache, sources):
    im = rgb(open_checked(cache, 'pnas.1414653112fig03.jpg', sources))
    gray = im.sum(2) / 3
    neutral = (im.max(2) - im.min(2)) < 30
    dark = (gray < 80) & neutral
    sub = dark[0:400, 500:771]
    fc = runs([c + 500 for c in range(271) if sub[:, c].sum() > 150])
    fr = runs([r for r in range(400) if sub[r].sum() > 120])
    XL, XR = (fc[0][0] + fc[0][1]) / 2, (fc[1][0] + fc[1][1]) / 2
    YB = (fr[1][0] + fr[1][1]) / 2
    # y scale from the filled circles on the left frame at the dashed cost lines c = 0.2 and c = 0.4 is circular;
    # instead use the frame: the label 0 sits at the bottom frame, the label 0.4 at the c = 0.4 dashed line.
    blk = (gray < 70)[0:372, 545:745]
    op = ndi.binary_opening(blk, structure=disc(3))
    lab, n = ndi.label(op)
    filled = []
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        filled.append((float(ys.mean()), float(xs.mean() + 545)))
    filled.sort()
    # the uppermost filled circle sits on the left frame at the level labelled 0.4
    y04 = filled[0][0]
    px_per_unit = (YB - y04) / 0.4
    fx = lambda c: (c - XL) / (XR - XL)
    fy = lambda r: (YB - r) / px_per_unit
    circles = [{'kind': 'filled (stable)', 'x': round(fx(c), 3), 'level': round(fy(r), 3), 'pixel': {'row': round(r, 1), 'col': round(c, 1)}} for r, c in filled]
    ring = (gray < 120)[0:372, 545:745]
    holes = ndi.binary_fill_holes(ring) & ~ring
    lab2, n2 = ndi.label(holes)
    for k in range(1, n2 + 1):
        ys, xs = np.where(lab2 == k)
        if 60 <= len(xs) <= 120 and xs.max() - xs.min() < 14 and ys.max() - ys.min() < 14:
            r, c = float(ys.mean()), float(xs.mean() + 545)
            circles.append({'kind': 'open (unstable)', 'x': round(fx(c), 3), 'level': round(fy(r), 3), 'pixel': {'row': round(r, 1), 'col': round(c, 1)}})
    # the curve: dark pixels that are not a circle, a dashed cost line or the frame; followed column by column from
    # its peak (the highest dark pixel below the c = 0.4 line) to the left and to the right
    d2 = gray < 100
    allc = filled + [(c['pixel']['row'], c['pixel']['col']) for c in circles if c['kind'].startswith('open')]
    for r, c in allc:
        rr, cc = np.ogrid[0:d2.shape[0], 0:d2.shape[1]]
        d2 = d2 & ~(((rr - r) ** 2 + (cc - c) ** 2) <= 10 ** 2)
    for r in sorted({round(r) for r, c in allc}):
        d2[int(r) - 2:int(r) + 3, :] = False
    cols = list(range(int(XL) + 6, int(XL) + 115, 6))
    cand = {c: [(a + b) / 2 for a, b in runs(np.where(d2[40:350, c])[0] + 40)] for c in cols}
    peak_col = min((c for c in cols if cand[c] and fx(c) < 0.3), key=lambda c: min(cand[c]))
    rows = {peak_col: min(cand[peak_col])}
    for seq in ([c for c in cols if c > peak_col], [c for c in reversed(cols) if c < peak_col]):
        prev = rows[peak_col]
        for c in seq:
            ok = [r for r in cand[c] if prev - 3 <= r <= prev + 45]
            if not ok:
                continue
            prev = rows[c] = min(ok, key=lambda r: abs(r - prev))
    curve = [{'x': round(fx(c), 3), 'gain': round(fy(rows[c]), 3), 'pixel': {'col': c, 'row': round(rows[c], 1)}} for c in sorted(rows)]
    return {'figure': 'Fig. 3B', 'what': "the paper's own model curve: benefit difference (gain from switching) against the fraction of +/+ cells, with rest points at the costs c = 0.05, 0.2 and 0.4 (a drawing of a model, not a measurement)",
            'calibration': {'col_of_0': XL, 'col_of_1': XR, 'row_of_0': YB, 'row_of_0.4': round(y04, 1), 'px_per_unit': round(px_per_unit, 1),
                            'assumed': 'the level labelled 0.4 is the row of the filled circle on the dashed line c = 0.4'},
            'reading_error_x': round(err(1.0, XR - XL), 3), 'reading_error_gain': round(err(0.4, px_per_unit), 4),
            'circles': circles, 'curve': curve}


# ---------------------------------------------------------------------------------------------
# Fig. 2: long-term trajectories at 10 %, 5 % and 1 % FBS (five seeding ratios, by colour)
# ---------------------------------------------------------------------------------------------
def hue_sat(px):
    import colorsys
    h, sv, _ = colorsys.rgb_to_hsv(px[0] / 255.0, px[1] / 255.0, px[2] / 255.0)
    return h * 360.0, sv


def read_2(cache, sources):
    im = rgb(open_checked(cache, 'pnas.1414653112fig02.jpg', sources))
    gray = im.sum(2) / 3
    sat = im.max(2) - im.min(2)
    darkn = (gray < 110) & (sat < 40)
    ink = im.min(2) < 225
    TOP, BOT = 22.0, 205.0            # frame rows; ASSUMED to be the levels 1 and 0 (the panels carry no ticks)
    fq = lambda row: (BOT - row) / (BOT - TOP)
    panels = [('10', 34, 218), ('5', 263, 446), ('1', 491, 675)]
    names = ['green', 'yellow', 'pink', 'purple', 'blue']     # seeding ratios from the highest to the lowest start
    out = []
    for name, xl, xr in panels:
        assert darkn[30:200, xl].mean() > 0.8, ('Fig. 2 left frame', name)
        st = runs(np.where(ink[23:205, xl + 2])[0] + 23)
        assert len(st) == 5, ('Fig. 2: expected five starting points', name, st)
        starts, hues = [], []
        for a, b in st:
            px = im[a:b + 1, xl + 3]
            k = int(px.sum(1).argmin())
            hues.append(hue_sat(px[k])[0])
            starts.append((a + b) / 2)

        def group(px):
            h, sv = hue_sat(px)
            if sv < 0.15:
                return None, h, sv
            dist = [min(abs(h - g), 360 - abs(h - g)) for g in hues]
            return names[int(np.argmin(dist))], h, sv

        ends = {}
        for c in (xr - 4, xr - 3, xr - 2):
            col = []
            for a, b in runs(np.where(ink[23:205, c])[0] + 23):
                px = im[a:b + 1, c]
                k = int((px.max(1) - px.min(1)).argmax())
                gname, h, sv = group(px[k])
                col.append({'value': round(fq((a + b) / 2), 3), 'top': round(fq(a - 0.5), 3), 'bottom': round(fq(b + 0.5), 3), 'width_px': b - a + 1,
                            'hue_deg': round(h), 'saturation': round(sv, 2), 'seeding_group_by_hue': gname, 'rows': [a, b]})
            ends[c] = col
        primary = ends[xr - 3]
        surv = [e for e in primary if e['value'] >= 0.05]
        out.append({'pct_fbs': name, 'frame_cols': [xl, xr], 'days': [0, 42],
                    'starts': [{'seeding_group': n, 'value': round(fq(r), 3), 'hue_deg': round(h), 'pixel': {'col': xl + 2, 'row': r}} for n, r, h in zip(names, starts, hues)],
                    'end_runs_at_col': {str(c): v for c, v in ends.items()}, 'primary_end_col': xr - 3,
                    'n_runs_ending_below_0.05': len(primary) - len(surv),
                    'surviving_end_max': max(e['value'] for e in surv) if surv else None,
                    'surviving_end_min': min(e['value'] for e in surv) if surv else None})
    return {'figure': 'Fig. 2', 'what': '+/+ frequency over 42 days in mixed cultures seeded at five ratios (one colour each, about four replicate lines per colour), at 10 %, 5 % and 1 % FBS',
            'calibration': {'row_of_1': TOP, 'row_of_0': BOT, 'assumed': 'the top and bottom frame edges are the levels 1 and 0 (the labels 1 and 0 sit at the frame corners; there are no tick marks)'},
            'axis_span_units': 1.0, 'reading_error': round(err(1.0, BOT - TOP), 4),
            'method': 'start = centre of each of the five runs of line pixels 2 px inside the left frame; end = centres of the runs of line pixels 3 px inside the right frame (about day 41), cross-checked 2 and 4 px inside. Lines that touch at the end are one run, so single trajectories cannot all be told apart: only the highest and lowest surviving end and the hue of a run are used. The hue assigns a run to a seeding ratio only where the pixel is saturated enough (>= 0.15)',
            'panels': out}


# ---------------------------------------------------------------------------------------------
# Fig. 4A (model drawing: rest points, mean-fitness peak) and Fig. 4C (measured growth rates)
# ---------------------------------------------------------------------------------------------
def read_4(cache, sources):
    im = rgb(open_checked(cache, 'pnas.1414653112fig04.jpg', sources))
    gray = im.sum(2) / 3
    sat = im.max(2) - im.min(2)
    neutral = sat < 25
    XL, XR = 115.5, 733.0            # centres of the left (cols 115-116) and right (cols 732-734) frame lines
    assert (gray[60:420, 115:117] < 120).mean() > 0.9 and (gray[60:420, 732:735] < 120).mean() > 0.9, 'Fig. 4 frame columns'
    fx = lambda c: (c - XL) / (XR - XL)
    # panel A: grey vertical lines mark the two rest points
    g = (gray > 120) & (gray < 238) & neutral
    cs = g[60:420].sum(0)
    lines = [(a + b) / 2 for a, b in runs([c for c in range(118, 732) if cs[c] > 200])]
    assert len(lines) == 2, ('Fig. 4A: expected two grey vertical lines', lines)
    # black mean-fitness curve
    YT, YB = 44.5, 426.0
    dark = (gray < 90) & neutral
    curve = []
    for c in range(120, 730):
        rows = np.where(dark[48:423, c])[0] + 48
        if len(rows):
            curve.append((c, rows.mean()))
    curve = np.array(curve)
    i = int(np.argmin(curve[:, 1]))
    near = curve[curve[:, 1] <= curve[i, 1] + 1.0]
    plateau = (fx(near[:, 0].min()), fx(near[:, 0].max()))
    a_read = {'figure': 'Fig. 4A', 'what': "the paper's own model drawing at h = 0.2, s = 30, c = 0.2, n = 10 (legend): rest points and mean-fitness curve (a drawing of a model, not a measurement)",
              'calibration': {'col_of_0': XL, 'col_of_1': XR, 'frame_rows': [YT, YB]},
              'reading_error_x': round(err(1.0, XR - XL), 3),
              'rest_points': [{'kind': 'unstable (open circle)', 'x': round(fx(lines[0]), 4), 'pixel': {'col': lines[0]}},
                              {'kind': 'stable (filled circle)', 'x': round(fx(lines[1]), 4), 'pixel': {'col': lines[1]}}],
              'rest_point_method': 'position of the grey vertical line drawn through each circle',
              'mean_fitness_peak': {'x_plateau_centre': round((plateau[0] + plateau[1]) / 2, 3), 'x_highest_pixel': round(fx(curve[i, 0]), 3),
                                    'plateau_x_range_within_1px_of_top': [round(plateau[0], 3), round(plateau[1], 3)],
                                    'half_width': round((plateau[1] - plateau[0]) / 2, 3),
                                    'pixel': {'top_row': round(float(curve[i, 1]), 1), 'cols': [int(near[:, 0].min()), int(near[:, 0].max())]},
                                    'note': 'the curve is flat at its top: the columns whose curve row is within 1 px of the highest row span the plateau; its centre is the read peak and its half-width the assumed error of that reading (larger than the 2 % rule)'}}
    # panel C
    fr = runs([r for r in range(840, 1480) if (gray[r, 130:720] < 70).mean() > 0.8])
    CT, CB = (fr[0][0] + fr[0][1]) / 2, (fr[-1][0] + fr[-1][1]) / 2
    blk = (gray < 60)[int(CT) + 6:int(CB) - 5, 120:730]
    op = ndi.binary_opening(blk, structure=disc(4))
    lab, n = ndi.label(op)
    dots = []
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        dots.append((xs.mean() + 120, ys.mean() + int(CT) + 6))
    dots.sort()
    return a_read, {'frame_rows': [CT, CB], 'dots': dots, 'im': im, 'sat': sat, 'fx': fx}


def read_4c(c4):
    CT, CB = c4['frame_rows']
    sat = c4['sat']
    fx = c4['fx']
    # y axis: the only labels are 0 and 8, printed at the frame corners; there are no tick marks. ASSUMED: the bottom
    # frame edge is 0 and the top frame edge is 8 (as in Fig. 2). If instead the label centres mark the levels, every
    # value is about 5 % larger; orderings are unaffected.
    px_per_unit = (CB - CT) / 8.0
    fy = lambda r: (CB - r) / px_per_unit
    pts = []
    for c, r in c4['dots']:
        cc = int(round(c))
        ext = []
        for off in (-8, 8):
            idx = np.where(sat[int(CT) + 4:int(CB) - 3, cc + off] >= 25)[0] + int(CT) + 4
            rr = runs(idx)
            if not rr:
                continue
            # join the parts of one box that the white halo of the dot separates (gap <= 16 px)
            joined = [list(rr[0])]
            for a, b in rr[1:]:
                if a - joined[-1][1] <= 16:
                    joined[-1][1] = b
                else:
                    joined.append([a, b])
            run = min(joined, key=lambda q: 0 if q[0] - 3 <= r <= q[1] + 3 else min(abs(q[0] - r), abs(q[1] - r)))
            if min(abs(run[0] - r), abs(run[1] - r)) <= 12 or run[0] <= r <= run[1]:
                ext.append(run)
        if ext:
            t = float(np.median([e[0] for e in ext]))
            b = float(np.median([e[1] for e in ext]))
            q75, q25 = fy(t - 0.5), fy(b + 0.5)
        else:
            q75 = q25 = None
            t = b = None
        pts.append({'fraction_pp': round(fx(c), 3), 'growth_rate_mean': round(fy(r), 3), 'q25': None if q25 is None else round(q25, 3),
                    'q75': None if q75 is None else round(q75, 3), 'pixel': {'dot_col': round(c, 1), 'dot_row': round(r, 1), 'box_top_row': t, 'box_bottom_row': b}})
    return {'figure': 'Fig. 4C', 'what': 'growth rate of mixed cultures against the fraction of +/+ cells; black dot = mean, box = 25 % and 75 % quartiles (caption); serum level and number of replicates not stated in the caption',
            'calibration': {'row_of_8': CT, 'row_of_0': CB, 'px_per_unit': round(px_per_unit, 2), 'col_of_0': 115.5, 'col_of_1': 733.0,
                            'assumed': 'the top and bottom frame edges are the levels 8 and 0 (labels at the frame corners, no ticks); if the label centres mark the levels instead, values are about 5 % larger; orderings are unaffected'},
            'axis_span_units': 8.0, 'reading_error': round(err(8.0, px_per_unit), 3), 'reading_error_x': round(err(1.0, 618.0), 3), 'points': pts}


# ---------------------------------------------------------------------------------------------
# Fig. 1A: growth of pure +/+ and -/- cultures at 0, 10 and 50 ng/mL exogenous IGF-II
# ---------------------------------------------------------------------------------------------
def read_1a(cache, sources):
    im = rgb(open_checked(cache, 'pnas.1414653112fig01.jpg', sources))
    gray = im.sum(2) / 3
    sat = im.max(2) - im.min(2)
    ticks = [(a + b) / 2 for a, b in runs(np.where(gray[10:333, 108] < 90)[0] + 10)]
    assert len(ticks) == 3, ('Fig. 1A: expected the ticks 20, 15, 10', ticks)
    T20, T15, T10 = ticks

    def fy(r):
        if r <= T15:
            return 15 + (T15 - r) / (T15 - T20) * 5      # extrapolates above 20 with the 15-20 spacing
        return 10 + (T10 - r) / (T10 - T15) * 5          # extrapolates below 10 with the 10-15 spacing

    blk = (gray < 60)[10:333, 107:627]
    op = ndi.binary_opening(blk, structure=disc(3))
    lab, n = ndi.label(op)
    pts = []
    for k in range(1, n + 1):
        ys, xs = np.where(lab == k)
        c, r = xs.mean() + 107, ys.mean() + 10
        cc = int(round(c))
        ext, med = [], []
        for off in (-12, 12):
            idx = np.where(sat[10:333, cc + off] >= 60)[0] + 10
            rr = runs(idx)
            joined = [list(rr[0])]
            gaps = [[]]
            for a, b in rr[1:]:
                if a - joined[-1][1] <= 6:
                    gaps[-1].append((joined[-1][1] + a) / 2)
                    joined[-1][1] = b
                else:
                    joined.append([a, b])
                    gaps.append([])
            j = min(range(len(joined)), key=lambda q: 0 if joined[q][0] - 4 <= r <= joined[q][1] + 4 else min(abs(joined[q][0] - r), abs(joined[q][1] - r)))
            ext.append(joined[j])
            med += gaps[j]
        t = float(np.median([e[0] for e in ext]))
        b = float(np.median([e[1] for e in ext]))
        px = im[int(b) - 2, cc - 12]
        cell = '-/-' if px[0] > px[2] else '+/+'
        pts.append({'col': c, 'cell_type': cell, 'dot': round(fy(r), 2), 'median_line': round(fy(float(np.mean(med))), 2) if med else None,
                    'q25': round(fy(b + 0.5), 2), 'q75': round(fy(t - 0.5), 2),
                    'pixel': {'dot_col': round(c, 1), 'dot_row': round(r, 1), 'box_top_row': t, 'box_bottom_row': b,
                              'median_row': round(float(np.mean(med)), 1) if med else None}})
    pts.sort(key=lambda p: p['col'])
    assert len(pts) == 6, ('Fig. 1A: expected 6 boxes', len(pts))
    for p, conc in zip(pts, [0, 0, 10, 10, 50, 50]):
        p['igf2_ng_per_ml'] = conc
        del p['col']
    px_per_unit = (T10 - T20) / 10.0
    span = fy(8.5) - fy(335.5)
    return {'figure': 'Fig. 1A', 'what': 'growth rate of pure +/+ and -/- cultures (relative to day 1) at 0, 10 and 50 ng/mL exogenous IGF-II; box = 25 % and 75 % quartiles, pale line = median (caption), black dot = a central value drawn on the box (not named in the caption; taken to be the mean)',
            'calibration': {'tick_rows_20_15_10': ticks, 'px_per_unit_mean': round(px_per_unit, 2),
                            'note': 'the 20-15 and 15-10 tick spacings differ by 3.5 px in the published bitmap; values are interpolated piecewise'},
            'axis_span_units': round(span, 2), 'reading_error': round(err(span, px_per_unit), 3), 'points': pts}


# ---------------------------------------------------------------------------------------------
# Fig. 5C (simulated time course) and Fig. 5D (simulated equilibrium heat maps): the paper's own
# simulation output, not a measurement
# ---------------------------------------------------------------------------------------------
def read_5(cache, sources):
    im = rgb(open_checked(cache, 'pnas.1414653112fig05.jpg', sources))
    gray = im.sum(2) / 3
    sat = im.max(2) - im.min(2)
    # panel C, upper plot: frame rows 730.5 (1) and 891 (0), left frame col 100 (1 division per cell), right col 361 (1000)
    T, Bt = 730.5, 891.0
    assert ((gray[730] < 110) & (sat[730] < 40))[105:355].mean() > 0.8 and ((gray[891] < 110) & (sat[891] < 40))[105:355].mean() > 0.8, 'Fig. 5C frame rows'
    fy = lambda r: (Bt - r) / (Bt - T)
    teal = (im[:, :, 2] - im[:, :, 0]) > 15
    thick = (gray < 80) & teal                      # the thick average lines are the darkest teal
    ys, xs = np.where(thick[735:888, 320:347])
    starts = [fy((a + b) / 2) for a, b in runs(np.where(((im[:, :, 2] - im[:, :, 0]) > 25)[731:891, 102])[0] + 731)]
    c_read = {'figure': 'Fig. 5C (upper plot)', 'what': "the paper's own simulation: fraction of +/+ against divisions per cell (log axis, 1 to 1000); thick lines are averages of 10 runs. The caption gives no parameters for this panel; panel B's are d = 3, c = 0.02, h = 0.5, s = 20",
              'calibration': {'row_of_1': T, 'row_of_0': Bt, 'col_of_1_division': 100, 'col_of_1000_divisions': 361},
              'axis_span_units': 1.0, 'reading_error': round(err(1.0, Bt - T), 4),
              'plateau': {'value': round(fy(ys.mean() + 735), 3), 'range_of_thick_lines': [round(fy(ys.max() + 735), 3), round(fy(ys.min() + 735), 3)],
                          'pixel': {'cols': [320, 346], 'mean_row': round(float(ys.mean() + 735), 1)},
                          'x_range_divisions': [round(10 ** (3 * (320 - 100) / 261.0)), round(10 ** (3 * (346 - 100) / 261.0))],
                          'note': 'mean row of the darkest teal pixels (the thick averages of the curves that persist) over the last part of the time axis'},
              'starts_at_col_102': [round(s, 3) for s in starts],
              'starts_note': 'four starting fractions; the lowest start (about 0.2) goes to 0, the other three reach the plateau'}
    # panel D, three upper heat maps (fraction of +/+): rows h = 0.1 (top) to 0.9, columns c = 0.01 (left) to 0.1
    reg = sat[700:920, 480:570] > 40
    prow = runs(np.where(reg.sum(1) > 20)[0] + 700)[:3]
    reg2 = sat[700:920, 600:640] > 40
    by, bx = np.where(reg2)
    bt, bb, bc = by.min() + 700, by.max() + 700, (bx.min() + bx.max()) // 2 + 600
    bar = np.array([im[r, bc - 2:bc + 3].mean(0) for r in range(bt + 2, bb - 1)])
    barv = np.linspace(1, 0, len(bar))

    def frac(px):
        d = ((bar - np.array(px)) ** 2).sum(1)
        return float(barv[d.argmin()]), float(np.sqrt(d.min()))

    L, Rr = 500, 548
    maps = []
    for d, (t, b) in zip((1, 2, 3), prow):
        hh, ww = (b - t + 1) / 9.0, (Rr - L + 1) / 9.0
        grid = []
        for i in range(9):
            row = []
            for j in range(9):
                r0, c0 = t + (i + 0.5) * hh, L + (j + 0.5) * ww
                px = im[int(r0) - 1:int(r0) + 2, int(c0) - 1:int(c0) + 2].reshape(-1, 3).mean(0)
                f, dist = frac(px)
                row.append(round(f, 2))
            grid.append(row)
        maps.append({'d': d, 'panel_rows': [t, b], 'panel_cols': [L, Rr], 'fraction_pp': grid})
    d_read = {'figure': 'Fig. 5D (upper three maps)', 'what': "the paper's own simulation: fraction of +/+ at equilibrium on a 9 x 9 grid of h (rows, 0.1 at the top to 0.9) and c (columns, 0.01 at the left to 0.1), for d = 1, 2, 3; colour read against the colour bar. The caption does not give s",
              'calibration': {'colour_bar_rows_1_to_0': [int(bt), int(bb)], 'colour_bar_col': int(bc)},
              'c_axis_ambiguity': 'nine columns between the labels 0.01 and 0.1: either c = 0.01, 0.02, ..., 0.09 (the label 0.1 being loose) or nine equal steps from 0.01 to 0.1 (0.01125 apart). Column 1 is c = 0.01 on both readings; column 2 is 0.02 or 0.021; column 5 is 0.05 or 0.055; column 9 is 0.09 or 0.1',
              'reading_error': 0.05,
              'reading_error_note': 'assumed: a colour match on a 5-px JPEG cell against a 90-px colour bar; larger than the 2 % rule',
              'maps': maps}
    return c_read, d_read


PAPER_VALUES = [
    # every number the model takes from the paper's text or legends (not read off a drawing)
    {'id': 'fig3_legend', 'value': {'h': 0.2, 's': 10, 'n': 30}, 'unit': 'h: fraction of group; s: dimensionless; n: cells', 'n': None,
     'kind': 'taken from the paper (illustrative model parameters, not measured)', 'source': 'legend of Fig. 3, PMC4330744',
     'claim': 'cancer-game-2015-igf2-public-goods-02'},
    {'id': 'fig4a_legend', 'value': {'h': 0.2, 's': 30, 'c': 0.2, 'n': 10}, 'unit': 'as above; c in units of the maximum benefit', 'n': None,
     'kind': 'taken from the paper (illustrative model parameters, not measured)', 'source': 'legend of Fig. 4A', 'claim': 'cancer-game-2015-igf2-public-goods-03'},
    {'id': 'fig4b_legend', 'value': {'h': [0.1, 0.2, 0.3, 0.4, 0.5], 's': 20, 'c': 0.4, 'n': 10}, 'unit': 'as above', 'n': None,
     'kind': 'taken from the paper (illustrative model parameters, not measured)', 'source': 'legend of Fig. 4B (h = 0.1 to 0.5; the five values are the light-to-dark curves, read as steps of 0.1)',
     'claim': 'cancer-game-2015-igf2-public-goods-03'},
    {'id': 'fig5b_legend', 'value': {'d': 3, 'c': 0.02, 'h': 0.5, 's': 20}, 'unit': 'd: edges', 'n': None,
     'kind': 'taken from the paper (simulation parameters)', 'source': 'legend of Fig. 5B; the legend gives no parameters for panels C and D',
     'claim': 'cancer-game-2015-igf2-public-goods-02'},
    {'id': 'network', 'value': {'N': 1000, 'mean_degree_stated': 6, 'mean_group_size_d1_stated': 7}, 'unit': 'nodes; edges per node; cells', 'n': None,
     'kind': 'taken from the paper', 'source': 'SI Materials and Methods, "Network Topology" and "Diffusion and Group Size"', 'claim': None},
    {'id': 'simulation_length', 'value': {'update_rounds': 1000000, 'averaged_over_final': 200000, 'runs': 10}, 'unit': 'update rounds; runs', 'n': None,
     'kind': 'taken from the paper', 'source': 'SI Materials and Methods, "Evolution in Spatially Structured Populations"; Fig. 5C axis "Division per cell" runs from 1 to 1000', 'claim': None},
    {'id': 'fig_s2_caption', 'value': {'beta_selection': 1, 'Z': 1000, 'd': 3, 'c': 0.02}, 'unit': 'dimensionless; cells; edges', 'n': None,
     'kind': 'taken from the paper', 'source': 'caption of Fig. S2', 'claim': None},
    {'id': 'experiment_design', 'value': {'serum_pct_fbs_fig3c': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 'added_igf2_ng_per_ml': 100, 'coculture_days_fig3c': 5,
                                          'days_fig2': 42, 'serum_pct_fbs_fig2': [10, 5, 1], 'maintenance_serum_pct_fbs': 10, 'cells_plated_per_well': 30000},
     'unit': '% FBS; ng/mL; days; cells', 'n': 'number of replicates per condition is not stated in the captions',
     'kind': 'taken from the paper (measured design values)', 'source': 'main text, captions of Figs. 2 and 3, Materials and Methods',
     'claim': 'cancer-game-2015-igf2-public-goods-01'},
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cache', default=os.path.join(HERE, 'cache'))
    ap.add_argument('--out', default=os.path.join(HERE, 'reference.json'))
    args = ap.parse_args()
    sources = load_sources()
    a4, c4 = read_4(args.cache, sources)
    c5, d5 = read_5(args.cache, sources)
    readings = {'kind': 'read off figure',
                'reading_error_rule': '2 % of the plotted span of the axis or 2 px, whichever is larger; exceptions are stated in the reading',
                'generated_by': 'datasets/archetti-igf2-public-goods/digitise.py',
                'image_sha256': {k: v['sha256'] for k, v in sources.items()},
                'fig_s1': read_s1(args.cache, sources), 'fig_1a': read_1a(args.cache, sources), 'fig_2': read_2(args.cache, sources),
                'fig_3b': read_3b(args.cache, sources), 'fig_3c': read_3c(args.cache, sources), 'fig_4a': a4, 'fig_4c': read_4c(c4),
                'fig_5c': c5, 'fig_5d': d5}
    out = {'model': 'archetti-igf2-public-goods',
           'source': 'Archetti M, Ferraro DA, Christofori G (2015) PNAS 112(6):1833-1838, doi:10.1073/pnas.1414653112, PMC4330744',
           'what_this_is': 'Every number the model is compared with or takes from the paper. "paper_values" are stated in the text or a legend. "readings" are read off the published figures by digitise.py, each with pixel coordinates and an assumed reading error; none is a measurement by this project, and the second kind are drawings of the authors\' model or simulation where the reading says so.',
           'specimens': 'none. The paper deposits no raw data and no repository holds any (SOURCES.json, raw_data_check).',
           'paper_values': PAPER_VALUES, 'readings': readings}
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1)
        f.write('\n')
    digest = sha256(args.out)
    # record the hash of the built file so that the model script can refuse a changed copy
    sp = os.path.join(HERE, 'SOURCES.json')
    with open(sp) as f:
        src = json.load(f)
    src['built_files'] = [b for b in src.get('built_files', []) if b['name'] != os.path.basename(args.out)]
    src['built_files'].append({'name': os.path.basename(args.out), 'sha256': digest, 'bytes': os.path.getsize(args.out),
                               'built_by': 'digitise.py from the cached figure files listed above'})
    with open(sp, 'w') as f:
        json.dump(src, f, indent=1)
        f.write('\n')
    print('wrote', args.out, digest)


if __name__ == '__main__':
    main()
