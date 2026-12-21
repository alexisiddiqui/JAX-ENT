"""Shared style + helpers for composite figures built from cropped panels of script-generated PNGs.

Plain module (needs only numpy, matplotlib, PIL); deliberately not imported by ``common.plotting.__init__``.

Encoded style defaults (``COMPOSITE_RC``, apply with ``matplotlib.rc_context``):
  * column titles 16, page title 13 (wrapped at ~110 displayed chars by ``wrap_title``: mathtext-aware, fixed phrases
    kept together), normal weight, mathtext for symbols; column titles can be centred on a feature of the cropped
    axes (``Geometry.frame_x``)
  * row labels: their OWN narrow gridspec column on the left, rotated 90 deg, bold 14 (never drawn over a tile)
  * every tile is cropped with identical geometry relative to its detected axes frame and resampled so that every
    axes frame has the same pixel size, so axes in the composite are identical; the source panel's own title is
    cropped off (``drop_title=True``) because the composite has column headers
  * the colour bar is cropped so its frame has the same height as the tiles' axes frames and sits at the same
    vertical offset in a cell of the tile height: it lines up with the axes (frame-aligned)
  * tick labels / legends >= 10 pt
  * ``display_name``: condition names shown with hyphens ("Tris_only" -> "Tris-only"); files are not renamed

Typical use::

    tiles, cbar = crop_panels(png, frame_px=(420, 400))
    fig, grid = composite_grid(nrows, columns=["tile"]*4 + ["cbar"], tile_aspect=geometry(...).aspect)
    ax = grid.ax(r, 0); show_tile(ax, tiles[0]); column_title(ax, "...")
    row_label(grid.label_ax(r), r"$\\mathbf{A}$  $\\Delta F_{\\mathrm{sel}}$")
"""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

COMPOSITE_RC = {
    "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "normal",
    "axes.labelsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "mathtext.fontset": "dejavusans",
    "figure.titlesize": 12, "figure.titleweight": "normal",
}
TITLE_FONTSIZE = 16       # column titles
LABEL_FONTSIZE = 14       # row labels
SUPTITLE_FONTSIZE = 13    # page title
DISPLAY_NAMES = {"Tris_only": "Tris-only"}


def display_name(s, mapping=None):
    """Display form of a condition name: explicit mapping first, else underscores -> hyphens."""
    m = DISPLAY_NAMES if mapping is None else mapping
    return m.get(s, s.replace("_", "-"))


# --------------------------------------------------------------------------------------------- frame detection
def axes_frames(img):
    """Axes frames of a multi-panel PNG (float or uint8 array): list of (left, right, top, bottom) pixel boxes, left
    to right; the last one is the colour bar (found either as a full-height thin frame or as a shorter one)."""
    img = np.asarray(img)
    if img.dtype == np.uint8:
        img = img.astype(np.float32)/255
    dark = img[..., :3].mean(axis=2) < 0.35
    h, _ = dark.shape
    frac = dark[int(0.15*h):int(0.85*h)].mean(axis=0)

    def thin_runs(thr):
        cols = np.flatnonzero(frac > thr)
        if cols.size == 0:
            return []
        runs = np.split(cols, np.flatnonzero(np.diff(cols) > 3)+1)
        return [int(r.mean()) for r in runs if 0 < r.size <= 8]   # spines are thin; wide runs are saturated data
    xs = thin_runs(0.95)                       # axes spines span the whole band; data columns do not
    if len(xs) % 2 or len(xs) < 2:
        raise ValueError(f"unusable number of axes spines: {xs}")
    widths = [b-a for a, b in zip(xs[0::2], xs[1::2])]
    if len(xs) >= 4 and widths[-1] < 0.3*np.median(widths[:-1]):
        pass                                    # full-height colour bar already detected as the last pair
    else:
        cb = [x for x in thin_runs(0.6) if x > xs[-1]+20][-2:]   # shorter colour-bar frame right of the last axes
        if len(cb) != 2:
            raise ValueError(f"no colour-bar frame found (spines {xs})")
        xs = xs+cb
    boxes = []
    for a, b in zip(xs[0::2], xs[1::2]):
        rows = np.flatnonzero(dark[:, a-1:a+2].any(axis=1))      # vertical extent of the left spine = frame height
        runs_r = np.split(rows, np.flatnonzero(np.diff(rows) > 2)+1)
        r = max(runs_r, key=len)
        boxes.append((a, b, int(r[0]), int(r[-1])))
    return boxes


# --------------------------------------------------------------------------------------------- cropping
@dataclass(frozen=True)
class Geometry:
    """Pixel geometry shared by every tile of a page (after resampling)."""
    frame_w: int
    frame_h: int
    pad_l: int
    pad_r: int
    pad_t: int
    pad_b: int
    cbar_ext: int = 0   # extra rows above/below the tile height in the colour-bar image (room for a long label)

    @property
    def tile_w(self):
        return self.frame_w+self.pad_l+self.pad_r

    @property
    def tile_h(self):
        return self.frame_h+self.pad_t+self.pad_b

    @property
    def aspect(self):
        """tile height / width."""
        return self.tile_h/self.tile_w

    def frame_x(self, frac):
        """Tile-width fraction of the point ``frac`` of the way across the axes frame (0 = left spine, 1 = right)."""
        l, r, _, _ = self.frame_fraction
        return l+(r-l)*frac

    @property
    def frame_fraction(self):
        """(left, right, bottom, top) of the axes frame inside a tile as fractions (y measured from the bottom)."""
        return (self.pad_l/self.tile_w, (self.pad_l+self.frame_w)/self.tile_w,
                self.pad_b/self.tile_h, (self.pad_b+self.frame_h)/self.tile_h)


def _to_rgb_u8(img):
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = np.clip(a*255+0.5, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a]*3, -1)
    if a.shape[2] == 4:   # composite over white
        al = a[..., 3:4].astype(np.float32)/255
        a = (a[..., :3]*al+255*(1-al)).astype(np.uint8)
    return a[..., :3]


def _window(rgb, x0, x1, y0, y1):
    """rgb[y0:y1, x0:x1] on a white canvas (out-of-image area stays white)."""
    out = np.full((y1-y0, x1-x0, 3), 255, np.uint8)
    h, w = rgb.shape[:2]
    sx0, sx1, sy0, sy1 = max(x0, 0), min(x1, w), max(y0, 0), min(y1, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0-y0:sy1-y0, sx0-x0:sx1-x0] = rgb[sy0:sy1, sx0:sx1]
    return out


def _resize(a, size):
    return np.asarray(Image.fromarray(a).resize(size, Image.LANCZOS))


def crop_panels(path, *, drop_title=True, pad=(0.15, 0.012, 0.14, 0.012), frame_px=None, tiles_wanted=None):
    """Crop every axes panel of a multi-panel PNG with identical geometry plus a frame-aligned colour bar.

    pad = (left, right, bottom, top) margins around each axes frame as fractions of the frame width (the same
    fractions for every tile, so left margins hold tick labels + y label whether or not that panel has them). Parts of
    a neighbouring panel falling into a margin are whitened. ``drop_title``: top margin is just above the highest y tick
    label (frame top + ``pad[3]``), cutting the panel's own title off; otherwise the margin is 0.07 of the frame height
    extra. ``frame_px``=(w, h): target size of every axes frame in the output (default: first frame, native size).
    ``tiles_wanted``: keep only the first n tiles.
    Returns (tiles, cbar, geometry): lists of uint8 RGB arrays (cbar has the tile height; its frame spans exactly the
    same rows as the tiles' axes frames) and the shared ``Geometry`` (the colour bar width is ``cbar.shape[1]``).
    """
    img = _to_rgb_u8(plt.imread(path))
    boxes = axes_frames(img)
    if len(boxes) < 2:
        raise ValueError(f"{path}: found {len(boxes)} axes frames")
    *ax, cb = boxes
    widths = [b-a for a, b, _, _ in ax]
    if (cb[1]-cb[0]) > 0.3*min(widths):
        raise ValueError(f"{path}: last frame is not a colour bar")
    if ax and max(widths)-min(widths) > 3:
        raise ValueError(f"{path}: axes frames differ in width: {widths}")
    if frame_px is None:
        frame_px = (ax[0][1]-ax[0][0], ax[0][3]-ax[0][2])
    fw, fh = frame_px
    pl, pr, pb, pt = pad
    n = len(ax) if tiles_wanted is None else tiles_wanted
    tiles = []
    for i, (a, b, t, bt) in enumerate(ax[:n]):
        W, H = b-a, bt-t
        pad_t = pt*W+(0 if drop_title else 0.07*H)
        x0, x1, y0, y1 = a-round(pl*W), b+round(pr*W), t-round(pad_t), bt+round(pb*W)
        tile = _window(img, x0, x1, y0, y1)
        if i > 0:                                   # whiten the previous panel (its right spine) in our left margin
            tile[:, :max(0, ax[i-1][1]+4-x0)] = 255
        tiles.append((tile, None, (W, H, pad_t)))
    # resample to the common frame size; geometry is fixed by the first tile
    W0, H0, pt0 = tiles[0][2]
    sx, sy = fw/W0, fh/H0
    geo = Geometry(fw, fh, round(pl*W0*sx), round(pr*W0*sx), round(pt0*sy), round(pb*W0*sy), round(0.13*fh))
    out = []
    for tile, _, (W, H, pad_t) in tiles:
        out.append(_resize(tile, (geo.tile_w, geo.tile_h)))
    # colour bar: frame -> same rows as tile frames. Scale uniformly so its frame height == fh.
    ca, cbr, ct, cbt = cb
    s = fh/(cbt-ct)
    ext = geo.cbar_ext
    x0, x1 = ca-round(0.5*(cbr-ca)+4), img.shape[1]
    y0, y1 = ct-round((geo.pad_t+ext)/s), cbt+round((geo.pad_b+ext)/s)
    cb_rgb = _resize(_window(img, x0, x1, y0, y1), (round((x1-x0)*s), geo.tile_h+2*ext))
    cbar = cb_rgb
    return out, cbar, geo


def show_cbar(ax, cbar, geo):
    """Draw a colour-bar image from ``crop_panels`` (white margins, extended vertically by ``geo.cbar_ext`` rows
    so a long rotated label is not clipped): the axes is enlarged beyond its cell so the frame stays aligned."""
    p = ax.get_position()
    e = geo.cbar_ext/geo.tile_h*p.height
    ax.set_position([p.x0, p.y0-e, p.width, p.height+2*e])
    ax.set_axis_off()
    ax.imshow(cbar, interpolation="lanczos", aspect="equal")
    ax.set_zorder(5)
    return ax


def show_tile(ax, tile, **kw):
    ax.set_axis_off()
    ax.imshow(tile, interpolation="lanczos", aspect="equal", **kw)
    return ax


# --------------------------------------------------------------------------------------------- layout
@dataclass
class Grid:
    fig: object
    gs: object
    columns: list
    label_col: bool
    _col0: int

    def ax(self, row, col, **kw):
        """Axes for column ``col`` (index into ``columns``, ignoring the row-label column)."""
        return self.fig.add_subplot(self.gs[row, col+self._col0], **kw)

    def label_ax(self, row):
        ax = self.fig.add_subplot(self.gs[row, 0])
        ax.set_axis_off()
        return ax


def composite_grid(nrows, *, columns, tile_aspect, cbar_frac=None, panel_in=3.6, row_label_col=True,
                   label_width=0.14, cbar_width=0.22, height_ratios=None, title_lines=1, col_title_in=0.35,
                   bottom_in=0.1):
    """Create the figure and gridspec: [row-label column] + one column per entry of ``columns`` ("tile" panel-wide,
    "cbar" ``cbar_width`` of a panel wide). Tile cells have height panel_in*tile_aspect*height_ratio[r] and no
    spacing (tiles carry their own margins). Returns (fig, Grid)."""
    hr = list(height_ratios or [1]*nrows)
    wr = ([label_width] if row_label_col else [])+[1 if c == "tile" else cbar_width for c in columns]
    top_in = 0.12+0.2*title_lines+col_title_in
    body = panel_in*tile_aspect*sum(hr)
    H = top_in+body+bottom_in
    fig = plt.figure(figsize=(panel_in*sum(wr), H))
    gs = fig.add_gridspec(nrows, len(wr), width_ratios=wr, height_ratios=hr, wspace=0, hspace=0,
                          top=1-top_in/H, bottom=bottom_in/H, left=0.0, right=1.0)
    fig._composite_top_in = top_in
    return fig, Grid(fig, gs, list(columns), row_label_col, 1 if row_label_col else 0)


def row_label(ax, text, fontsize=None):
    ax.text(0.5, 0.5, text, rotation=90, ha="center", va="center", fontsize=fontsize or LABEL_FONTSIZE,
            fontweight="bold", transform=ax.transAxes)


def column_title(ax, text, fontsize=None, x=0.5):
    """Column header above a tile; ``x`` is its centre as a fraction of the tile width (use ``Geometry.frame_x`` to
    centre it on a data feature of the cropped axes, e.g. the middle of a ternary triangle)."""
    ax.set_title(text, fontsize=fontsize or TITLE_FONTSIZE, fontweight="normal", pad=3, x=x, ha="center")


_NBSP = " "


def wrap_title(text, width=110, keep=()):
    """Wrap a page title on its displayed width; returns the lines.

    Each ``$...$`` mathtext span counts as ~6 characters (its rendered width, not its source length) and is never
    split; every phrase in ``keep`` (e.g. "mean ± SD over 3 splits") stays on one line."""
    spans = re.findall(r"\$[^$]*\$", text)
    for i, m in enumerate(spans):
        text = text.replace(m, f"\x00{i}" + _NBSP*5, 1)
    for phrase in keep:
        text = text.replace(phrase, phrase.replace(" ", _NBSP))
    lines = textwrap.wrap(text, width)
    for i, m in enumerate(spans):
        lines = [ln.replace(f"\x00{i}" + _NBSP*5, m) for ln in lines]
    return lines


def wrapped_suptitle(fig, text, width=110, fontsize=None, keep=()):
    """Page title wrapped with ``wrap_title`` (fig6 font: 12, normal). Returns the number of lines."""
    wrapped = "\n".join(wrap_title(text, width, keep))
    H = fig.get_figheight()
    fig.suptitle(wrapped, fontsize=fontsize or SUPTITLE_FONTSIZE, fontweight="normal", y=1-0.08/H, va="top")
    return wrapped.count("\n")+1


def align_to_frame(ax, geo, *, bottom=None, top=None):
    """Move ``ax`` (created from a tile-column cell) so its horizontal extent equals the tile axes frame in the
    cells above; optionally set bottom/top as fractions of the cell height."""
    p = ax.get_position()
    l, r, _, _ = geo.frame_fraction
    y0 = p.y0+(bottom if bottom is not None else 0)*p.height
    y1 = p.y0+(top if top is not None else 1)*p.height
    ax.set_position([p.x0+l*p.width, y0, (r-l)*p.width, y1-y0])


# --------------------------------------------------------------------------------------------- native-axes pages
def native_grid(nrows, ncols, *, panel_in=(4.0, 2.9), height_ratios=None, label_in=0.42, left_in=0.8, right_in=0.15,
                wspace_in=0.25, hspace_in=0.55, top_in=1.0, bottom_in=0.6):
    """Page of axes drawn directly (not cropped tiles) in the composite style: a row-label strip of width
    ``label_in`` on the far left (for ``row_label``), then ``left_in`` for y tick labels / axis titles, then an
    nrows x ncols block of panels ``panel_in`` = (width, height) inches (heights scaled by ``height_ratios``), with
    fixed inch gaps. ``top_in`` is free space above the panels for the page title, a legend and column titles.
    Returns (fig, axes[nrows][ncols] as an object array, label_axes[nrows])."""
    pw, ph = panel_in
    hr = list(height_ratios or [1]*nrows)
    W = label_in+left_in+ncols*pw+(ncols-1)*wspace_in+right_in
    H = top_in+sum(ph*h for h in hr)+(nrows-1)*hspace_in+bottom_in
    fig = plt.figure(figsize=(W, H))
    axes = np.empty((nrows, ncols), dtype=object)
    labels = []
    y = H-top_in
    for r, h in enumerate(hr):
        y -= ph*h
        for c in range(ncols):
            x = label_in+left_in+c*(pw+wspace_in)
            axes[r, c] = fig.add_axes([x/W, y/H, pw/W, ph*h/H])
        la = fig.add_axes([0, y/H, label_in/W, ph*h/H])
        la.set_axis_off()
        labels.append(la)
        y -= hspace_in
    return fig, axes, labels


def panel_letter(ax, letter, fontsize=None):
    """Bold panel letter at the top-left corner, outside the axes (for single-row pages without row labels)."""
    ax.text(-0.02, 1.03, rf"$\mathbf{{{letter}}}$", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=fontsize or LABEL_FONTSIZE)
