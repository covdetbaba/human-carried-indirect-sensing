"""Draw the body model of Fig. 5(a) and 5(b) from its stored vector outline."""

import gzip
import json

from matplotlib.patches import PathPatch
from matplotlib.path import Path


def add(ax, name, crop=None):
    """Draw the outline into axes whose units are pixels of the original drawing, and return the size of the drawing."""
    with gzip.open(name, 'rt') as f:
        drawing = json.load(f)
    for layer in drawing['layers']:
        points, codes = [], []
        for polygon in layer['polys']:
            if crop and min(p[1] for p in polygon[0]) > crop:
                continue
            for ring in polygon:
                points += ring + [ring[0]]
                codes += [Path.MOVETO] + [Path.LINETO] * (len(ring) - 1) + [Path.CLOSEPOLY]
        if points:
            color = layer['color']
            ax.add_patch(PathPatch(Path(points, codes), fc=color, ec=color, lw=0.04, joinstyle='round'))
    return drawing['size']
