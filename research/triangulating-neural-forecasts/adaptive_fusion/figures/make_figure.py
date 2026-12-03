"""Render the full-reversal comparison from the archived fresh-stream results."""

import argparse
import json
from pathlib import Path


def draw(summary):
    scores = summary["fresh"]["reversed"]
    output, routed = scores["output_gate"], scores["route_current"]
    improvement = 100 * (1 - routed / output)
    streams = summary["fresh_streams"]
    episodes = streams * summary["episodes_per_fresh_stream"]
    low, high = scores["paired_gains"]["output_gate_minus_route_current"]["ci95_over_streams"]
    width = 512
    maximum = 0.8
    if max(output, routed) > maximum or min(output, routed) < 0:
        raise ValueError("Revisit the figure scale for these results.")
    ticks = []
    for i in range(5):
        x = 24 + i * width / 4
        anchor = "start" if i == 0 else "end" if i == 4 else "middle"
        ticks.append(f'<path d="M{x:g} 212v5" stroke="#78848a"/>'
                     f'<text x="{x:g}" y="236" text-anchor="{anchor}">{i * maximum / 4:.1f}</text>')
    bars = []
    for label, value, color, y in (
        ("Reweight the two model forecasts", output, "#758691", 106),
        ("Route sensor readings to the models", routed, "#00755b", 170),
    ):
        bars.append(f'<text x="24" y="{y}" font-size="20">{label}</text>\n'
                    f'<text x="536" y="{y}" font-size="20" font-weight="bold" '
                    f'text-anchor="end">{value:.3f}</text>\n'
                    f'<rect x="24" y="{y + 9}" width="{width * value / maximum:.3f}" '
                    f'height="19" fill="{color}"/>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="560" height="287"
  viewBox="0 0 560 287" role="img" aria-labelledby="title desc">
  <title id="title">Input routing cut forecast error by {improvement:.1f}% under full sensor reversal</title>
  <desc id="desc">Both methods used the same current readings and frozen models. On {streams} fresh streams
  with {episodes:,} simulated episodes, choosing output weights scored {output:.4f} and routing
  inputs scored {routed:.4f} in mean squared coordinate error. The paired 95% interval for
  the absolute improvement was {low:.3f} to {high:.3f} squared grid cells.</desc>
  <rect width="560" height="287" fill="white"/>
  <g font-family="Arial, Helvetica, sans-serif" fill="#182a33">
    <text x="24" y="36" font-size="25" font-weight="bold">Input routing cut forecast error by {improvement:.1f}%</text>
    <text x="24" y="65" font-size="18" fill="#435863">Full sensor reversal · {episodes:,} episodes across {streams} fresh streams</text>
    {"".join(bars)}
    <path d="M24 212h512" stroke="#78848a"/>
    <g font-size="16" fill="#435863">{"".join(ticks)}</g>
    <text x="24" y="270" font-size="17" fill="#435863">Mean squared coordinate error (cells²) · Lower is better</text>
  </g>
</svg>
'''


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=here.parent / "results" / "summary.json")
    parser.add_argument("--out", type=Path, default=here / "routing_results.svg")
    args = parser.parse_args()
    with args.out.open("w", encoding="utf-8", newline="\n") as figure:
        figure.write(draw(json.loads(args.summary.read_text(encoding="utf-8"))))
