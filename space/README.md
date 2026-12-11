---
title: HelioGuard storm replay
emoji: 🛰️
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
license: apache-2.0
pinned: false
short_description: An illustrative replay of a geomagnetic storm for a satellite, with a physics-checked recommendation.
---
# HelioGuard storm replay

A static page that replays a geomagnetic storm for an **illustrative** satellite and shows what a set of physics tools recommend.
Every number on the page was computed once and saved as a file; nothing is calculated live and nothing you click changes a number.

This is a model replay for illustration. It is not a prediction, and it is not a statement about the real February 2022 satellite losses.

## What you can see
- the storm (the real Kp index for the storm days),
- the satellite (illustrative mass, area and thrust),
- what happens to its orbit for three actions, in calm air and in a stress case, as a 2D chart or a 3D globe,
- what the physics says about thrust against drag,
- the recommended action, and a briefing you can copy,
- a collapsed "Under the hood" section with the measured results of the experiments behind the project, including the ones that did not work.

## Please read
- **Recommendation only; a person decides.** HelioGuard does not command or control any spacecraft.
- **Illustrative only.** The satellite, its altitude, its thrust and the density multiplier are illustrative, not operator data. The x1.5 case is a
  stress case: illustrative multiplier, not the measured storm.
- **Other parts of HelioGuard use the NRLMSIS 2.0 atmosphere model (through pymsis), which the U.S. Naval Research Laboratory licenses for academic, non-commercial use only; commercial use needs NRL's permission. This page's numbers come from the reference atmosphere, not from NRLMSIS.**
- **No Space-Track data is shown or redistributed on this page. Space-Track's terms restrict redistributing raw orbital data, and no raw data is included.**
- **Geomagnetic Kp index: GFZ Potsdam (Matzka et al. 2021, doi:10.1029/2020SW002641), via CelesTrak.**
- Code: Apache License 2.0; third-party terms are listed in THIRD_PARTY.md. Spacecraft values are illustrative, not operator data.

## Source
Code, licence and third-party notices: https://github.com/nithinraj49/helioguard (https://github.com/nithinraj49/helioguard/blob/main/LICENSE, https://github.com/nithinraj49/helioguard/blob/main/THIRD_PARTY.md).
