# tricolour

A Radio Astronomy Flagging Software Suite

## Installation

```bash
pip install tricolour
```

## Usage

```bash
tricolour --help
```

## Changes since 0.2

### `uvrange` in `apply_static_mask`

The upper and lower limits of `uvrange` are now compared with the length of the
baseline, |uvw|, in metres. Tricolour 0.2 and older compared them with the
baseline length divided by the square root of 2, so they selected baselines up to 1.41
times the limits given. For example, the `uvrange: "0~550"` in the default strategy
selected baselines up to 778 m, and now selects baselines up to 550 m.

The same strategy therefore flags fewer baselines than before. To get
the old selection, multiply the limits by 1.414:

```yaml
uvrange: "0~778"
```
