# Are two snowflakes ever alike?

The simulation behind our snowflake video on the channel [Tungsten](https://www.youtube.com/@tungsten-tv).

![Twelve of our flakes, each grown in its own air](images/flakes.jpg)

Everyone learns that no two snowflakes are alike. We grew 100,000 snowflakes, each falling through its own air, and
compared every pair: all 4,999,950,000 of them.

## Try it

You need Python 3.11 to 3.13.

```
pip install -r requirements.txt

python many.py 0 1000 6                  # grow flakes 0 to 999 (about 2 minutes)
python twins.py                          # how many have a twin, at each size (seconds)
python match.py out/bentley.png 2        # Bentley's photographs beside our two closest flakes
python paint.py out/flakes.png 0 12 6 200   # draw flakes 0 to 11, six to a row
python inside.py 43 59                   # two twins: the same inside?
```

A thousand flakes have few twins at full size. For the numbers below you need all 100,000. Each batch of 500 takes about
2 minutes on one core, so `python many.py 0 100000 6` takes over an hour on six. Or download `snowflakes-100000.tar.gz` (45 MB) from this
repository's Releases page and unpack it with `mkdir -p out && tar -xzf snowflakes-100000.tar.gz -C out`. Then
`twins.py` takes about half a minute, and so do `last.py` and `inside.py`.

## How a flake grows

Ice grows on a grid of cells, each about 5 thousandths of a millimetre across. Water vapour spreads between the cells,
settles on the edge of the ice and freezes there. This is the model of Gravner and Griffeath (2008), in
[`flake.py`](flake.py). Only one twelfth of each flake is grown; the rest is its mirror images, so every flake is
perfectly six-sided.

Each flake falls through its own air: two numbers that wander as it falls, how damp the air is and how cold
([`cloud.py`](cloud.py)). Damp sets how much vapour there is. Cold blends between two of the paper's published settings,
one that grows broad plates and one that grows feathery arms. A flake's number is the seed of its random way down.

## Does it look like real snow?

Wilson Bentley photographed snow crystals in Vermont for 46 years. His plate of twelve from 1902 is in
[`data/`](data). [`match.py`](match.py) measures each photograph's outline, averaged over its six arms, and finds the
flake of ours that shares the most of it.

![Bentley's photographs, each beside the two closest of our 100,000](images/bentley.jpg)

| Photograph | 889 | 890 | 891 | 892 | 893 | 894 | 895 | 896 | 897 | 898 | 899 | 900 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| The closest of ours shares | 92% | 93% | 97% | 91% | 95% | 85% | 72% | 86% | 88% | 93% | 88% | 95% |

Bentley's plain, plate-like flakes match closely. His branchiest match least.

## What we found

Of all 100,000 ([`twins.py`](twins.py)):

| Size across | Flakes with an exact twin (the same outline) |
|---|---|
| 0.04 mm | all of them: every flake is the same six-sided plate |
| 0.2 mm | 99.9% |
| 0.3 mm | 93.7% |
| 0.4 mm | 65.2% |
| 0.6 mm | 23.6% |
| 0.8 mm | 16.0% |
| 1.2 mm | 10.2% |
| 1.6 mm | 7.3% |
| 2.3 mm, full size (99,532 got there) | 2.2%: 2,222 flakes in 175 groups |

- **The twins are plain plates.** At full size they fill 98 to 99 percent of a hexagon; all our flakes fill 44 to 92
  ([`last.py`](last.py)).
- **The same outline isn't the same flake.** [`inside.py`](inside.py) grows twins again and compares every cell. In
  the 16 biggest groups, the ice is a different thickness in 22 to 74 percent of the cells, and the cells froze at
  different moments.
- **One pair is the same inside and out:** flakes 14437 and 34956 (`python inside.py 14437 34956`). Both sat at the
  model's dampest air and its plate setting the whole way down, so they met exactly the same air.

## What it gets wrong

- **Our flakes are simple.** They're flat and perfectly six-sided, from one kind of cloud (about −10 to −20 °C). They
  don't tumble, collide, or differ down to the molecule. The ways down are random, not measured.
- **So real flakes have far more ways to differ than ours.** Our count of twins is an upper limit.
- **Our air has limits.** Each flake's air is two numbers with a floor and a ceiling, and air that sits at those limits
  is the same for every flake that meets it. That's how our one pair came out identical. Real air has no such ceiling,
  and real crystals grown side by side in a lab still differ a little.

This is a model of how flake shapes form, not a forecast of real snow.

## What isn't here

The video's pictures were rendered in Blender from these flakes. Our rendering tools aren't part of this repository.
The large flakes in the close-ups are the same flakes, grown on to 4 mm.

## Sources

- The model: Gravner & Griffeath, "Modeling snow crystal growth II: a mesoscopic lattice map with plausible dynamics",
  Physica D 237 (2008), [preprint](https://www.math.ucdavis.edu/~gravner/papers/h2l.pdf)
- Snow crystals: Kenneth G. Libbrecht, *Snow Crystals* (2019), [arXiv:1910.06389](https://arxiv.org/abs/1910.06389)
- The photographs: Wilson A. Bentley, *Monthly Weather Review*, 1902 (public domain, via Wikimedia Commons)

The facts in the video and their sources are in its description.

## Licence

The code is under the [MIT licence](LICENSE). Bentley's photographs are in the public domain. The pictures in
[`images/`](images) were made with this code.
