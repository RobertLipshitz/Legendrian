# Legendrian Knot Invariants

`legendrian` is a Python package for computing invariants of Legendrian knots and links in the standard contact R³. Fronts can be given as braid words, tangle decompositions or grid diagrams, or taken from the included atlases. It computes:
- the classical invariants tb and rot;
- the Chekanov–Eliashberg DGA over Z/2, Z[λ] or Z/p;
- augmentations, linearized and bilinearized contact homology (including torsion over Z), and cup products;
- normal rulings and ruling polynomials.

It also simplifies DGAs by algebraic handle cancellation, and draws front diagrams.

The algorithms originate in a Mathematica notebook by Paul Melvin, extended by Kirk Mangels, Alden Walker, Lenny Ng, Josh Sabloff, and Sumana Shrestha.

## Installation

```bash
python3 -m pip install git+https://github.com/RobertLipshitz/Legendrian.git
# or, to also install matplotlib for Leg.draw():
python3 -m pip install "legendrian[draw] @ git+https://github.com/RobertLipshitz/Legendrian.git"
```

Alternatively, clone the repository and work from its root directory. Python 3.10+ is required. Everything except `draw` uses only the standard library.

Releases are tagged `vX.Y.Z`; to pin one, append `@v1.0.0` (say) to the URL. From 1.0 on, the version follows semantic versioning: the public API, meaning the names in `legendrian.__all__` and the behavior this README documents, changes incompatibly only in a new major version.

## Package layout

| File | Contents |
|------|----------|
| `legendrian/core.py` | The implementation: `Leg`, `DGA`, `Augmentation`, `GroundRing`, `ATLAS`, and the constructions |
| `legendrian/__init__.py` | The public API (`from legendrian import Leg`, …) |
| `legendrian/data/grid_atlas.py` | XO grid-diagram representatives from the [Ng Legendrian atlas](https://sites.math.duke.edu/~ng/atlas/); includes `minimize_generators` |
| `legendrian/data/link_grid_atlas.py` | XO grid-diagram representatives for 2-component Legendrian links (Chongchitmate–Ng) |
| `legendrian/data/petkova_atlas.py` | Loader for the [Petkova et al. atlas](https://github.com/ipetkova/LegendrianAtlas) CSV data (`layer{1,2,3}.csv`) |
| `test_legendrian.py` | Test suite |

## Quick Start

```python
from legendrian import Leg

k = Leg([2, 2, 2])       # Legendrian right-handed trefoil, from a braid word
k = Leg('mK3_1')         # the same Legendrian knot from the atlas, via a different front
print(k.tb, k.rot)       # 1 0

d = k.dga()              # DGA over Z/2 (the default ring)
for aug in d.augmentations():
    print(aug.lin_hom)   # {degree: dimension}, here {0: 2, 1: 1}

eps = d.one_aug()        # a single augmentation (or None), found without enumerating

d2 = k.dga('Zlambda')    # DGA over Z[λ]
d2.print_differential()
print(d2.check_d_squared())   # True

print(k.ruling_invariant())   # Z-graded ruling polynomial, {z_power: coefficient}
k.draw()                       # front diagram (needs matplotlib)
```

## Input Format

`Leg` accepts four input forms, plus optional `name=` and `maslov=` keywords.

**Braid word**: a list of positive integers encoding the plat closure of a positive braid. The integer `i` represents σ_i, a crossing between strands `i` and `i+1`. All left cusps share one x-coordinate and all right cusps share another.

```python
Leg([2, 2, 2])      # standard Legendrian right-handed trefoil
```

**Atlas name**: a key into the built-in `ATLAS` (see [Atlases](#atlases)).

```python
Leg('mK3_1')        # the right-handed trefoil (unique representative)
Leg('mK5_2.0')      # first of two representatives of m(5_2)
```

**Tangle decomposition**: a list of tuples describing a front diagram as a left-to-right sequence of elementary pieces:

| Tuple | Meaning |
|-------|---------|
| `('<', h)` | Left cusp at height `h` |
| `('>', h)` | Right cusp at height `h` |
| `('X', h)` | Crossing between strands `h` and `h+1` |

Heights refer to the strands present at that point, so the count changes as cusps open and close. The code converts the tangle to plat form by Legendrian Reidemeister II moves, so any front decomposition is accepted, not only plat-ordered ones.

```python
# Trefoil as a tangle: left cusps first, then crossings, then right cusps
Leg([('<', 0), ('<', 0),
     ('X', 1), ('X', 2), ('X', 0), ('X', 2), ('X', 0), ('X', 2), ('X', 1),
     ('>', 0), ('>', 0)])

# A 2-component link, given with cusps interleaved among crossings
Leg([('<', 0), ('X', 0), ('X', 0), ('<', 0), ('>', 0), ('>', 0)])
```

The tangle is stored as `self.tangle`.

**Grid diagram**: a 2-tuple of permutations `(X_perm, O_perm)`. `X_perm[j]` and `O_perm[j]` are the rows of the X and O markers in column `j`.
- Vertical strands pass **over** horizontal strands.
- The front is obtained by rotating the grid **45° counter-clockwise**, so horizontal segments become arcs of slope +1 and vertical segments arcs of slope −1. Markers become cusps, or smooth points where the slope changes sign.
- The knot is oriented with vertical segments running from X to O and horizontal segments from O to X.

These are the conventions of [NT09]; the orientation is also that of [MOST07] and [OST08]. Note that [OST08] obtains a Legendrian from a grid differently (rotating clockwise, which gives a front for the mirror), so the same grid gives a different Legendrian there.

The code turns the grid into a tangle and then into plat form; `self.grid` and `self.tangle` are both stored.

```python
Leg(([1, 0], [0, 1]))           # 2×2 grid: Legendrian unknot, tb = -1
Leg(([0, 1, 2], [1, 2, 0]))     # 3×3 grid: once-stabilized unknot, tb = -2
```

## Conventions

- **Indexing of fronts.**
  - Braid strands are numbered from 1 at the top.
  - Tangle heights are numbered from 0 at the top.
  - Grid rows are numbered from 0 at the **bottom**, and columns from 0 at the left.
- **Generators.**
  - The DGA's generators are numbered from 1: first the crossings of `self.braid` from left to right, then the right cusps from top to bottom.
  - For tangle and grid input, `self.braid` is the plat form the code produces, so the numbering refers to that diagram. `draw(label_generators=True)` shows it.
- **Maslov potential and grading.**
  - At every cusp the upper strand's potential is one more than the lower strand's.
  - `maslov` gives one integer per component, with components ordered by first appearance from the top of the plat front the code builds (the one `draw()` shows; for grid input this order is not visible on the grid). Each sets the potential of the lower strand at that component's topmost left cusp. `k.maslov` gives the values in use, explicit or default.
  - If `maslov` is omitted, each entry is 0 or 1. It is 0 for braid and tangle input. For grid input, it is chosen so that the orientation below is the grid's. For an atlas name, it is chosen so that the knot is oriented as in the atlas, which lists every representative with r ≥ 0.
  - A crossing's degree is the potential of the strand entering it from the upper left minus that of the strand entering from the lower left. Right cusps have degree 1.
  - The differential has degree −1, and all homology is homological: `{0: 2, 1: 1}` means degree 0 has dimension 2 and degree 1 has dimension 1.
- **Orientation, tb and rot.**
  - The Maslov potential orients the knot or link: strands with even potential point right, and strands with odd potential point left.
  - Changing a component's `maslov` entry by an odd number reverses that component. An explicit `maslov` always determines the orientation, even for grid input, where it can disagree with the grid's.
  - `tb` is the writhe minus the number of right cusps. For a link it depends on the relative orientation of the components: tb(L) = Σ tb(Lᵢ) + 2 Σ_{i<j} lk(Lᵢ, Lⱼ).
  - `rot` is ½(#down cusps − #up cusps) for this orientation, as in [OST08], with one entry per component for a link. Reversing a component negates its entry.
  - The basepoint convention below agrees with this orientation: λ_c appears at a cusp traversed downward, as in [NRSSZ20].
- **Words.**
  - Words are in the standard order of [Ch02], [BC14] and [NRSSZ20]. The product is concatenation, and the Leibniz rule is ∂(xy) = (∂x)y + (−1)^|x| x(∂y), so a differential from those papers can be compared with `differential`, or passed to `DGA.abstract`, as written.
  - A letter is a generator (an `int`) or a basepoint power `('lambda', c, k)`, meaning λ_c^k, where `c` is the 0-indexed component. `print_differential` shows λ_{c+1}.
  - Basepoint letters don't commute with generators.
- **Basepoints.**
  - Each component has one basepoint, at its lowest right cusp (its last right-cusp generator).
  - It contributes a constant term to that generator's differential: λ_c if the potential of the cusp's lower strand is odd, λ_c⁻¹ if it is even.
- **Augmentations and grading.**
  - An augmentation is a ring map ε from the DGA to the ground ring with ε∘∂ = 0, sending each λ_c to a unit. It is nonzero only on generators whose degree is 0 mod `grading_mod`.
  - `grading_mod=0` is the Z-graded case, `1` the ungraded case, and `n ≥ 2` the Z/n-graded case. It must divide 2·rot of every component.
  - For `grading_mod > 0`, homology degrees are residues mod `grading_mod`.
- **Bilinearized homology.** For an ordered pair (aug0, aug1), the bilinearized differential applies aug0 to the letters to the left of the differentiated generator and aug1 to those on its right, as in [BC14]. So `lin_hom(aug0, aug1)` is LCH^{aug0,aug1}, which in general differs from `lin_hom(aug1, aug0)`.

## Classes

### `Leg`

A Legendrian knot or link. Attributes include `braid`, `num_cusps`, `name`, and `tangle` and `grid` when given.

```python
Leg([2,2,2])                          # from braid word (list of positive ints)
Leg('mK3_1')                          # unique atlas entry ('mK3_1.0' also works)
Leg('mK5_2.0')                        # first of two reps, 0-indexed
Leg([('<', 0), ('X', 0), ('>', 0)])   # from tangle decomposition
Leg(([1, 0], [0, 1]))                 # from grid diagram (2-tuple of permutations)
Leg([1, 3], maslov=[0, 0])            # 2-component link with explicit Maslov potential
```

| Member | Description |
|--------|-------------|
| `num_components` | Number of components |
| `tb` | Thurston–Bennequin number (for links, see [Conventions](#conventions)) |
| `rot` | Rotation number for the orientation given by the Maslov potential (see [Conventions](#conventions)): an `int` for a knot, a tuple with one entry per component for a link |
| `maslov` | The Maslov seeds in use, one per component, ordered as in `rot`: the `maslov` argument, or the default (see [Conventions](#conventions)). `Leg(input, maslov=k.maslov)` has the same orientation and gradings as `k`. |
| `strand_potentials` | Maslov potential of each braid strand (length `2 * num_cusps`) |
| `grading` | Degrees of the generators, in generator order |
| `dga(ring=None)` | The DGA over `ring` (default `DEFAULT_GROUND_RING`, Z/2). Cached per ring. |
| `augmentations(grading_mod=0, modulus=2, max_search=…)` | Shorthand for `dga(Z/modulus).augmentations(grading_mod)` |
| `one_aug(grading_mod=0, modulus=2, simplify=True, max_nodes=…)` | Shorthand for `dga(Z/modulus).one_aug(…)` |
| `all_lin_hom(grading_mod=0, modulus=2, as_str=False, max_search=…)` | Shorthand for `dga(Z/modulus).all_lin_hom(…)` |
| `rulings(grading_mod=0)` | All `grading_mod`-graded normal rulings (cached) |
| `ruling_invariant(grading_mod=0)` | Ruling polynomial `{z_power: coefficient}`; `grading_mod` must divide 2·rot of each component |
| `format_ruling_invariant(grading_mod=0)` | The ruling polynomial as a string in z |
| `ruling_summary(format=False)` | All graded ruling polynomials at once, as `{N: {z_power: count}}`. It groups normal rulings by N, the gcd of the degrees of their switches. `ruling_invariant(n)` is the sum of the buckets with n dividing N. |
| `draw(label_generators=False, method='plat', color=False, compact=True)` | Front diagram as a matplotlib Figure (see below) |
| `export_svg(filename, …)` | The same drawing as an SVG file, with no third-party packages |

**Drawing:**

```python
k = Leg(([1, 2, 3, 4, 0], [4, 0, 1, 2, 3]))   # a grid input, so every option below applies
k.draw()                            # front of the plat form
k.draw(label_generators=True)       # with generator numbers
k.draw(compact=False)               # one event per column, strands at their braid positions
k.draw(method='tangle')             # the stored tangle (tangle or grid input)
k.draw(method='grid')               # the XO grid (grid input)
k.draw(color=True)                  # each arc, cusp to cusp, in its own color
k.export_svg('knot.svg')            # SVG; same options as draw except method='grid'
k.export_svg('knot.svg', split_at_cusps=True)  # one open path per arc instead of one closed path per component
```

### `DGA`

The Chekanov–Eliashberg DGA of a `Leg` over a `GroundRing`, obtained from `Leg.dga(ring)`, or built directly with `DGA.abstract`.

```python
from legendrian import GroundRing
d = k.dga()                    # Z/2
d = k.dga('Zlambda')           # Z[λ]
d = k.dga(GroundRing.Zn(3))    # Z/3
```

| Member | Description |
|--------|-------------|
| `differential` | One `{word: coefficient}` dict per generator, in the same format for every ring (see [Conventions](#conventions)). Over Z/n the coefficients are reduced mod n. |
| `gradings` | Degrees of the generators |
| `print_differential()` | Prints ∂ of each generator |
| `check_d_squared()` | Whether ∂² = 0 (exactly over Z[λ], mod n over Z/n) |
| `augmentations(grading_mod=0, lambda_values=None, max_search=…)` | All augmentations (cached), as a list of `Augmentation`. Over Z/2, λ ↦ 1. Over Z/n with n > 2, knots use λ ↦ −1 and links try every unit; `lambda_values={component: value}` overrides this. Not over Z[λ]. |
| `one_aug(grading_mod=0, simplify=True, max_nodes=…)` | One augmentation, or `None` if there is none, found by a backtracking search. With `simplify=True` it searches `simplify()`'s DGA and pulls the result back. Shares the cache of `augmentations`. Not over Z[λ]. |
| `lin_hom(aug0, aug1=None, grading_mod=0, as_str=False)` | Linearized homology of `aug0`, as `{degree: dimension}`. With `aug1`, the bilinearized homology LCH^{aug0,aug1}, where the order matters. Not over Z[λ]. |
| `all_lin_hom(grading_mod=0, as_str=False, max_search=…)` | The distinct linearized homologies (Poincaré–Chekanov polynomials) over all augmentations (cached) |
| `lin_hom_reps(grading_mod=0)` | `(polynomial, augmentation)` pairs, one per distinct polynomial |
| `lin_hom_summary(format=False, max_search=…)` | All graded linearized homologies at once. Groups the augmentations by their maximal grading modulus m and returns `{m: [(polynomial, representative), …]}`, omitting polynomials that follow from a finer grading. |
| `aug_count(grading_mod=0)` | Normalized augmentation number q^(−(1+χ\*)/2) · \|Aug\|, where q = \|ring\| and χ\* is the graded Euler characteristic of the generators (defined in the docstring). It equals the ruling polynomial at z = q^½ − q^−½ ([NS06]). Over Z/2 and Z/p; not implemented for even `grading_mod > 0` |
| `aug_homotopic(aug0, aug1, grading_mod=0)` | Whether two augmentations are DGA homotopic ([NRSSZ20, §5.3.2]) |
| `aug_homotopy_classes(grading_mod=0, max_search=…)` | `augmentations(grading_mod)` partitioned into homotopy classes |
| `bilin_hom_z(aug0, aug1=None, grading_mod=0, as_str=False)` | Linearized or bilinearized homology over Z, on a Z[λ] DGA, for Z-valued augmentations you supply. Returns `{degree: (free_rank, [torsion orders])}`; for example `{0: (2, [3])}` is Z² ⊕ Z/3 (`as_str=True` gives `'Z^2 + Z/3'`). Raises `ValueError` if either argument is not an augmentation. |
| `bilin_hom_z_gens(aug0, aug1=None, grading_mod=0)` | Generators of that homology: `{degree: [(order, cycle), …]}`. The order is `math.inf` for a free class, and a cycle is a list of `(generator, coefficient)` pairs. A generating set, not a basis. |
| `z_augmentations(lo, hi, grading_mod=0, max_search=…)` | Z-valued augmentations of a knot's Z[λ] DGA with λ ↦ −1. They are found on `simplify()`'s DGA, with values in `[lo, hi]` on its degree-0 generators, and pulled back. Augmentations of `self` that are nonzero on a cancelled generator are not among them. |
| `simplify(verbose=False)` | A smaller DGA, stable tame isomorphic to `self`, obtained by algebraic handle cancellation. It repeatedly removes a pair (x, y) where ∂x has no constant term and y occurs in exactly one term of ∂x, with a unit coefficient. It has the same linearized homologies and normalized augmentation count. Surviving generators keep their original labels. Supported for every ring. |
| `pullback_augmentation(aug)` | On a DGA returned by `simplify()`: the augmentation of the original DGA corresponding to `aug`. This is injective and preserves existence, but is not onto: \|Aug(source)\| = \|Aug(simplified)\| · \|ring\|^k, where each cancelled degree-0 generator whose value was a free choice contributes 1 to k. |
| `DGA.abstract(gradings, differential, ring, rot, num_components, names=None)` | A DGA given directly by the degrees and differential of its generators, not attached to a `Leg`. `differential` has one `{word: coefficient}` dict per generator, as in `differential`; the constant 1 is the empty word `()`. `rot` sets which `grading_mod` values are allowed (as for a `Leg`), and `num_components` how many λ's there are; use `0` and `1` for a DGA not coming from a knot. |

**Search limits.** `augmentations`, `all_lin_hom`, `lin_hom_summary`, `aug_homotopy_classes` and `z_augmentations` estimate the size of their search before starting. They raise `AugSearchLimitError` if it exceeds `max_search`.
- The default limit is the module setting `DEFAULT_AUG_SEARCH_LIMIT` (3·10⁷), chosen so a search takes at most several minutes.
- `max_search=None` removes the limit.
- `one_aug` instead limits the number of nodes in its backtracking search, with `max_nodes`, default `DEFAULT_ONE_AUG_NODE_LIMIT` (10⁵).

These settings and `DEFAULT_GROUND_RING` can be reassigned, e.g. `legendrian.DEFAULT_GROUND_RING = GroundRing.Zn(5)`.

### `Augmentation`

An augmentation of a `DGA`, usually obtained from `DGA.augmentations()`. It can also be built directly, as `Augmentation(data, dga, grading_mod)`.

| Member | Description |
|--------|-------------|
| `data` | `{generator: value}` for the generators with nonzero value (1-indexed), plus `('lambda', c): value` for each component `c` (1 over Z/2). The same format for every ring. |
| `support` | Sorted list of the generators with nonzero value |
| `dga`, `grading_mod` | The parent `DGA`, and the grading the augmentation respects |
| `lin_hom` | Linearized homology `{degree: dimension}` (cached). For an ordered pair use `DGA.lin_hom(aug0, aug1)`. |
| `format_poincare()` | `lin_hom` as a polynomial in t, e.g. `'t + 2'` |
| `homology_basis(other=None)` | Cycles giving a basis of the homology that `lin_hom` (or `DGA.lin_hom(self, other)`) measures, as `{degree: [vector, …]}` with the same keys. A vector is a list of `(generator, coefficient)` pairs. Z/2 and Z/p. |
| `bilin_hom_z(other=None)`, `bilin_hom_z_gens(other=None)` | Shorthands for `self.dga.bilin_hom_z(self, other, …)` and `self.dga.bilin_hom_z_gens(self, other, …)` |
| `double_products(return_dual_basis=False)` | The product m₂ on linearized cohomology ([CEKSW11]), for Z-graded augmentations over Z/2. Returns `(table, co_basis)`, where `co_basis` is a flat list of homology cycles (as generator lists, highest degree first) and `table[j][k]` is `'.'` (zero) or the positions in `co_basis` whose dual classes sum to the product. The degree is \|m₂(α,β)\| = \|α\|+\|β\|+1. |

### `GroundRing`

The coefficient ring.

```python
GroundRing.Z2           # Z/2 (the default)
GroundRing.ZLAMBDA      # Z[λ], or Z[λ₁^±1, …, λₗ^±1] for an l-component link
GroundRing.Zn(5)        # Z/5 (Z/n with n prime for homology)
GroundRing('Z2'), GroundRing('Zlambda'), GroundRing('Z3')   # from strings
```

## Atlases

### Included knot atlas

`ATLAS` is a dict of Legendrian representatives for knots through ~15 crossings, as braid words, from the [Legendrian knot atlas](https://sites.math.duke.edu/~ng/atlas/):

```python
from legendrian import ATLAS

list(ATLAS)          # all available names
ATLAS['mK5_2']       # list of two braid words
```

| Name | Meaning |
|------|---------|
| `K3_1` | Left-handed trefoil (Rolfsen table, unique rep) |
| `mK3_1` | Mirror of 3_1, the right-handed trefoil (unique rep) |
| `mK5_2.0` | First rep of the mirror of 5_2 (0-indexed) |
| `mK5_2.1` | Second rep |
| `K11n38` | Knot 11n38 (Hoste–Thistlethwaite table) |

Prefix `m` = mirror, `K` = knot. The index after the dot is 0-based, and can be omitted when there is only one representative.

### Knot grid atlas

`legendrian/data/grid_atlas.py` gives grid diagrams for the same Legendrian knots as `ATLAS`.

```python
from legendrian import Leg
from legendrian.data.grid_atlas import GRID_ATLAS, minimize_generators

list(GRID_ATLAS)                   # all available names
xp, op = GRID_ATLAS['mK5_2'][0]    # (X_perm, O_perm)
leg = Leg((xp, op))
```

`GRID_ATLAS[name][i]` and `ATLAS[name][i]` are the same Legendrian, but generally different front diagrams, so the number and numbering of the generators usually differ. Each grid is oriented as in the atlas (r ≥ 0), as is `Leg('name.i')`. A braid word from `ATLAS` passed directly to `Leg` carries no orientation and gets the default seed 0 instead.

The generator count from a grid depends on how it is cyclically permuted. `minimize_generators(xp, op)` tries all n² cyclic permutations (column rotations × row shifts) and returns `(best_xp, best_op, num_generators)`, minimizing `len(braid) + num_cusps`:

```python
xp, op = GRID_ATLAS['K7_1'][2]     # a grid with 98 generators as stored
xp2, op2, ng = minimize_generators(xp, op)
print(ng)                          # 26
leg = Leg((xp2, op2))
```

### Link grid atlas

`legendrian/data/link_grid_atlas.py` gives grid diagrams for 2-component Legendrian links: 108 link types (215 representatives) through 11 crossings, from Cromwell diagrams in a table compiled by Wutichai Chongchitmate (advised by Lenhard Ng), available from [Ng's webpage](https://sites.math.duke.edu/~ng/atlas/). Names follow that table: `L2a1` is the first 2-crossing alternating 2-component link, and `m(…)` is the mirror.

The table gives unoriented diagrams, with (tb₁, tb₂) for each representative; the X/O markers here were chosen when the diagrams were transcribed. So the orientation these grids give by default is arbitrary, and with it the link's tb, the signs of rot, and the gradings of the generators between the two components. Pass `maslov` to choose an orientation, as below.

```python
from legendrian import Leg
from legendrian.data.link_grid_atlas import LINK_GRID_ATLAS

list(LINK_GRID_ATLAS)              # e.g. 'L2a1', 'm(L4a1)', ...
lnk = Leg(LINK_GRID_ATLAS['L6a3'][0], maslov=[0, 0])
print(lnk.num_components)          # 2
print(lnk.tb, lnk.rot)
```

### Petkova atlas

`legendrian/data/petkova_atlas.py` is a read-only loader for the separate [Petkova et al. atlas](https://github.com/ipetkova/LegendrianAtlas): 466 knot types, 2696 maximal-tb Legendrian representatives. It is kept separate because it uses different conventions and is less established in the literature.

```python
from legendrian import Leg
from legendrian.data.petkova_atlas import layer1, layer1_by_knot, to_leg_grid

for entry in layer1():                 # all maximal-tb representatives
    x, o = to_leg_grid(entry)          # converts the row-indexing convention
    leg = Leg((list(x), list(o)))
    assert leg.tb == entry.tb
    assert leg.rot == -entry.r          # the CSV uses the opposite sign

reps = layer1_by_knot()['8a1']         # by Hoste–Thistlethwaite name
```

The CSV files index grid rows from the top; `to_leg_grid` converts to the bottom-indexed convention of `Leg`. The CSV's rotation numbers have the opposite sign to ours (`leg.rot == -entry.r`) throughout. Layer 1 has the grids; layers 2 and 3 list once- and twice-stabilized representatives (tb, r and parent IDs only).

## Constructions

Functions that build a new `Leg` from an existing one:

| Function | Description |
|----------|-------------|
| `whitehead_double(leg)` | Legendrian Whitehead double of `leg`, with `leg`'s `maslov` |
| `twisted_2cable(leg)` | Legendrian twisted 2-cable of `leg`, with `leg`'s `maslov` |
| `two_copy(leg)` | Legendrian 2-copy: `leg` and its push-off, each with `leg`'s Maslov potential (`maslov=[s, s]`, where `[s] = leg.maslov`), so the components are parallel |
| `two_copy_shifted(leg)` | The same link with `maslov=[s + 1, s]`, so the components are antiparallel (this changes tb; see [Conventions](#conventions)) |
| `split_augmentation(aug1, aug2, shifted=False)` | From two Z/2 augmentations of a knot K, the split augmentation of `two_copy(K)` (of `two_copy_shifted(K)` if `shifted=True`): generators of the first copy get `aug1`'s values, those of the second `aug2`'s, and mixed generators 0 |

```python
from legendrian import Leg, whitehead_double, two_copy, split_augmentation

k = Leg('mK3_1')
wd = whitehead_double(k)        # named 'WhiteheadDouble(mK3_1)'
print(wd.tb, wd.rot)
lk = two_copy(k)                # 2-component link; tb = 4·tb(k)

k4 = Leg('K4_1')
aug1, aug2 = k4.dga().augmentations()
s = split_augmentation(aug1, aug2)  # augmentation of two_copy(K4_1)
print(s.lin_hom)                    # {-1: 5, 1: 7}
```

## Examples

### Trefoil

```python
from legendrian import Leg

k = Leg('mK3_1')
print(k.tb, k.rot)         # 1 0
d = k.dga()
print(d.check_d_squared()) # True
augs = d.augmentations()
print(len(augs))           # 10
for a in augs:
    print(a.lin_hom)       # each: {0: 2, 1: 1}
```

### Figure-eight knot

```python
from legendrian import Leg

k = Leg('K4_1')
print(k.tb, k.rot)         # -3 0
print(k.dga().aug_count())
print(k.rulings())
print(k.ruling_invariant())
```

### Legendrian link with Maslov potential

```python
from legendrian import Leg
from legendrian.data.link_grid_atlas import LINK_GRID_ATLAS

lnk = Leg(LINK_GRID_ATLAS['L2a1'][0], maslov=[0, 0])
print(lnk.strand_potentials)       # Maslov potential on each braid strand
print(lnk.grading)                 # degrees of the generators (depend on maslov)
print(lnk.tb, lnk.rot)             # rot: one entry per component
print(lnk.ruling_invariant())

d = lnk.dga('Zlambda')             # Z[λ₁, λ₂]: one λ per component
d.print_differential()
print(d.check_d_squared())         # True

# Shifting one component's maslov entry by k shifts the degrees of the
# crossings between the two components by ±k:
lnk2 = Leg(LINK_GRID_ATLAS['L2a1'][0], maslov=[0, 2])
```

### Simplifying a DGA

```python
from legendrian import Leg

d = Leg('K4_1').dga()                      # Z/2
s = d.simplify()                           # handle cancellation -> smaller DGA
print(d.all_lin_hom() == s.all_lin_hom())  # True
print(d.aug_count() == s.aug_count())      # True

eps_s = s.augmentations()[0]
eps_d = s.pullback_augmentation(eps_s)     # an augmentation of d
```

### Bilinearized homology

```python
from legendrian import Leg

d = Leg('mK3_1').dga('Z3')
e0, e1 = d.augmentations()[:2]

print(d.lin_hom(e0))                       # {0: 2, 1: 1}, the same as e0.lin_hom
print(d.lin_hom(e0, e1))                   # {0: 1}: off-diagonal, distinguishing e0 from e1
print(e0.homology_basis(e1))               # {0: [[(4, 1)]]}: a cycle spanning it
```

### Homology over Z

`bilin_hom_z` and `bilin_hom_z_gens` take Z-valued augmentations that you supply. Here is a small hand-built `Z[λ]` DGA: `a1`, `a2` in degree 0 with ∂ = 0, `a3` in degree 1 with ∂a3 = 3·a1, and `a4` in degree 2 with ∂ = 0. The augmentation sending every generator to 0 and λ to −1 is valid.

```python
from legendrian import DGA, Augmentation, GroundRing

diff = [{}, {}, {(1,): 3}, {}]
d = DGA.abstract(gradings=[0, 0, 1, 2], differential=diff,
                 ring=GroundRing.ZLAMBDA, rot=0, num_components=1)
eps = Augmentation({('lambda', 0): -1}, d, grading_mod=0)

print(d.bilin_hom_z(eps, as_str=True))     # {0: 'Z + Z/3', 2: 'Z'}
print(d.bilin_hom_z_gens(eps))
# {0: [(3, [(1, 1)]), (inf, [(2, 1)])], 2: [(inf, [(4, 1)])]}
```

### Several representatives of one knot type

```python
from legendrian import Leg, ATLAS

for i in range(len(ATLAS['mK5_2'])):
    k = Leg(f'mK5_2.{i}')
    print(k.name, k.tb, k.rot, k.all_lin_hom())
```

## Notes for AI agents

This section collects facts about how the package works that an automated assistant reading it is likely to need.

- **Where things are.**
  - `legendrian/core.py` holds all the code. Its module docstring lists its sections, which are marked by `# Section N:` comment lines.
  - The docstrings are the detailed reference for each method.
  - `legendrian.__all__` is the public API. Names beginning with `_` are internal and may change between versions.
- **Conventions.** [Conventions](#conventions) above is complete. In particular, generator numbering, word order and the side on which each augmentation acts all follow the cited papers, so a differential or a bilinearized homology can be compared with the literature directly.
- **State.**
  - `Leg.dga(ring)` returns the same `DGA` object on each call for a given ring, and the DGA caches its augmentations and homologies.
  - An `Augmentation` belongs to one `DGA`; methods taking two augmentations require the same DGA.
  - The `DEFAULT_*` settings are read at call time.
- **Rings.**
  - Augmentations are enumerated over Z/2 and Z/p, not over Z[λ].
  - Homology over Z (`bilin_hom_z`) needs a Z[λ] DGA and Z-valued augmentations, which come from the caller or from `z_augmentations`.
  - Homology dimensions and bases need a field: Z/2 or Z/p with p prime.
- **Cost.**
  - Enumerating augmentations is a search whose size grows exponentially with the number of degree-0 generators.
  - The functions listed under "Search limits" in the `DGA` section estimate that size first, and raise `AugSearchLimitError` instead of returning partial results.
  - `one_aug` is a separate backtracking search with its own node limit. `simplify()` usually reduces the number of generators substantially.
  - Diagrams from grid input can have many generators; `minimize_generators` reduces this.
- **Results checked against the literature in `test_legendrian.py`:**
  - Chekanov's trefoil differential (`TestDifferential`);
  - the bilinearized homology tables for the trefoil and the Chekanov–Eliashberg knot from [BC14] §9, and their duality theorem (`TestBilinHom`);
  - the m(8_21) and m(9_45) torsion computations of [LN25] (`TestTorsionLiteratureExamples`);
  - the [CEKSW11] product computations (`TestCupProduct`; the slow ones run with `RUN_SLOW=1`);
  - ruling polynomials against Rutherford's HOMFLY and Kauffman data (`TestPolynomialRealityCheck`);
  - ∂² = 0 over Z[λ] on the whole atlas (`TestCheckDSquaredZ`).

## Running the Tests

```bash
python3 -m pip install pytest
python3 -m pytest test_legendrian.py
```

A few long-running tests (the [CEKSW11] cup-product checks and the full `DGA.simplify` atlas sweeps) are skipped by default. To include them:

```bash
RUN_SLOW=1 python3 -m pytest test_legendrian.py
```

## Related Projects

[legendrian_links](https://github.com/RAvdek/legendrian_links) (Avdek et al.) is a Python project with overlapping goals and a similar plat-diagram approach. It focuses on augmentation enumeration, bilinearized homology, and planar diagram algebras (RSFT), and includes a web application for interactive exploration. It also supports LCH differentials over the integers.

## Acknowledgments

This is a conversion and extension of a Mathematica notebook by Paul Melvin, Kirk Mangels, Alden Walker, Lenny Ng, Josh Sabloff, and Sumana Shrestha. The conversion was performed by Anthropic's Claude chatbot, with assistance from Robert Lipshitz, and was supported by U.S. National Science Foundation grant DMS-2505715. RL thanks Lenhard Ng for helpful discussions about this code and the underlying mathematics.

## References

- [BC14] F. Bourgeois and B. Chantraine, "Bilinearized Legendrian contact homology and the augmentation category," *J. Symplectic Geom.* **12** (2014), no. 3, 553–583. [arXiv:1210.7367](https://arxiv.org/abs/1210.7367)
- [CEKSW11] G. Civan, P. Koprowski, J. Etnyre, J. M. Sabloff, and A. Walker, "Product structures for Legendrian contact homology," *Math. Proc. Cambridge Philos. Soc.* **150** (2011), no. 2, 291–311. [DOI:10.1017/S0305004110000460](https://doi.org/10.1017/S0305004110000460)
- [Ch02] Yu. Chekanov, "Differential algebra of Legendrian links," *Invent. Math.* **150** (2002), no. 3, 441–483.
- [CP05] Yu. Chekanov and P. Pushkar, "Combinatorics of Legendrian links and the Arnol'd 4-conjectures," *Uspekhi Mat. Nauk* **60** (2005), no. 1, 99–154; translated in *Russian Math. Surveys* **60** (2005), no. 1, 95–149.
- [ENS02] J. B. Etnyre, L. L. Ng, and J. M. Sabloff, "Invariants of Legendrian knots and coherent orientations," *J. Symplectic Geom.* **1** (2002), no. 2, 321–367. [DOI:10.4310/jsg.2001.v1.n2.a5](https://doi.org/10.4310/jsg.2001.v1.n2.a5)
- [Fu03] D. Fuchs, "Chekanov–Eliashberg invariant of Legendrian knots: existence of augmentations," *J. Geom. Phys.* **47** (2003), no. 1, 43–65.
- [LN25] R. Lipshitz and L. Ng, "Torsion in linearized contact homology for Legendrian knots," *Michigan Math. J.*, advance publication (2025). [DOI:10.1307/mmj/20236467](https://doi.org/10.1307/mmj/20236467)
- [Ng03] L. Ng, "Computable Legendrian invariants," *Topology* **42** (2003), no. 1, 55–82.
- [MOST07] C. Manolescu, P. Ozsváth, Z. Szabó, and D. Thurston, "On combinatorial link Floer homology," *Geom. Topol.* **11** (2007), 2339–2412. [arXiv:math/0610559](https://arxiv.org/abs/math/0610559)
- [NT09] L. Ng and D. Thurston, "Grid diagrams, braids, and contact geometry," *Proceedings of Gökova Geometry-Topology Conference 2008* (2009), 120–136. [arXiv:0812.3665](https://arxiv.org/abs/0812.3665)
- [NRSSZ20] L. Ng, D. Rutherford, V. Shende, S. Sivek, and E. Zaslow, "Augmentations are sheaves," *Geom. Topol.* **24** (2020), no. 5, 2149–2286. [DOI:10.2140/gt.2020.24.2149](https://doi.org/10.2140/gt.2020.24.2149)
- [NS06] L. L. Ng and J. M. Sabloff, "The correspondence between augmentations and rulings for Legendrian knots," *Pacific J. Math.* **224** (2006), no. 1, 141–150. [DOI:10.2140/pjm.2006.224.141](https://doi.org/10.2140/pjm.2006.224.141)
- [OST08] P. Ozsváth, Z. Szabó, and D. Thurston, "Legendrian knots, transverse knots and combinatorial Floer homology," *Geom. Topol.* **12** (2008), 941–980. [arXiv:math/0611841](https://arxiv.org/abs/math/0611841)

## License

This project is licensed under the [GNU General Public License](https://www.gnu.org/licenses/gpl-3.0.html), version 3 or (at your option) any later version (GPL-3.0-or-later).

You are free to use, modify, and distribute this software under the terms of the GPL. Any derivative work or software that incorporates this code must also be released under the GPL.
