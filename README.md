# Legendrian Knot Invariants

Python library for computing invariants of Legendrian knots and links in contact topology. Knots are encoded as plat-closure braid words and the library computes classical invariants (tb, rot), the contact-homology DGA (over Z/2, Z[λ], or Z/p), augmentations, linearized homology, and rulings.

The algorithms originate in a Mathematica notebook by Paul Melvin, extended by Kirk Mangels, Alden Walker, Lenny Ng, Josh Sabloff, and Sumana Shrestha.

## Files

| File | Description |
|------|-------------|
| `legendrian/core.py` | The implementation: `Leg`, `DGA`, `Augmentation`, `GroundRing`, `ATLAS` |
| `legendrian/__init__.py` | The public API (`from legendrian import Leg`, …) |
| `test_legendrian.py` | Test suite |
| `legendrian/data/grid_atlas.py` | XO grid-diagram representatives from the [Ng Legendrian atlas](https://sites.math.duke.edu/~ng/atlas/); includes `minimize_generators` |
| `legendrian/data/link_grid_atlas.py` | XO grid-diagram representatives for 2-component Legendrian links (Chongchitmate–Ng) |
| `legendrian/data/petkova_atlas.py` | Loader for the [Petkova et al. atlas](https://github.com/ipetkova/LegendrianAtlas) CSV data |
| `legendrian/data/layer{1,2,3}.csv` | Downloaded CSV files from the Petkova atlas |

## Quick Start

```python
from legendrian import Leg, GroundRing

# Construct from braid word or atlas name
k = Leg([2, 2, 2])       # Legendrian trefoil
k = Leg('mK3_1')         # same, from atlas

# Classical invariants
print(k.tb, k.rot)        # 1, 0

# DGA over Z/2 and augmentations
d = k.dga()
for aug in d.augmentations():
    print(aug.lin_hom)    # {grading: dimension}

# Just one augmentation (or None), without enumerating all of them --
# fast even on diagrams too large for augmentations()
eps = d.one_aug()

# DGA over Z[λ]
d2 = k.dga('Zlambda')
d2.print_differential()
d2.check_d_squared()

# Rulings
print(k.ruling_invariant())             # Z-graded ruling polynomial as {degree: coeff}
print(k.ruling_invariant(grading_mod=2))  # Z/2-graded ruling polynomial
print(k.format_ruling_invariant())      # ruling polynomial as a string in z
print(k.ruling_summary())              # all gradings at once: {N: {z_power: count}}
```

## Input Format

`Leg` accepts four input forms.

**Braid word** — a list of positive integers encoding the plat closure of a positive braid. The integer `i` represents σ_i, a positive crossing between strands `i` and `i+1` (1-indexed from the top). All left cusps share one x-coordinate and all right cusps share another.

```python
Leg([2, 2, 2])      # standard Legendrian right-handed trefoil
```

**Atlas name** — a string key into the built-in `ATLAS` of pre-computed representatives.

```python
Leg('mK3_1')        # mirror trefoil (unique representative)
Leg('mK5_2.0')      # first of two reps of mirror 5_2 (0-indexed)
```

**Tangle decomposition** — a list of tuples describing a general front diagram as a left-to-right sequence of elementary moves:

| Tuple | Meaning |
|-------|---------|
| `('<', h)` | Left cusp at height `h` |
| `('>', h)` | Right cusp at height `h` |
| `('X', h)` | Positive crossing between strands `h` and `h+1` |

Heights are 0-indexed from the top and refer to the strand configuration *at that moment* (the strand count changes as cusps are added or removed). The code converts the tangle to plat form internally by applying Legendrian Reidemeister II moves, so any valid front-diagram decomposition is accepted, not just plat-ordered ones.

```python
# Trefoil described as a tangle (left cusps first, then crossings, then right cusps)
Leg([('<', 0), ('<', 0),
     ('X', 1), ('X', 2), ('X', 0), ('X', 2), ('X', 0), ('X', 2), ('X', 1),
     ('>', 0), ('>', 0)])

# Same knot with cusps interleaved among crossings — algorithm rearranges it
Leg([('<', 0), ('X', 0), ('X', 0), ('<', 0), ('>', 0), ('>', 0)])
```

The original tangle is stored as `self.tangle`. The `name` keyword argument works the same way as for the other input forms.

**Grid diagram** — a 2-tuple of permutations `(X_perm, O_perm)`. `X_perm[j]` is the row of the X marker in column `j`; `O_perm[j]` is the row of the O marker in column `j`. Rows are 0-indexed from the **bottom**; columns are 0-indexed from the left.

Conventions:
- Vertical strands (in each column) pass **over** horizontal strands (in each row) at each crossing.
- The Legendrian front projection is obtained by rotating the grid **45° counter-clockwise**. Under this rotation, horizontal segments become slope +1 arcs and vertical segments become slope −1 arcs. The markers become cusps or smooth kink points.
- Left cusps arise where both the horizontal and vertical strand leave the marker going rightward (in the rotated diagram). Right cusps arise where both arrive from the left. Points where the strand transitions from slope −1 to slope +1 (or vice versa) without a cusp are kinks, handled internally.

The code produces a tangle sequence from the grid and then converts it to plat form via Legendrian Reidemeister moves. Both `self.grid` and `self.tangle` are stored.

```python
Leg(([1, 0], [0, 1]))           # 2×2 grid: Legendrian unknot, tb = -1
Leg(([0, 1, 2], [1, 2, 0]))     # 3×3 grid: once-stabilised unknot, tb = -2
```

## Classes

### `Leg`

A Legendrian knot or link.

```python
Leg([2,2,2])                          # from braid word (list of positive ints)
Leg('mK3_1')                          # unique atlas entry
Leg('mK3_1.0')                        # also works
Leg('mK5_2.0')                        # first of two reps, 0-indexed
Leg([('<', 0), ('X', 0), ('>', 0)])   # from tangle decomposition
Leg(([1, 0], [0, 1]))                 # from grid diagram (2-tuple of permutations)
Leg([1, 3], maslov=[0, 0])            # 2-component link with explicit Maslov potential
```

The optional `maslov` parameter is a list of integers, one per link component (ordered by first appearance from the top of the front diagram). Each value sets the Maslov potential of the lower strand of the topmost left cusp on that component. For knots the default is `[0]`; for links it is `[0, 0, …]`. Grading-dependent invariants for links depend on the choice of Maslov potential.

A Maslov potential also orients the link: strands whose potentials have the same parity point in the same direction (this fixes the orientation up to reversing every component at once, which changes nothing below). `tb` is computed for this orientation. Shifting one component's seed by an odd number reverses that component, which changes `tb` of a link by changing the sign of that component's linking numbers: tb(L) = Σ tb(Lᵢ) + 2 Σ_{i<j} lk(Lᵢ, Lⱼ). For example, `two_copy(K)` has parallel components and `two_copy_shifted(K)` antiparallel ones, so their `tb` are 4·tb(K) and 0.

**Classical invariants:**

| Property | Type | Description |
|----------|------|-------------|
| `num_components` | `int` | Number of link components |
| `tb` | `int` | Thurston-Bennequin number; for a link, of the orientation determined by the Maslov potential (see above) |
| `rot` | `int` (knots) / `Tuple[int,...]` (links) | Rotation number; returns `int` for knots, a per-component tuple for links |

**DGA, augmentations, and rulings:**

| Method | Returns | Description |
|--------|---------|-------------|
| `strand_potentials` | `List[int]` | Maslov potential on braid strands (length `2 * num_cusps`) |
| `grading` | `List[int]` | Maslov grading of generators |
| `dga(ring=None)` | `DGA` | DGA over `ring`; defaults to `DEFAULT_GROUND_RING` (Z/2). Cached per ring. |
| `augmentations(grading_mod, modulus, max_search)` | `List[Augmentation]` | Shorthand for `dga(Z/modulus).augmentations(grading_mod)`. All rings supported for links; Z/2 and Z/n require `grading_mod \| 2·rot_c`. `max_search` forwarded to `DGA.augmentations` (see its search-limit note). |
| `one_aug(grading_mod, modulus, simplify, max_nodes)` | `Optional[Augmentation]` | Shorthand for `dga(Z/modulus).one_aug(…)`: a single augmentation (or `None`), found by backtracking without enumerating all of them. See `DGA.one_aug`. |
| `all_lin_hom(grading_mod, modulus, as_str, max_search)` | `List[Dict[int,int]]` or `List[str]` | Distinct Poincaré-Chekanov polynomials; `as_str=True` returns strings. Links over Z/2 require same grading condition. `max_search` forwarded to `DGA.all_lin_hom`. |
| `rulings(grading_mod)` | `List[List[int]]` | All graded rulings; cached per `grading_mod` |
| `ruling_invariant(grading_mod=0)` | `Dict[int, int]` | Ruling polynomial; requires `grading_mod \| 2·rot_c` for each component (`grading_mod=0` needs `rot_c=0`; `grading_mod=1,2` always valid) |
| `ruling_summary(format=False)` | `Dict[int, Dict[int, int]]` or `Dict[int, str]` | Summary of all graded ruling polynomials. Groups every normal ruling by `N(r) = gcd` of the Maslov degrees of its switched crossings (`N=0` if no switches or all degrees zero). Returns a dict `{N: {z_power: count}}`, the coefficients of the ruling polynomial; with `format=True`, formats like `format_ruling_invariant` instead. A ruling is Z/n-graded iff `n \| N(r)`, so `ruling_invariant(n)` can be recovered by summing the buckets with `n \| N`. Caches the result and uses cached version is possible. |
| `format_ruling_invariant(grading_mod=0)` | `str` | `ruling_invariant` as a polynomial string in z |

**Visualization:**

```python
k.draw()                            # front projection (plat form); returns matplotlib Figure
k.draw(label_generators=True)       # same, with generator labels
k.draw(compact=False)               # one event per column, strands at their braid positions
k.draw(method='tangle')             # tangle-sequence diagram (requires stored tangle)
k.draw(method='grid')               # XO grid diagram (requires stored grid)
k.draw(color=True)                  # color each arc, cusp to cusp (default color=False is black)
k.export_svg('knot.svg')            # writes the same drawing as SVG (same options as draw)
k.export_svg('knot.svg', split_at_cusps=True)  # one open path per arc instead of one closed path per component
```

### `DGA`

The contact-homology DGA of a `Leg` over a chosen `GroundRing`. Obtain via `Leg.dga(ring)`.

```python
d = k.dga()                    # Z/2
d = k.dga('Zlambda')           # Z[λ]
d = k.dga(GroundRing.Zn(3))    # Z/3
```

| Member | Description |
|--------|-------------|
| `differential` | Differential, same format for every ring. Lazy, cached. Supported for links over all rings. A list of `{word: coeff}` dicts, where `word` is a tuple of letters, each either a chord (`int`) or a basepoint power `('lambda', c, k)` meaning `t_c^k` at that position (`c` = 0-indexed component; fully noncommutative — basepoints don't commute with chords or with each other, only adjacent same-component powers merge). Words are in the standard order of [Ch02], [BC14] and [NRSSZ20], with Leibniz rule `∂(xy) = (∂x)y + (−1)^|x| x(∂y)`, so a differential from one of those papers can be compared (or passed to `DGA.abstract`) as written. Coefficients are integers over Z[λ]; over Z/n (Z/2 included — `n=2` is just another prime) they are reduced mod n, while the λ_c letters remain symbolic (evaluating to the only unit, 1, over Z/2). |
| `augmentations(grading_mod, lambda_values, max_search)` | All augmentations; cached by `(grading_mod, lambda_values)`. Same linear-presolve + brute-force algorithm for every ring, Z/2 included. For Z/n (n>2): default sends λ→−1 for knots; for links, searches over all units (Z/n)^× per component. Override via `lambda_values={comp: val, …}`. Each returned `Augmentation.data` includes a `('lambda', c)` key for every component. See the search-limit note below for `max_search`. |
| `one_aug(grading_mod=0, simplify=True, max_nodes=…)` | A *single* `Augmentation`, or `None` if there are none — without enumerating all of them. Backtracking search with constraint propagation and fail-first branching; stops at the first augmentation found. On large diagrams this is dramatically faster than `augmentations()` and succeeds where it would raise `AugSearchLimitError`. `simplify=True` (default) searches `self.simplify()` and lifts the result back via `pullback_augmentation` (existence-preserving). `max_nodes` is a backtracking-node budget (see the search-limit note). Reuses the `augmentations()` cache in both directions (returns a cached augmentation if the set is already enumerated; records proven emptiness as `[]`); the search result itself is not separately cached. Not supported over Z[λ]. |
| `all_lin_hom(grading_mod, as_str, max_search)` | Distinct Poincaré-Chekanov polynomials; `as_str=True` returns strings. Cached. `max_search` is forwarded to `augmentations` (see the search-limit note below). |
| `lin_hom_reps(grading_mod)` | `(poly, representative_augmentation)` pairs, one per distinct polynomial. |
| `lin_hom(aug0, aug1=None, grading_mod=0, as_str=False)` | Poincaré-Chekanov polynomial for `aug0` alone (`aug1` omitted — the diagonal, same value as `aug0.lin_hom`) or, when `aug1` is given, the bilinearized polynomial for the ordered pair (Bourgeois–Chantraine): `aug0` evaluates the letters left of the differentiated chord and `aug1` those on its right, so this is [BC14]'s LCH^{aug0,aug1}, which in general differs from `lin_hom(aug1, aug0)`. Both must be `grading_mod`-graded augmentations of this DGA. |
| `bilin_hom_z(aug0, aug1=None, grading_mod=0, as_str=False)` | Free ranks and torsion of contact homology **over Z** for a pair of *Z-valued* augmentations (`aug1` omitted — the diagonal). Only on a `Z[λ]` DGA. Unlike `lin_hom`, finding Z-augmentations automatically is out of scope; supply `aug0`/`aug1` directly as `Augmentation`s over this DGA with integer `.data` (`{gen: int}` on grade-0 generators, `{('lambda', c): 1 or -1}` per component). Both are validated (`ε∘∂=0` over Z, λ∈{1,−1}); a non-augmentation raises `ValueError` naming which one and why — this matters because `d_{aug0,aug1}²=0` (Bourgeois–Chantraine) only holds for genuine augmentations. Returns `{grading: (free_rank, [torsion_factors])}` (gradings with `(0, [])` omitted), e.g. `{0: (2, [3])}` means `Z² ⊕ Z/3`. `as_str=True` returns `{grading: str}` instead, e.g. `{0: "Z^2 + Z/3"}`. |
| `bilin_hom_z_gens(aug0, aug1=None, grading_mod=0)` | Generating set (with orders) for the homology `bilin_hom_z` computes the free ranks/torsion of. Same validation/guards. Returns `{grading: [(order, [(gen, coeff), …]), …]}`: `order` is `math.inf` for a free class or the integer torsion order (`order-1` classes are never listed); the representative is a cycle given as integer `(generator, coefficient)` pairs, the Z analogue of `homology_basis`'s pairs — a *generating set*, not a basis. Gradings with no generators are omitted. |
| `z_augmentations(lo, hi, grading_mod=0, max_search=…)` | The pullback to `self` of every Z-valued augmentation of `self.simplify()` whose grade-0 generators each take a value in `[lo, hi]` (λ always `-1`, the knot default). Only on a `Z[λ]` DGA, knots only (`num_components == 1`). Auto-simplifies for speed, so this is **not** every Z-augmentation of `self` in the window: `simplify()`'s projection pulls back injectively but not onto, so an augmentation assigning a nonzero value to a cancelled generator is not returned (see `pullback_augmentation`). Complete for the simplified DGA's range-bounded augmentations, combined from internal `Z/p` searches via CRT (an implementation detail). `max_search` bounds the combinatorial candidate count (see the search-limit note below). |
| `aug_homotopic(aug0, aug1, grading_mod=0)` | `True` iff `aug0`, `aug1` are DGA homotopic (cf. [NRSSZ20, §5.3.2]): a degree `+1` `(aug0,aug1)`-derivation `K` with `aug0 − aug1 = K∘∂`. |
| `aug_homotopy_classes(grading_mod=0, max_search=...)` | Partition `augmentations(grading_mod)` into DGA-homotopy classes, testing each augmentation with `aug_homotopic` against one representative per class found so far. `max_search` bounds the worst-case test count `k(k−1)/2` for `k` augmentations, raising `AugSearchLimitError` before doing the work if exceeded (see the search-limit note below). |
| `lin_hom_summary(format=False, max_search=…)` | Compact summary of all m-graded linearized-homology collections at once. Buckets augmentations by maximal grading modulus `M(ε)`; returns `{m: [(poly, rep_aug), …]}`, where each `poly` is a `{degree: dim}` dict — the same data as a Poincaré-Chekanov polynomial, but not formatted as one — keeping only those not derivable by coarsening a finer bucket. With `format=True`, returns `{m: [poly_str, …]}` instead, formatting each `poly` as a string in t (like `format_poincare`) and dropping the representative augmentations. Caches; if present, `all_lin_hom` derives from it instead of re-enumerating augmentations. `max_search` is forwarded to `augmentations(grading_mod=1)`. |
| `check_d_squared()` | Verify d²=0. Works for Z/2 and Z[λ₁,…,λₗ] including links. |
| `aug_count(grading_mod=0)` | Normalized augmentation number \|ring\|^(−χ\*\_ρ/2) × \|Aug\_ρ\| (Z/2 and Z/p only). `grading_mod=0`: Z-graded (χ\*\_0 uses the shifted Euler characteristic of [NS06]); `grading_mod=ρ` odd: χ\*\_ρ = Σ\_{k=0}^{ρ−1}(−1)^k a\_k; `grading_mod=ρ` even, ρ>0: raises `NotImplementedError`. |
| `print_differential()` | Print d(<gen>) for each generator. Uses generator labels when set (see `simplify`), else `a[i]`. Displays λ₁, λ₂, … for multi-component links. |
| `simplify(verbose=False)` | Simplify by algebraic handle cancellation (stable tame equivalence): repeatedly eliminates a generator pair `(x, y)` where `d(x)` has no constant term and contains `y` in exactly one monomial with a unit coefficient. Returns a new, generally smaller, `Leg`-less `DGA` with the same `augmentations`, `all_lin_hom`, `aug_count`, and `lin_hom_summary`. Each surviving generator keeps its original label, so `print_differential` on the result refers back to the original `a[i]` numbering. The result also records the destabilization projection back to `self`, consumed by `pullback_augmentation`. Non-mutating (never modifies `self`); supported for Z/2, Z[λ], and Z/n. |
| `pullback_augmentation(aug)` | (On a DGA returned by `simplify()`.) Transport an augmentation `aug` of the simplified DGA back to a corresponding augmentation of the source, along the recorded destabilization projection π: a surviving generator inherits `aug`'s value, while a cancelled generator is sent to the (forced) value of the polynomial that `simplify()` substituted for it. Injective; existence-preserving but not onto (each cancelled degree-0 generator drops a free `ε`-choice, so `\|Aug(source)\| = \|Aug(simplified)\| · \|ring\|^k`). Lets you find or rule out an augmentation on the smaller DGA and lift it back. |

The `grading_mod` parameter controls grading: `0` = Z-graded, `1` = ungraded, `n ≥ 2` = Z/n-graded.

**Search limit.** Computing augmentations is a brute-force search after linear pre-reduction, the same algorithm for every ring including Z/2. To keep wall-clock time bounded, `augmentations` (and `all_lin_hom`, which forwards to it) caps the post-reduction search-space size at `max_search`, raising `AugSearchLimitError` *before* doing the work when it would be exceeded. When omitted, `max_search` resolves to the module global `DEFAULT_AUG_SEARCH_LIMIT` (`3*10**7`; reassign it to change the default everywhere). That value targets a worst-case wall time of several minutes: per-candidate cost grows with the knot's condition count, reaching ~2.5-7.7 µs for large knots (dozens-to-~100+ grade-0 generators), roughly ring-independent. Pass `max_search=None` to disable the cap and push a large diagram through (this can take minutes or much longer — often worth running `DGA.simplify()` first to shrink the search).

If you only need *one* augmentation (e.g. to decide whether any exist), prefer `DGA.one_aug` / `Leg.one_aug`: it backtracks to the first augmentation — or certifies there are none — instead of enumerating, often thousands of times faster, and routinely succeeds on diagrams where `augmentations()` would exceed `max_search`. Its budget is a separate node count, `max_nodes` (a backtracking-search-tree guard, *not* the static candidate count `max_search` bounds), defaulting to the module global `DEFAULT_ONE_AUG_NODE_LIMIT` (`10**5`); pass `max_nodes=None` to disable it. `one_aug` shares the `augmentations()` cache in both directions: if the set is already enumerated it returns one of those (or `None`) without searching, and when it certifies emptiness it records `[]` so a later `augmentations()` call returns `[]` at once — even when that call's own brute force could not have finished.

### `Augmentation`

A single augmentation ε: (DGA generators) → (ground ring). Obtained via `DGA.augmentations()`.

| Member | Description |
|--------|-------------|
| `data` | Dict, the same format for every ring: generator (1-indexed) → nonzero value, listing only the generators not sent to 0, plus `('lambda', c)` → unit value for each component `c` (always 1 over Z/2) |
| `support` | Sorted list of the generators sent to a nonzero value (over Z/2, the generators sent to 1) |
| `dga` | The parent `DGA` |
| `lin_hom` | Poincaré-Chekanov polynomial `{grading: dim}` for this single augmentation (the diagonal only — see `DGA.lin_hom(aug0, aug1)` for the bilinearized polynomial of an ordered pair, which isn't symmetric so isn't offered as a method here); cached |
| `format_poincare()` | `lin_hom` formatted as a polynomial string in t |
| `homology_basis(other=None)` | Basis for linearized homology, as cycle representatives (Z/2 and prime Z/p). `other=None` is the diagonal (single-augmentation) case; passing another augmentation of the same `DGA` gives a basis for the bilinearized homology of `(self, other)`. Returns `List[List[List[Tuple[int,int]]]]`: outer list is one entry per grading space (highest grade first), middle list is the basis for that grade, inner list is the basis vector as `(generator, coefficient)` pairs. |
| `bilin_hom_z(other=None)` | Shorthand for `self.dga.bilin_hom_z(self, other, grading_mod=self.grading_mod)`. `self.dga` must be `Z[λ]` and `self`/`other` must be Z-valued augmentations; see `DGA.bilin_hom_z`. |
| `bilin_hom_z_gens(other=None)` | Shorthand for `self.dga.bilin_hom_z_gens(self, other, grading_mod=self.grading_mod)`; see `DGA.bilin_hom_z_gens`. |
| `double_products(return_dual_basis=False)` | Cup-product table `(table, co_basis)` on linearized cohomology (Z/2 only); see [CEKSW11]. `table[j][k]` is `'.'` (zero) or a list of positions into `co_basis` whose F₂ sum is the product; degree convention `|m₂(α,β)| = |α|+|β|+1`. Pass `return_dual_basis=True` to also get the cochain-cocycle reps used as m₂ inputs. Cached. |

### `GroundRing`

Coefficient ring for DGA computations.

```python
GroundRing.Z2           # Z/2 (default)
GroundRing.ZLAMBDA      # Z[λ]
GroundRing.Zn(5)        # Z/5 (p prime)
GroundRing('Z2')        # string constructor
GroundRing('Zlambda')
GroundRing('Z3')
```

The global default ring is `DEFAULT_GROUND_RING = GroundRing.Z2`. You can change it:
```python
import legendrian
legendrian.DEFAULT_GROUND_RING = GroundRing.Zn(5)
```

## Atlases

### Included knot atlas

`ATLAS` is a dict of pre-computed Legendrian representatives for knots through ~15 crossings, keyed by name:

```python
from legendrian import ATLAS

list(ATLAS)          # all available names
ATLAS['mK5_2']       # list of two braid words
```

**Naming convention:**

| Name | Meaning |
|------|---------|
| `K3_1` | Right-handed trefoil (Rolfsen table, unique rep) |
| `mK3_1` | Mirror of 3_1 (unique rep) |
| `mK5_2.0` | First rep of mirror of 5_2 (0-indexed) |
| `mK5_2.1` | Second rep |
| `K11n38` | Knot 11n38 (Hoste-Thistlethwaite table) |

Prefix `m` = mirror, `K` = knot, `L` = link. Legendrian index is 0-based; omit when there is only one representative.

Data sourced from the [Legendrian knot atlas](https://sites.math.duke.edu/~ng/atlas/).

### Knot Grid Atlas

`legendrian/data/grid_atlas.py` provides XO grid-diagram representatives for Legendrian knots (the same data underlying `ATLAS`, but stored as raw grids rather than pre-computed braid words).

```python
from legendrian.data.grid_atlas import GRID_ATLAS, minimize_generators
from legendrian import Leg

list(GRID_ATLAS)                   # all available names
GRID_ATLAS['mK5_2']                # list of (X_perm, O_perm) pairs

# Construct a Legendrian representative from a grid
xp, op = GRID_ATLAS['mK5_2'][0]
leg = Leg((xp, op))
```

`GRID_ATLAS[name][i]` and `ATLAS[name][i]` (i.e. `Leg('name.i')`) are the same Legendrian, but generally *different front diagrams*: the `ATLAS` braid words were chosen separately, so the braid word, number of DGA generators, and generator numbering usually differ.

`minimize_generators(xp, op)` searches all n² cyclic permutations of a grid (horizontal column-rotations × vertical row-shifts) and returns the one that produces the fewest DGA generators (`len(braid) + num_cusps`) from the tangle-to-plat algorithm. The generator count depends on the grid orientation, and the minimizing permutation can reduce it dramatically.

```python
xp, op = GRID_ATLAS['K7_1'][2]     # a grid with 98 generators as stored
xp2, op2, ng = minimize_generators(xp, op)
print(ng)                          # 26 — much smaller
leg = Leg((xp2, op2))
```

Returns `(best_xp, best_op, num_generators)`.

### Link Grid Atlas

`legendrian/data/link_grid_atlas.py` provides XO grid-diagram representatives for 2-component Legendrian links. It contains 108 link types (215 total representatives) covering links through 11 crossings, sourced from Cromwell diagrams in a link table compiled by Wutichai Chongchitmate (advised by Lenhard Ng), available from [Ng's webpage](https://sites.math.duke.edu/~ng/atlas/).

```python
from legendrian.data.link_grid_atlas import LINK_GRID_ATLAS
from legendrian import Leg

list(LINK_GRID_ATLAS)              # all available names, e.g. 'L2a1', 'm(L4a1)', ...
LINK_GRID_ATLAS['L6a3']            # list of (X_perm, O_perm) pairs for L6a3

# Construct a Legendrian representative (first of four for L6a3)
grid = LINK_GRID_ATLAS['L6a3'][0]
lnk = Leg(grid, maslov=[0, 0])
print(lnk.num_components)          # 2
print(lnk.tb, lnk.rot)
```

Grid conventions are identical to those in `legendrian/data/grid_atlas.py`: rows 0-indexed from the bottom, columns from the left, vertical strands over horizontal strands. The `maslov` parameter must be supplied explicitly when computing graded invariants.

**Naming convention:** `L2a1` = 2-component link with 2 crossings, alternating, first in table. Prefix `m(…)` = mirror. Names follow the Chongchitmate–Ng table.

### Petkova Atlas

`legendrian/data/petkova_atlas.py` provides a read-only loader for the separate [Petkova et al. atlas](https://github.com/ipetkova/LegendrianAtlas), which covers 466 knot types with 2696 Legendrian representatives. It is kept separate because it uses different conventions and is less established in the literature.

```python
from legendrian.data.petkova_atlas import layer1, layer1_by_knot, to_leg_grid
from legendrian import Leg

# Iterate all maximal-tb representatives
for entry in layer1():
    x, o = to_leg_grid(entry)          # converts row-indexing convention
    leg = Leg((list(x), list(o)))
    assert leg.tb == entry.tb          # always holds
    assert abs(leg.rot) == abs(entry.r)

# Look up by knot name (HT notation)
reps = layer1_by_knot()['8a1']        # list of Layer1Entry for 8a1
```

**Knot naming:** uses Hoste-Thistlethwaite notation (`8a1`, `m10n3`, `11n38`) rather than the Rolfsen-style `K8_19` names used in `ATLAS`.

**Convention note:** the CSV files index grid rows from the top (row 0 = top); `to_leg_grid` converts to the bottom-indexed convention expected by `Leg`. The sign of the rotation number may differ by a global orientation choice.

**Layers:** Layer 1 contains full grid data. Layers 2 and 3 contain stabilised representatives (only tb, r, and parent IDs — no grid diagrams).

## Constructions

Module-level functions that build a new `Leg` from an existing one:

| Function | Description |
|----------|-------------|
| `whitehead_double(leg)` | Legendrian Whitehead double of `leg` |
| `twisted_2cable(leg)` | Legendrian twisted 2-cable of `leg` |
| `two_copy(leg)` | Legendrian 2-copy (push-off): 2-component link of `leg` and its push-off; `maslov=[0,0]` |
| `two_copy_shifted(leg)` | Same as `two_copy` but with `maslov=[1,0]`, so the two components are oriented oppositely (this changes `tb`, see the `maslov` note above) |
| `split_augmentation(aug1, aug2, shifted=False)` | Given two Z/2 augmentations of a knot `K`, returns the induced split augmentation of `two_copy(K)` (of `two_copy_shifted(K)` if `shifted=True`; the generator correspondence is the same); pure comp-1 generators receive `aug1`'s values, pure comp-2 generators receive `aug2`'s values, mixed generators map to 0 |

```python
from legendrian import Leg, whitehead_double, twisted_2cable, two_copy, two_copy_shifted, split_augmentation

k = Leg('mK3_1')
wd = whitehead_double(k)        # Leg('WhiteheadDouble(mK3_1)')
tc = twisted_2cable(k)          # Leg('Twisted2Cable(mK3_1)')
lk = two_copy(k)                # 2-component link; lk(K, K') = tb(k)
lk2 = two_copy_shifted(k)       # same link, maslov shifted by 1 on first component
print(wd.tb, wd.rot)

k4 = Leg('K4_1')
aug1, aug2 = k4.dga().augmentations()
s = split_augmentation(aug1, aug2)  # augmentation of two_copy(K4_1)
print(s.lin_hom)                    # {1: 7, -1: 5}
```

## Examples

### Trefoil

```python
from legendrian import Leg

k = Leg('mK3_1')
print(k.tb, k.rot)         # 1, 0
print(k.num_components)    # 1

d = k.dga()
print(d.check_d_squared()) # True

augs = d.augmentations()
print(len(augs))           # 10
for a in augs:
    print(a.lin_hom)       # each: {1: 1, 0: 2}
```

### Figure-eight knot

```python
k = Leg('K4_1')
print(k.tb, k.rot)         # -3, 0

d = k.dga()
print(d.aug_count())

print(k.rulings())
print(k.ruling_invariant())
```

### Z[λ] differential

```python
k = Leg([2, 2, 2])
d = k.dga('Zlambda')
d.print_differential()
print(d.check_d_squared())
```

### Legendrian link with Maslov potential

```python
from legendrian import Leg
from legendrian.data.link_grid_atlas import LINK_GRID_ATLAS

# 2-component link from the link atlas; maslov sets one potential per component
lnk = Leg(LINK_GRID_ATLAS['L2a1'][0], maslov=[0, 0])
print(lnk.num_components)          # 2
print(lnk.strand_potentials)       # Maslov potential on each braid strand
print(lnk.grading)                 # generator gradings (depends on maslov choice)
print(lnk.tb)                      # writhe minus number of right cusps
print(lnk.rot)                     # tuple of per-component rotation numbers
print(lnk.ruling_invariant())      # graded ruling polynomial

# Z[λ₁,λ₂] differential — one λ per component
d = lnk.dga('Zlambda')
d.print_differential()             # displays λ₁, λ₂ for the two components
print(d.check_d_squared())         # True
```

Shifting a component's seed by `k` shifts that component's crossing gradings by `k` for crossings between different components:

```python
lnk0 = Leg(LINK_GRID_ATLAS['L2a1'][0], maslov=[0, 0])
lnk1 = Leg(LINK_GRID_ATLAS['L2a1'][0], maslov=[0, 2])   # component 1 shifted by 2
```

### Simplifying a DGA

```python
from legendrian import Leg

k = Leg('K4_1')
d = k.dga()                                # Z/2
s = d.simplify()                           # algebraic handle cancellation -> smaller DGA
print(d.all_lin_hom() == s.all_lin_hom())  # True -- same linearized homology
print(d.aug_count() == s.aug_count())      # True -- same normalized augmentation count

# Find an augmentation on the smaller DGA and lift it back to the original.
eps_s = s.augmentations()[0]
eps_d = s.pullback_augmentation(eps_s)     # a genuine augmentation of d

dl = k.dga('Zlambda')
sl = dl.simplify()
print(sl.check_d_squared())                # True
```

### Bilinearized LCH

```python
from legendrian import Leg

d = Leg('mK3_1').dga('Z3')
augs = d.augmentations()
e0, e1 = augs[0], augs[1]

print(d.lin_hom(e0) == e0.lin_hom)        # True -- aug1 omitted is the diagonal
print(d.lin_hom(e0, e0))                  # {1: 1, 0: 2}  -- same, written out explicitly
print(d.lin_hom(e0, e1))                  # {0: 1}  -- off-diagonal can be smaller,
                                          #            distinguishing the two augmentations

# homology_basis(other) gives an actual basis (as (generator, coefficient) pairs),
# not just the dimensions lin_hom counts:
print(e0.homology_basis(e1))               # [[], [[(4, 1)]], []] -- matches lin_hom(e0, e1)'s {0: 1}
```

### Bilinearized LCH over Z

`bilin_hom_z`/`bilin_hom_z_gens` compute contact homology over Z (free ranks
*and* torsion), given a hand-supplied Z-valued augmentation -- finding one
automatically is out of scope. Here's a small hand-built `Z[λ]` DGA (via
`DGA.abstract`) with generators `a1, a2` (grade 0, `∂ = 0`), `a3` (grade 1,
`∂(a3) = 3·a1`), `a4` (grade 2, `∂ = 0`); the all-zero augmentation with
`λ → −1` is valid since `a3`'s equation `3·ε(a1) = 0` holds at `ε(a1) = 0`:

```python
from legendrian import DGA, Augmentation, GroundRing

diff = [{}, {}, {(1,): 3}, {}]
d = DGA.abstract(gradings=[0, 0, 1, 2], differential=diff,
                 ring=GroundRing.ZLAMBDA, rot=0, num_components=1)
eps = Augmentation({('lambda', 0): -1}, d, grading_mod=0)

print(d.bilin_hom_z(eps, as_str=True))     # {0: 'Z + Z/3', 2: 'Z'}
                                            # -- a1's class has order 3 (from ∂(a3)=3·a1),
                                            #    a2 and a4 are free (never appear in ∂)

print(d.bilin_hom_z_gens(eps))
# {0: [(3, [(1, 1)]), (inf, [(2, 1)])], 2: [(inf, [(4, 1)])]}
```

### Multiple Legendrian reps

```python
from legendrian import Leg, ATLAS

for i in range(len(ATLAS['mK5_2'])):
    k = Leg(f'mK5_2.{i}')
    print(k.name, k.tb, k.rot, k.all_lin_hom())
```

## Installation

```bash
python3 -m pip install git+https://github.com/RobertLipshitz/Legendrian.git
# or, to also install the plotting dependencies used by Leg.draw():
python3 -m pip install "legendrian[draw] @ git+https://github.com/RobertLipshitz/Legendrian.git"
```

This installs the `legendrian` package, including `legendrian.data` (grid atlases and Petkova CSVs). Alternatively, clone the repository and work from its root directory.

## Running the Tests

```bash
python3 -m pip install pytest
python3 -m pytest test_legendrian.py
```

A few long-running tests (the [CEKSW11] cup-product checks and the full `DGA.simplify` atlas sweeps) are skipped by default. To include them:

```bash
RUN_SLOW=1 python3 -m pytest test_legendrian.py
```

## Dependencies

- Python 3.10+
- `matplotlib` — used only by `draw` (`export_svg` doesn't need it)

Everything else uses only the standard library, so matplotlib isn't installed by default; the `[draw]` extra installs it.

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
- [NRSSZ20] L. Ng, D. Rutherford, V. Shende, S. Sivek, and E. Zaslow, "Augmentations are sheaves," *Geom. Topol.* **24** (2020), no. 5, 2149–2286. [DOI:10.2140/gt.2020.24.2149](https://doi.org/10.2140/gt.2020.24.2149)
- [NS06] L. L. Ng and J. M. Sabloff, "The correspondence between augmentations and rulings for Legendrian knots," *Pacific J. Math.* **224** (2006), no. 1, 141–150. [DOI:10.2140/pjm.2006.224.141](https://doi.org/10.2140/pjm.2006.224.141)

## License

This project is licensed under the [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0.html) (GPL-3.0).

You are free to use, modify, and distribute this software under the terms of the GPL v3. Any derivative work or software that incorporates this code must also be released under the GPL v3.