"""
test_legendrian.py

Tests for the legendrian package.

Run with:  pytest test_legendrian.py
Single:    pytest test_legendrian.py::TestClassicalInvariants::test_trefoil_tb
"""

import copy
import os
import random
import re
import time
from collections import Counter
from itertools import combinations, permutations, product
from math import gcd as _gcd, inf

import pytest

from legendrian import (
    Leg, DGA, Augmentation, GroundRing, DEFAULT_GROUND_RING, ATLAS,
    AugSearchLimitError, DEFAULT_AUG_SEARCH_LIMIT, DEFAULT_ONE_AUG_NODE_LIMIT,
    whitehead_double, twisted_2cable, two_copy, two_copy_shifted, split_augmentation,
)
from legendrian.core import (
    _rank_zn, _bilin_diff_mat_zp,
    _smith_normal_form, _int_rank, _int_kernel_basis, _int_solve_in_basis,
    _eval_letter_z, _is_z_augmentation, _bilin_diff_mat_z, _format_z_group, _divisible,
)
from legendrian.data.grid_atlas import GRID_ATLAS, minimize_generators


# Decorator for expensive tests exercising code we rarely touch: skipped by
# default (keeping the normal run -- and the pre-commit hook -- fast), run only
# when RUN_SLOW is set, e.g.
#     RUN_SLOW=1 .venv/bin/python3 -m pytest test_legendrian.py
# Kept as an env-var skipif rather than a marker so no conftest.py / config file
# is needed, and so directly selecting a slow test reports *why* it skipped.
slow = pytest.mark.skipif(
    not os.environ.get("RUN_SLOW"),
    reason="slow test; set RUN_SLOW=1 to run",
)


# ---------------------------------------------------------------------------
# Knots used across tests
# ---------------------------------------------------------------------------
TREFOIL   = [2, 2, 2]                               # m(3_1), tb=1, rot=0
FIG_EIGHT = [2, 1, 4, 5, 1, 1, 3, 5, 1, 2, 5, 4]  # 4_1,   tb=-3, rot=0

# Chekanov pair: two Legendrian m(5_2) with the same tb=1, rot=0
M52_A = [2, 3, 1, 3, 4, 5, 1, 2, 3, 4, 2, 4]
M52_B = [2, 3, 1, 3, 1, 2, 2, 3, 1, 3, 2]

# 2-component link (σ_1 and σ_3 act on disjoint strand pairs)
LINK_2 = [1, 3]

# Hopf link: maslov=[1,0] gives grading [0,0,1,1]; has Z/3 augmentations
HOPF = [2, 2]
HOPF_MASLOV = [1, 0]

# 3-copy of the unknot (3-component link), plat [2,4,3,3,4,2]
THREE_COPY_UNKNOT = [2, 4, 3, 3, 4, 2]
THREE_COPY_MASLOV = [0, 0, 0]


def _z2_letter_survives(letter, s) -> bool:
    """True iff `letter` evaluates to 1 under the Z/2 augmentation whose
    surviving generators are `s`: a chord survives iff it's in s; a basepoint
    power ('lambda', c, k) always survives (Z/2's only unit is 1, so
    1**k == 1 regardless of k) -- these appear in the differential's word-dict
    format (every ring, including Z/2) even though Z/2 never needs to
    distinguish lambda values."""
    return True if isinstance(letter, tuple) else letter in s


def _is_valid_z2_aug(aug):
    """Check that aug satisfies ε ∘ d = 0 over Z/2 on its DGA."""
    s = set(aug.support)
    for poly in aug.dga.differential:
        if sum(1 for mono in poly if all(_z2_letter_survives(g, s) for g in mono)) % 2 != 0:
            return False
    return True


def _find_dga_bijection_z2(dga, target):
    """Find a generator bijection making dga isomorphic to target over Z/2, or return None.

    target: dict mapping gen index (1-based) -> frozenset of frozensets of gen indices.
    Searches efficiently using differential structure (d=0 generators first).
    """
    our = {}
    for i, monomials in enumerate(dga.differential):
        counts = {}
        for mono in monomials:
            # Basepoint letters ('lambda', c, k) always survive (Z/2's only
            # unit is 1) and aren't subject to generator relabeling, so drop
            # them from the structural signature -- see _z2_letter_survives.
            key = frozenset(g for g in mono if isinstance(g, int))
            counts[key] = (counts.get(key, 0) + 1) % 2
        our[i + 1] = frozenset(k for k, v in counts.items() if v == 1)

    our_F = sorted(g for g, d in our.items() if not d)
    target_F = sorted(g for g, d in target.items() if not d)
    our_F_set = set(our_F)

    for f_perm in permutations(target_F):
        sigma = {our_F[i]: f_perm[i] for i in range(len(our_F))}

        # L generators: differential is a product of two F generators
        our_L = [g for g, d in our.items()
                 if d and all(all(j in our_F_set for j in m) for m in d)]
        valid = True
        for g in our_L:
            mapped_d = frozenset(frozenset(sigma[j] for j in m) for m in our[g])
            matches = [t for t, td in target.items() if td == mapped_d]
            if len(matches) != 1:
                valid = False
                break
            sigma[g] = matches[0]
        if not valid:
            continue

        # Q generators: remaining; try all permutations
        our_Q = [g for g in our if g not in sigma]
        target_Q = [g for g in target if g not in sigma.values()]
        for q_perm in permutations(target_Q):
            s = dict(sigma)
            for i, g in enumerate(our_Q):
                s[g] = q_perm[i]
            if all(
                frozenset(frozenset(s[j] for j in m) for m in d) == target[s[g]]
                for g, d in our.items()
            ):
                return s
    return None


def _ceksw_knot(k: int, l: int, m: int) -> 'Leg':
    """Three-parameter Legendrian knot family from [CEKSW11] §3.

    Requires k > l+1 > m+1 >= 2 so the LCH grades a=k-l-1, b=k-m-1, c=l-m-1
    are all distinct and positive.
    """
    tangle = (
        (k+1) * [('<', 0)]
        + [('X', i) for i in range(1, 2*k, 2)]
        + (k-1) * [('>',2)]
        + l * [('<', 2)]
        + [('X', i) for i in range(3, 2*l+2, 2)]
        + (l-1) * [('>',4)]
        + m * [('<', 4)]
        + [('X', i) for i in range(5, 2*m+4, 2)]
        + (m-1) * [('>',6)]
        + [('X',1),('X',3),('X',2),('X',2),('X',1),('X',3)]
        + 4 * [('>',0)]
    )
    return Leg(tangle)




# ---------------------------------------------------------------------------
# Section 0: Component counting and knot guard
# ---------------------------------------------------------------------------

class TestNumComponents:

    def test_two_component_link(self):
        assert Leg(LINK_2).num_components == 2

    def test_atlas_all_knots(self):
        """Every braid word in ATLAS should close to a knot (1 component)."""
        for name, braids in ATLAS.items():
            for b in braids:
                assert Leg(b).num_components == 1, \
                    f"Expected knot, got link for {name}: {b}"


# ---------------------------------------------------------------------------
# Section 1: Classical invariants
# ---------------------------------------------------------------------------

class TestClassicalInvariants:

    def test_trefoil_grading(self):
        assert Leg(TREFOIL).grading == [0, 0, 0, 1, 1]

    def test_trefoil_tb(self):
        assert Leg(TREFOIL).tb == 1

    def test_trefoil_rot(self):
        assert Leg(TREFOIL).rot == 0

    def test_fig_eight_grading(self):
        gr = Leg(FIG_EIGHT).grading
        assert len(gr) == 15
        assert gr[:4] == [0, 1, -1, 0]

    def test_fig_eight_tb(self):
        assert Leg(FIG_EIGHT).tb == -3

    def test_fig_eight_rot(self):
        assert Leg(FIG_EIGHT).rot == 0

    def test_chekanov_pair_classical_invariants_agree(self):
        assert Leg(M52_A).tb == Leg(M52_B).tb == 1
        assert Leg(M52_A).rot == Leg(M52_B).rot == 0

    def test_rot_for_link_values(self):
        assert Leg(LINK_2, maslov=[0, 0]).rot == (1, 1)


# ---------------------------------------------------------------------------
# Section 1b: Maslov potentials and link grading
# ---------------------------------------------------------------------------

class TestMaslovPotentials:

    def test_trefoil_strand_potentials_default(self):
        assert Leg(TREFOIL).strand_potentials == [1, 0, 0, -1]

    def test_trefoil_strand_potentials_shifted(self):
        assert Leg(TREFOIL, maslov=[5]).strand_potentials == [6, 5, 5, 4]

    def test_trefoil_grading_unchanged_by_maslov_shift(self):
        assert Leg(TREFOIL, maslov=[5]).grading == Leg(TREFOIL).grading

    def test_link_strand_potentials(self):
        assert Leg(LINK_2, maslov=[0, 0]).strand_potentials == [1, 0, 1, 0]

    def test_link_grading(self):
        assert Leg(LINK_2, maslov=[0, 0]).grading == [1, 1, 1, 1]

    def test_link_grading_component_shift(self):
        g0 = Leg(LINK_2, maslov=[0, 0]).grading
        g1 = Leg(LINK_2, maslov=[0, 3]).grading
        assert g1[0] == g0[0]
        assert g1[1] == g0[1]

    def test_maslov_wrong_length_raises(self):
        with pytest.raises(ValueError):
            Leg(TREFOIL, maslov=[0, 0]).strand_potentials

    def test_maslov_wrong_length_link_raises(self):
        with pytest.raises(ValueError):
            Leg(LINK_2, maslov=[0]).strand_potentials


# ---------------------------------------------------------------------------
# Section 2: Differential
# ---------------------------------------------------------------------------

class TestDifferential:

    def test_trefoil_diff_crossings_zero(self):
        d = Leg(TREFOIL).dga().differential
        assert d[0] == {}
        assert d[1] == {}
        assert d[2] == {}

    def test_trefoil_diff_cusp(self):
        """d(a4) = 1 + a1 + a3 + a1*a2*a3 (Chekanov's trefoil), as a set of
        monomials mod 2, in the standard word order."""
        d = Leg(TREFOIL).dga().differential
        terms = frozenset(tuple(m) for m in d[3])
        assert terms == frozenset([(1, 2, 3), (3,), (1,), ()])



# ---------------------------------------------------------------------------
# Section 3: Augmentations
# ---------------------------------------------------------------------------

class TestAugmentations:

    @staticmethod
    def _aug_is_valid(augm: Augmentation) -> bool:
        """Re-verify ε∘∂ = 0 over Z/2. Only correct for Z/2 augmentations."""
        d = augm.dga.differential
        eps_set = set(augm.support)
        for poly in d:
            if sum(1 for mono in poly
                   if all(_z2_letter_survives(x, eps_set) for x in mono)) % 2 != 0:
                return False
        return True

    def test_trefoil_aug_count(self):
        assert len(Leg(TREFOIL).augmentations()) == 5

    def test_trefoil_aug_set(self):
        augms = [frozenset(a.support) for a in Leg(TREFOIL).augmentations()]
        expected = [frozenset(s) for s in [[1], [3], [1, 2], [2, 3], [1, 2, 3]]]
        assert sorted(augms, key=sorted) == sorted(expected, key=sorted)

    def test_fig_eight_aug_count(self):
        assert len(Leg(FIG_EIGHT).augmentations()) == 4

    def test_aug_validity(self):
        """Every returned augmentation satisfies ε∘∂ = 0."""
        for augm in Leg(TREFOIL).augmentations():
            assert self._aug_is_valid(augm)

    def test_aug_count_trefoil(self):
        assert Leg(TREFOIL).dga().aug_count() == 2.5

    def test_aug_count_grading_mod_odd(self):
        d = Leg(TREFOIL).dga()
        assert d.aug_count(grading_mod=1) == pytest.approx(20 * 2 ** (-3))
        assert d.aug_count(grading_mod=3) == pytest.approx(5 * 2 ** (-1))
        assert Leg(FIG_EIGHT).dga().aug_count(grading_mod=3) == pytest.approx(4 * 2 ** (-2))

    def test_aug_count_is_ruling_polynomial(self):
        """[NS06], Henry-Rutherford: aug_count over F_q equals the ruling
        polynomial at z = q^(1/2) - q^(-1/2), in each grading the two share."""
        for q in (2, 3):
            z = q ** 0.5 - q ** -0.5
            for name, braids in ATLAS.items():
                for b in braids:
                    k = Leg(b)
                    if len(k.braid) > 10:
                        continue
                    for gm in (0, 1, 3):
                        if not _divisible(gm, 2 * k.rot):
                            continue
                        R = k.ruling_invariant(grading_mod=gm)
                        assert k.dga(GroundRing.Zn(q)).aug_count(gm) == pytest.approx(
                            sum(c * z ** p for p, c in R.items())), (name, q, gm)

    def test_aug_count_grading_mod_even_raises(self):
        d = Leg(TREFOIL).dga()
        with pytest.raises(NotImplementedError):
            d.aug_count(grading_mod=2)
        with pytest.raises(NotImplementedError):
            d.aug_count(grading_mod=4)

    def test_chekanov_pair_aug_counts_differ(self):
        assert len(Leg(M52_A).augmentations()) == 2
        assert len(Leg(M52_B).augmentations()) == 12

    def test_aug_only_grade_zero_generators(self):
        k = Leg(TREFOIL)
        gr = k.grading
        for augm in k.augmentations():
            for g in augm.support:
                assert gr[g - 1] == 0

    def test_augmentation_back_references(self):
        k = Leg(TREFOIL)
        d = k.dga()
        augm = d.augmentations()[0]
        assert augm.dga is d
        assert augm.dga.leg is k

    def test_augmentations_raises_for_link_bad_grading(self):
        # grading_mod=0 (Z-graded) requires rot_c=0; LINK_2 has rot=(1,1)
        with pytest.raises(ValueError):
            Leg(LINK_2, maslov=[0, 0]).augmentations()

    def test_trivial_augmentation_when_no_grade_zero_gens(self):
        hopf = Leg([2, 2], maslov=[0, 0])
        assert not any(x == 0 for x in hopf.grading), "precondition: no grade-0 gens"
        augs = hopf.augmentations()
        assert len(augs) == 1
        assert augs[0].support == []


# ---------------------------------------------------------------------------
# Section 4: Linearized homology
# ---------------------------------------------------------------------------

class TestLinearizedHomology:

    def test_trefoil_lin_hom_single(self):
        augm = Leg(TREFOIL).augmentations()[0]
        assert augm.lin_hom == {1: 1, 0: 2}

    def test_trefoil_lin_hom_all_same(self):
        polys = Leg(TREFOIL).all_lin_hom()
        assert len(polys) == 1
        assert polys[0] == {1: 1, 0: 2}

    def test_fig_eight_lin_hom(self):
        polys = Leg(FIG_EIGHT).all_lin_hom()
        assert len(polys) == 1
        assert polys[0] == {1: 2, -1: 1}

    def test_chekanov_pair_lin_hom_differ(self):
        assert Leg(M52_A).all_lin_hom() != Leg(M52_B).all_lin_hom()

    def test_chekanov_m52a_lin_hom(self):
        polys = Leg(M52_A).all_lin_hom()
        assert len(polys) == 1
        assert polys[0] == {2: 1, 1: 1, -2: 1}

    def test_chekanov_m52b_lin_hom(self):
        polys = Leg(M52_B).all_lin_hom()
        assert len(polys) == 1
        assert polys[0] == {1: 1, 0: 2}

    @pytest.mark.parametrize('ring', ['Z3', 'Z5'])
    def test_chekanov_pair_lin_hom_ring_independent(self, ring):
        """LCH polynomials for the Chekanov pair are the same over Z/3 and Z/5 as over Z/2."""
        assert Leg(M52_A).dga(ring).all_lin_hom() == [{2: 1, 1: 1, -2: 1}]
        assert Leg(M52_B).dga(ring).all_lin_hom() == [{1: 1, 0: 2}]

    @pytest.mark.parametrize('ring', ['Z2', 'Z3'])
    def test_mk8_21_lin_hom(self, ring):
        """mK8_21 has two distinct LCH polynomials, same over Z/2 and Z/3."""
        polys = Leg('mK8_21').dga(ring).all_lin_hom()
        assert set(frozenset(p.items()) for p in polys) == {
            frozenset({1: 2, 0: 4, -1: 1}.items()),
            frozenset({1: 1, 0: 2}.items()),
        }

    @pytest.mark.parametrize('ring', ['Z2', 'Z3'])
    def test_mk9_45_1_lin_hom_contains_known(self, ring):
        """mK9_45.1 has t^2+2t+2+t^-1+t^-2 as an LCH polynomial (verified by hand)."""
        polys = Leg('mK9_45.1').dga(ring).all_lin_hom()
        assert {2: 1, 1: 2, 0: 2, -1: 1, -2: 1} in polys

    def test_format_poincare_trefoil(self):
        augm = Leg(TREFOIL).augmentations()[0]
        assert augm.format_poincare() == 't + 2'

    def test_format_poincare_fig_eight(self):
        augm = Leg(FIG_EIGHT).augmentations()[0]
        assert augm.format_poincare() == '2t + t^-1'

    def test_all_lin_hom_as_str_trefoil(self):
        result = Leg(TREFOIL).all_lin_hom(as_str=True)
        assert result == ['t + 2']

    def test_all_lin_hom_as_str_fig_eight(self):
        result = Leg(FIG_EIGHT).all_lin_hom(as_str=True)
        assert result == ['2t + t^-1']

    def test_all_lin_hom_as_str_returns_strings(self):
        result = Leg(TREFOIL).all_lin_hom(as_str=True)
        assert all(isinstance(s, str) for s in result)

    def test_all_lin_hom_as_str_m52a(self):
        assert Leg(M52_A).all_lin_hom(as_str=True) == ['t^2 + t + t^-2']


# ---------------------------------------------------------------------------
# Section 4a: lin_hom_summary
# ---------------------------------------------------------------------------

class TestLinHomSummary:

    def test_lin_hom_summary_path_equivalence(self):
        """all_lin_hom gives the same result via summary path and fallback path."""
        diagrams = [TREFOIL, FIG_EIGHT, M52_A, M52_B, 'mK8_21']
        for braid in diagrams:
            for m in [0, 1, 2, 3, 4]:
                d_fallback = Leg(braid).dga('Z2')
                d_summary = Leg(braid).dga('Z2')
                d_summary.lin_hom_summary()   # prime summary cache
                expected = {frozenset(p.items()) for p in d_fallback.all_lin_hom(m)}
                actual = {frozenset(p.items()) for p in d_summary.all_lin_hom(m)}
                assert expected == actual, f"mismatch for braid={braid}, grading_mod={m}"

    def test_lin_hom_summary_path_equivalence_zp(self):
        """d_fallback and d_summary are identically constructed; only d_summary
        calls lin_hom_summary() first. That populates _lin_hom_summary_cache,
        which makes its later all_lin_hom(m) calls reconstruct the answer by
        coarsening the cached primitive buckets, while d_fallback's all_lin_hom(m)
        (no cache) computes fresh from augmentations(grading_mod=m) each time.
        Checks the two code paths agree, over a non-Z/2 ring.
        """
        d_fallback = Leg(M52_A).dga('Z3')
        d_summary = Leg(M52_A).dga('Z3')
        d_summary.lin_hom_summary()
        for m in [0, 1, 2]:
            expected = {frozenset(p.items()) for p in d_fallback.all_lin_hom(m)}
            actual = {frozenset(p.items()) for p in d_summary.all_lin_hom(m)}
            assert expected == actual, f"mismatch for M52_A over Z3, grading_mod={m}"

    def test_lin_hom_summary_m9_47_structure(self):
        """m(9_47) (atlas ¶164-169): primitive_0 is the single rank-7 Z-graded
        homology; primitive_1 is only the rank-3 homology, since the rank-7
        homology coarsens from the finer m=0 bucket (the coincidence clause).

        Uses the grid-atlas-optimized front (19 generators) rather than the
        ATLAS braid word (29 generators) for the same knot (tb=-7, rot=0):
        lin_hom_summary() needs the full *ungraded* augmentation set, and the
        braid word's residual search space makes that ~350x slower (218s vs
        0.6s) than the optimized front -- see minimize_generators.
        """
        xp, op = GRID_ATLAS['mK9_47'][0]
        best_xp, best_op, _ = minimize_generators(xp, op)
        leg = Leg((best_xp, best_op))
        assert (leg.tb, leg.rot) == (-7, 0)
        dga = leg.dga('Z2')
        summary = dga.lin_hom_summary()
        assert set(summary.keys()) == {0, 1}
        assert [poly for poly, _ in summary[0]] == [{-1: 3, 1: 4}]
        assert [poly for poly, _ in summary[1]] == [{0: 3}]
        recovered = {frozenset(p.items()) for p in dga.all_lin_hom(1)}
        assert recovered == {frozenset({0: 7}.items()), frozenset({0: 3}.items())}

    def test_lin_hom_summary_sentinel(self):
        """Trefoil: every augmentation is Z-graded -> summary has a single m=0
        bucket, and all_lin_hom(k) is the coarsen-image of it, whether or not
        the summary is precomputed."""
        d_summary = Leg(TREFOIL).dga('Z2')
        summary = d_summary.lin_hom_summary()
        assert set(summary.keys()) == {0}
        assert [poly for poly, _ in summary[0]] == [{1: 1, 0: 2}]

        expected = {1: {0: 3}, 2: {1: 1, 0: 2}, 3: {1: 1, 0: 2}}
        for k, exp in expected.items():
            d_fresh = Leg(TREFOIL).dga('Z2')
            assert d_fresh.all_lin_hom(k) == [exp]
            assert d_summary.all_lin_hom(k) == [exp]

    def test_lin_hom_summary_out_of_domain_raises_z_graded(self):
        """After lin_hom_summary(), all_lin_hom(0) raises for non-zero rot link."""
        dga = Leg(LINK_2, maslov=[0, 0]).dga('Z2')
        dga.lin_hom_summary()
        with pytest.raises(ValueError):
            dga.all_lin_hom(grading_mod=0)

    def test_lin_hom_summary_out_of_domain_raises_incompatible_mod(self):
        """After lin_hom_summary(), all_lin_hom(3) raises for rot=(1,1) link (3 ∤ 2)."""
        dga = Leg(LINK_2, maslov=[0, 0]).dga('Z2')
        dga.lin_hom_summary()
        with pytest.raises(ValueError):
            dga.all_lin_hom(grading_mod=3)

    def test_lin_hom_summary_caching(self):
        """lin_hom_summary() returns the same object on repeated calls."""
        dga = Leg(TREFOIL).dga('Z2')
        s1 = dga.lin_hom_summary()
        s2 = dga.lin_hom_summary()
        assert s1 is s2


# ---------------------------------------------------------------------------
# Section 4b: Homology basis
# ---------------------------------------------------------------------------

class TestHomologyBasis:
    """homology_basis lengths match lin_hom; vectors are cycles and independent of image."""

    @staticmethod
    def _z2_augmentations_through_9():
        """Yield (dga, augm) for all Z-graded Z/2 augmentations of atlas knots ≤9 crossings."""
        for name, braids in ATLAS.items():
            s = name.lstrip('m')[1:]
            if int(s.split('_')[0].split('n')[0]) > 9:
                continue
            for b in braids:
                leg = Leg(b)
                if leg.rot != 0:
                    continue
                dga = leg.dga()
                for augm in dga.augmentations():
                    yield dga, augm

    def test_homology_basis_lengths_match_lin_hom(self):
        """At each grade, basis length equals lin_hom dimension for all atlas knots through 9x."""
        for dga, augm in self._z2_augmentations_through_9():
            hb = augm.homology_basis()
            assert {g: len(v) for g, v in hb.items()} == augm.lin_hom

    def test_homology_basis_vectors_are_cycles(self):
        """Every basis vector returned by homology_basis is in ker(linearized differential)."""
        for dga, augm in self._z2_augmentations_through_9():
            _assert_basis_cycles(dga, augm, augm, 2)

    def test_homology_basis_independent_of_image(self):
        """Basis vectors together with im(incoming diff) are linearly independent.
        Equivalently: no basis vector (or their sum) is a boundary."""
        for dga, augm in self._z2_augmentations_through_9():
            spaces, key = dga._graded_spaces(augm.grading_mod)
            for j, basis in augm.homology_basis().items():
                space, above = spaces[j], spaces.get(key(j + 1), [])
                mat_in = (_bilin_diff_mat_zp(above, space, dga.differential,
                                             augm.data, augm.data, 2) if above else [])
                im_rows = ([[row[c] for row in mat_in] for c in range(len(mat_in[0]))]
                           if mat_in and mat_in[0] else [])
                rows = [[dict(vec).get(g, 0) for g in space] for vec in basis]
                assert _rank_zn(im_rows + rows, 2) == _rank_zn(im_rows, 2) + len(rows), (
                    f"grade {j}: homology_basis vectors not independent of image")

    def test_homology_basis_respects_grading_mod(self):
        """Non-Z-graded augmentations: the basis is graded mod grading_mod and
        matches lin_hom (K6_2.0 at grading_mod=1 used to return 7 vectors for
        a 3-dimensional homology)."""
        dga = Leg('K6_2.0').dga()
        for gm in (1, 2):
            for augm in dga.augmentations(grading_mod=gm):
                hb = augm.homology_basis()
                assert {g: len(v) for g, v in hb.items()} == augm.lin_hom
                _assert_basis_cycles(dga, augm, augm, 2)

    def test_double_products_requires_z_grading(self):
        augm = Leg('K6_2.0').dga().augmentations(grading_mod=1)[0]
        with pytest.raises(NotImplementedError, match='Z-graded'):
            augm.double_products()


def _assert_basis_cycles(dga, e0, e1, p):
    """Every vector of e0.homology_basis(e1) is a cycle of d_{e0,e1}."""
    spaces, key = dga._graded_spaces(e0.grading_mod)
    for j, basis in e0.homology_basis(e1).items():
        space, below = spaces[j], spaces.get(key(j - 1), [])
        if not below:
            continue
        mat = _bilin_diff_mat_zp(space, below, dga.differential, e0.data, e1.data, p)
        for vec in basis:
            cf = dict(vec)
            coords = [cf.get(g, 0) for g in space]
            image = [sum(row[c] * coords[c] for c in range(len(space))) % p for row in mat]
            assert not any(image), f"basis vector {vec} at grade {j} is not a cycle"


# ---------------------------------------------------------------------------
# Section 4b2: Bilinear / Z-p homology_basis (generalization of TestHomologyBasis)
# ---------------------------------------------------------------------------

class TestBilinHomologyBasis:
    """homology_basis(other=None) over prime Z/p, and the off-diagonal
    (bilinearized) case for both Z/2 and Z/p -- cross-checked directly against
    DGA.lin_hom's independently-computed (rank/nullity, not basis) dimensions."""

    def test_diagonal_zp_matches_lin_hom(self):
        for ring in ('Z3', 'Z5'):
            for braid in (TREFOIL, FIG_EIGHT, M52_A):
                dga = Leg(braid).dga(ring)
                for augm in dga.augmentations():
                    hb = augm.homology_basis()
                    assert {g: len(v) for g, v in hb.items()} == augm.lin_hom, (braid, ring)

    def test_bilin_lengths_match_lin_hom_z2(self):
        for braid in (TREFOIL, FIG_EIGHT):
            dga = Leg(braid).dga('Z2')
            augs = dga.augmentations()
            for e0, e1 in product(augs, augs):
                hb = e0.homology_basis(e1)
                assert {g: len(v) for g, v in hb.items()} == dga.lin_hom(e0, e1), braid

    def test_bilin_lengths_match_lin_hom_zp(self):
        for ring in ('Z3', 'Z5'):
            dga = Leg(M52_A).dga(ring)
            augs = dga.augmentations()
            for e0, e1 in product(augs, augs):
                hb = e0.homology_basis(e1)
                assert {g: len(v) for g, v in hb.items()} == dga.lin_hom(e0, e1), ring

    def test_other_must_be_same_dga(self):
        dga1 = Leg(TREFOIL).dga('Z3')
        dga2 = Leg(FIG_EIGHT).dga('Z3')
        e0 = dga1.augmentations()[0]
        e1 = dga2.augmentations()[0]
        with pytest.raises(ValueError, match='same DGA'):
            e0.homology_basis(e1)

    def test_bilin_basis_vectors_are_cycles_zp(self):
        """The returned Z/p (generator, coefficient) vectors are genuine cycles of
        the bilinearized differential -- validates the coefficients themselves, not
        just the per-grade counts (which the length tests already cover)."""
        for ring, p in (('Z3', 3), ('Z5', 5)):
            dga = Leg(M52_A).dga(ring)
            augs = dga.augmentations()
            for e0, e1 in product(augs, augs):
                _assert_basis_cycles(dga, e0, e1, p)


# ---------------------------------------------------------------------------
# Section 4c: Bilinearized LCH (DGA.lin_hom)
# ---------------------------------------------------------------------------

def _chi(poly):
    """Euler characteristic of a Poincare-Chekanov polynomial {degree: dim}."""
    return sum(((-1) ** k) * v for k, v in poly.items())


def _ref_bilin_diff_full(dga, aug0, aug1, p):
    """Reference (independent of _bilin_diff_mat_zp) full n x n bilinearized
    differential matrix over Z/p, built directly from dga.differential: for
    the distinguished chord at position pos in a word, aug0 evaluates every
    letter to its left and aug1 every letter to its right."""
    n = len(dga.gradings)
    d = dga.differential
    e0, e1 = aug0.data, aug1.data

    def ev(letter, aug):
        if isinstance(letter, int):
            return aug.get(letter, 0)
        _, c, k = letter
        return pow(aug[('lambda', c)], k, p)

    mat = [[0] * n for _ in range(n)]
    for col in range(n):
        for word, coeff in d[col].items():
            for pos, a in enumerate(word):
                if not isinstance(a, int):
                    continue
                prod = coeff % p
                for li, letter in enumerate(word):
                    if li < pos:
                        prod = (prod * ev(letter, e0)) % p
                    elif li > pos:
                        prod = (prod * ev(letter, e1)) % p
                mat[a - 1][col] = (mat[a - 1][col] + prod) % p
    return mat


def _mat_mul_mod(a, b, p):
    n, k, m = len(a), len(b), (len(b[0]) if b else 0)
    return [[sum(a[i][t] * b[t][j] for t in range(k)) % p for j in range(m)] for i in range(n)]


def _rank_mod_p(rows, p):
    """Rank over Z/p by Gaussian elimination -- independent of legendrian's _rank_zn,
    so it can cross-check the production homology computation."""
    rows = [r[:] for r in rows]
    r = rank = 0
    ncols = len(rows[0]) if rows else 0
    for c in range(ncols):
        piv = next((i for i in range(r, len(rows)) if rows[i][c] % p), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        inv = pow(rows[r][c], -1, p)
        rows[r] = [(x * inv) % p for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][c] % p:
                f = rows[i][c]
                rows[i] = [(a - f * b) % p for a, b in zip(rows[i], rows[r])]
        r += 1
        rank += 1
        if r == len(rows):
            break
    return rank


def _ref_bilin_poincare(dga, aug0, aug1, p):
    """Poincaré-Chekanov polynomial of d_{aug0,aug1} at grading_mod=0, computed
    independently from the reference full matrix and an independent Z/p rank --
    the thing lin_hom(aug0, aug1) is checked against off-diagonal."""
    mat = _ref_bilin_diff_full(dga, aug0, aug1, p)
    by_grade = {}
    for i, g in enumerate(dga.gradings):
        by_grade.setdefault(g, []).append(i)

    def rank_block(row_gens, col_gens):
        if not row_gens or not col_gens:
            return 0
        return _rank_mod_p([[mat[r][c] for c in col_gens] for r in row_gens], p)

    poly = {}
    for g, gens in by_grade.items():
        dim = (len(gens)
               - rank_block(by_grade.get(g - 1, []), gens)   # rank of d: C_g -> C_{g-1}
               - rank_block(gens, by_grade.get(g + 1, [])))   # rank of d: C_{g+1} -> C_g
        if dim:
            poly[g] = dim
    return poly


def _assert_bilin_duality_knot(dga, aug0, aug1):
    """One ordered-pair instance of Theorem 1.5 of Bourgeois-Chantraine [BC14],
    specialized to a Legendrian KNOT: Lambda = S^1, so n=1 and H_*(Lambda)
    has rank 1 at degrees 0 and 1 only (zero elsewhere). The long exact
    sequence

      ... -> H_{k+1}(Lambda) -> LCH^{-k}_{aug1,aug0} -> LCH_k^{aug0,aug1} -> H_k(Lambda) -> ...

    collapses to dim LCH^{-k}_{aug1,aug0} = dim LCH_k^{aug0,aug1} away from the
    support of H_*(Lambda) (|k| >= 2), using dim LCH^j = dim LCH_j in the
    matching degree j (cohomology of the chain-dual complex has the same
    dimension as homology, degree for degree). At k=1, H_2(Lambda)=0 forces
    the connecting map into LCH_1^{aug0,aug1} to be injective, giving the
    one-sided bound 0 <= lin_hom(aug0,aug1)[1] - lin_hom(aug1,aug0)[-1] <= 1
    (the cokernel is a subspace of H_1(Lambda), dimension 1). k=-1 is the same
    bound applied to the swapped pair, so iterating over all ordered pairs
    covers it for free -- it is *not* checked separately here. At k=0 both
    H_0(Lambda) and H_1(Lambda) are rank 1, giving only the weaker two-sided
    bound |lin_hom(aug0,aug1)[0] - lin_hom(aug1,aug0)[0]| <= 1.
    """
    bh01 = dga.lin_hom(aug0, aug1)
    bh10 = dga.lin_hom(aug1, aug0)
    degrees = set(bh01) | set(bh10) | {-d for d in bh01} | {-d for d in bh10}
    for k in degrees:
        v01 = bh01.get(k, 0)
        if abs(k) >= 2:
            v10 = bh10.get(-k, 0)
            assert v01 == v10, \
                f"degree {k}: lin_hom(e0,e1)[{k}]={v01} != lin_hom(e1,e0)[{-k}]={v10}"
        elif k == 1:
            diff = v01 - bh10.get(-1, 0)
            assert 0 <= diff <= 1, f"degree 1: diff={diff} not in [0, 1]"
        elif k == 0:
            diff = v01 - bh10.get(0, 0)
            assert abs(diff) <= 1, f"degree 0: |diff|={abs(diff)} > 1"


class TestBilinHom:

    def test_d_squared_zero_knots(self):
        """d^2 = 0 of the full bilinearized differential over Z/3, for several
        ordered pairs of augmentations on TREFOIL and FIG_EIGHT."""
        for braid in (TREFOIL, FIG_EIGHT):
            dga = Leg(braid).dga('Z3')
            augs = dga.augmentations()
            for e0, e1 in product(augs[:4], augs[:4]):
                mat = _ref_bilin_diff_full(dga, e0, e1, 3)
                mat2 = _mat_mul_mod(mat, mat, 3)
                assert all(x == 0 for row in mat2 for x in row), \
                    f"{braid}: d^2 != 0 for a bilinearized pair"

    def test_d_squared_zero_link_differing_lambda(self):
        """d^2 = 0 for the Hopf link over Z/3, restricted to ordered pairs
        with aug0(lambda) != aug1(lambda) -- the case the old abelianized
        format could not even pose (no agree-on-lambda requirement now)."""
        dga = Leg(HOPF, maslov=HOPF_MASLOV).dga('Z3')
        augs = dga.augmentations()
        pairs = [(e0, e1) for e0, e1 in product(augs, augs)
                 if e0.data[('lambda', 0)] != e1.data[('lambda', 0)]
                 or e0.data[('lambda', 1)] != e1.data[('lambda', 1)]]
        assert pairs, "expected at least one differing-lambda pair"
        for e0, e1 in pairs:
            mat = _ref_bilin_diff_full(dga, e0, e1, 3)
            mat2 = _mat_mul_mod(mat, mat, 3)
            assert all(x == 0 for row in mat2 for x in row)

    def test_offdiagonal_matches_independent_reference(self):
        """Validate the production path off-diagonal against the independent
        reference _ref_bilin_diff_full -- both the differential matrix and the
        homology -- for every ordered pair over Z/3.

        The matrix comparison is the orientation (swap) check: the bilinearized
        *homology* of these knots is swap-symmetric (the Sabloff/BC duality
        LCH_k^{e0,e1} = LCH^{-k}_{e1,e0}), so only the differential matrix
        distinguishes (e0,e1) from (e1,e0). A bug swapping aug0/aug1 in
        _bilin_diff_mat_zp would pass the d^2=0, diagonal, and Euler-characteristic
        tests, but fails here. We assert at least one pair is in fact
        orientation-sensitive so the swap check is not vacuous."""
        for braid in (TREFOIL, FIG_EIGHT):
            dga = Leg(braid).dga('Z3')
            augs = dga.augmentations()
            allg = list(range(1, len(dga.gradings) + 1))
            saw_orientation = False
            for e0, e1 in product(augs, augs):
                prod_mat = _bilin_diff_mat_zp(allg, allg, dga.differential,
                                              e0.data, e1.data, 3)
                ref_mat = _ref_bilin_diff_full(dga, e0, e1, 3)
                assert prod_mat == ref_mat, \
                    f"{braid}: _bilin_diff_mat_zp != reference for an ordered pair"
                assert dga.lin_hom(e0, e1) == _ref_bilin_poincare(dga, e0, e1, 3)
                if ref_mat != _ref_bilin_diff_full(dga, e1, e0, 3):
                    saw_orientation = True
            assert saw_orientation, \
                f"{braid}: no orientation-sensitive pair -- the swap check is vacuous"

    def test_bc_trefoil_table(self):
        """Bourgeois-Chantraine, Bilinearised LCH, Section 9 (Examples), the
        maximal-tb right-handed trefoil over Z/2.  Their DGA (5 generators):
            d(a1) = 1 + b1 + b3 + b1 b2 b3
            d(a2) = 1 + b1 + b3 + b3 b2 b1
        has 5 augmentations, and the published bilinearised table is
            LCH^{eps_i,eps_i} = Z2[1] + Z2^2[0]   (diagonal, total dim 3),
            LCH^{eps_i,eps_j} = Z2[0]   for i != j (total dim 1),
        whence all 5 augmentations are pairwise non-homotopic.  We reproduce the
        full table; note b1*b2*b3 vs b3*b2*b1 is exactly the noncommutativity the
        word format preserves (the two differ as words)."""
        b1, b2, b3 = 1, 2, 3
        diff = [
            {}, {}, {},                                          # d(b1), d(b2), d(b3) = 0
            {(): 1, (b1,): 1, (b3,): 1, (b1, b2, b3): 1},          # d(a1)
            {(): 1, (b1,): 1, (b3,): 1, (b3, b2, b1): 1},          # d(a2)
        ]
        dga = DGA.abstract(gradings=[0, 0, 0, 1, 1], differential=diff,
                           ring=GroundRing.Z2, rot=0, num_components=1)
        augs = dga.augmentations()
        assert len(augs) == 5
        for e0, e1 in product(augs, augs):
            expected = {1: 1, 0: 2} if e0 is e1 else {0: 1}
            assert dga.lin_hom(e0, e1) == expected
        # Pairwise non-homotopic: every off-diagonal polynomial differs from the
        # diagonal one (the bilinearised invariant separates all 5 augmentations).
        diags = {frozenset(dga.lin_hom(e, e).items()) for e in augs}
        assert diags == {frozenset({1: 1, 0: 2}.items())}

    def test_bc_chekanov_eliashberg_table(self):
        """Bourgeois-Chantraine, Section 9, the Chekanov-Eliashberg knot over Z/2:
            d(a1) = 1 + b7 + b7 b6 b5 + b5 + b9 b8 b5
            d(a2) = 1 + b9 + b5 b6 b9
            d(a3) = 1 + b8 b7
            d(a4) = 1 + b8 b9
        3 augmentations; published table LCH^{eps_i,eps_i} = Z2[1] + Z2^2[0],
        LCH^{eps_i,eps_j} = Z2[0] for i != j; pairwise non-homotopic."""
        b5, b6, b7, b8, b9 = 1, 2, 3, 4, 5
        diff = [
            {}, {}, {}, {}, {},                                                  # d(b5..b9) = 0
            {(): 1, (b7,): 1, (b7, b6, b5): 1, (b5,): 1, (b9, b8, b5): 1},         # d(a1)
            {(): 1, (b9,): 1, (b5, b6, b9): 1},                                   # d(a2)
            {(): 1, (b8, b7): 1},                                                 # d(a3)
            {(): 1, (b8, b9): 1},                                                 # d(a4)
        ]
        dga = DGA.abstract(gradings=[0, 0, 0, 0, 0, 1, 1, 1, 1], differential=diff,
                           ring=GroundRing.Z2, rot=0, num_components=1)
        augs = dga.augmentations()
        assert len(augs) == 3
        for e0, e1 in product(augs, augs):
            expected = {1: 1, 0: 2} if e0 is e1 else {0: 1}
            assert dga.lin_hom(e0, e1) == expected

    def test_diagonal_agreement(self):
        """lin_hom(eps, eps, gm) == eps.lin_hom, and is a member of all_lin_hom."""
        for braid, ring in ((TREFOIL, 'Z3'), (FIG_EIGHT, 'Z3'), (M52_A, 'Z3')):
            dga = Leg(braid).dga(ring)
            members = {frozenset(p.items()) for p in dga.all_lin_hom()}
            for eps in dga.augmentations():
                assert dga.lin_hom(eps, eps) == eps.lin_hom
                assert frozenset(eps.lin_hom.items()) in members

    def test_diagonal_agreement_z2(self):
        dga = Leg('mK8_21').dga('Z2')
        for eps in dga.augmentations():
            assert dga.lin_hom(eps, eps) == eps.lin_hom

    def test_pair_independent_euler_characteristic(self):
        """chi(lin_hom(aug0, aug1, 0)) equals chi(eps.lin_hom) for every
        ordered pair -- cheap, strong invariance check."""
        for braid, ring in ((TREFOIL, 'Z3'), (FIG_EIGHT, 'Z3')):
            dga = Leg(braid).dga(ring)
            augs = dga.augmentations()
            single_chis = {_chi(a.lin_hom) for a in augs}
            assert len(single_chis) == 1
            expected = next(iter(single_chis))
            for e0, e1 in product(augs, augs):
                assert _chi(dga.lin_hom(e0, e1)) == expected

    def test_domain_checks(self):
        dga = Leg(TREFOIL).dga('Z3')
        other = Leg(FIG_EIGHT).dga('Z3')
        eps = dga.augmentations()[0]
        eps_other = other.augmentations()[0]
        with pytest.raises(ValueError, match='augmentations of this DGA'):
            dga.lin_hom(eps, eps_other)
        eps_gm2 = dga.augmentations(grading_mod=2)[0]
        with pytest.raises(ValueError, match='grading_mod'):
            dga.lin_hom(eps, eps_gm2)
        zlam = Leg(TREFOIL).dga('Zlambda')
        with pytest.raises(NotImplementedError):
            zlam.lin_hom(eps, eps)

    def test_as_str(self):
        dga = Leg(TREFOIL).dga('Z3')
        eps = dga.augmentations()[0]
        result = dga.lin_hom(eps, eps, as_str=True)
        assert isinstance(result, str)
        assert result == eps.format_poincare()

    def test_sabloff_bc_duality_knot_m52a(self):
        """Theorem 1.5 of Bourgeois-Chantraine (see _assert_bilin_duality_knot),
        exhaustively over all ordered augmentation pairs of the simplified
        M52_A DGA -- a knot whose bilinearized homology is spread to degree
        +-2, outside the H_*(S^1) boundary {-1,0,1}, so the |k|>=2 equality is
        not vacuous. Simplified first per the user's request (fewer
        augmentations, faster)."""
        for ring in ('Z3', 'Z5'):
            dga = Leg(M52_A).dga(ring).simplify()
            augs = dga.augmentations()
            for e0, e1 in product(augs, augs):
                _assert_bilin_duality_knot(dga, e0, e1)

    def test_sabloff_bc_duality_knot_mk9_45(self):
        """Same, on both atlas representatives of mK9_45: mK9_45.1 specifically
        has generators spanning gradings -2..2 and two distinct augmentation
        classes (10 augmentations, not rigid like M52_A), so this exercises
        the |k|>=2 equality non-vacuously across genuinely different pairs."""
        for i in range(2):
            dga = Leg(f'mK9_45.{i}').dga('Z2').simplify()
            augs = dga.augmentations()
            for e0, e1 in product(augs, augs):
                _assert_bilin_duality_knot(dga, e0, e1)

    def test_sabloff_bc_duality_knot_random_pairs(self):
        """Random sample of ordered augmentation pairs on a larger knot
        (mK7_1, 85 augmentations after simplification over Z/2) -- exhaustive
        O(k^2) pairing isn't the point at this scale, so sample instead."""
        rng = random.Random(0)
        dga = Leg('mK7_1').dga('Z2').simplify()
        augs = dga.augmentations()
        for _ in range(200):
            e0, e1 = rng.choice(augs), rng.choice(augs)
            _assert_bilin_duality_knot(dga, e0, e1)


# ---------------------------------------------------------------------------
# Section 4d: DGA homotopy (DGA.aug_homotopic / aug_homotopy_classes, cf.
# [NRSSZ, Augmentations are Sheaves, Section 5.3.2 "DGA homotopy"])
# ---------------------------------------------------------------------------

class TestAugHomotopy:

    def test_bc_trefoil_homotopy_classes(self):
        """Bourgeois-Chantraine, Bilinearised LCH, Section 9 (same DGA as
        test_bc_trefoil_table): no degree -1 generators, so DGA homotopy
        collapses to literal equality on G_0 -- 5 distinct augmentations,
        5 singleton classes."""
        b1, b2, b3 = 1, 2, 3
        diff = [
            {}, {}, {},
            {(): 1, (b1,): 1, (b3,): 1, (b1, b2, b3): 1},
            {(): 1, (b1,): 1, (b3,): 1, (b3, b2, b1): 1},
        ]
        dga = DGA.abstract(gradings=[0, 0, 0, 1, 1], differential=diff,
                           ring=GroundRing.Z2, rot=0, num_components=1)
        classes = dga.aug_homotopy_classes()
        assert sorted(len(c) for c in classes) == [1, 1, 1, 1, 1]
        augs = dga.augmentations()
        for e0, e1 in product(augs, augs):
            assert dga.aug_homotopic(e0, e1) == (e0 is e1)

    def test_bc_chekanov_eliashberg_homotopy_classes(self):
        """Same DGA as test_bc_chekanov_eliashberg_table: 3 augmentations,
        3 singleton classes."""
        b5, b6, b7, b8, b9 = 1, 2, 3, 4, 5
        diff = [
            {}, {}, {}, {}, {},
            {(): 1, (b7,): 1, (b7, b6, b5): 1, (b5,): 1, (b9, b8, b5): 1},
            {(): 1, (b9,): 1, (b5, b6, b9): 1},
            {(): 1, (b8, b7): 1},
            {(): 1, (b8, b9): 1},
        ]
        dga = DGA.abstract(gradings=[0, 0, 0, 0, 0, 1, 1, 1, 1], differential=diff,
                           ring=GroundRing.Z2, rot=0, num_components=1)
        classes = dga.aug_homotopy_classes()
        assert sorted(len(c) for c in classes) == [1, 1, 1]

    def test_negative_control_zp(self):
        """Hand-built: a1=1,a2=2 (deg 0), c=3 (deg -1); d(a1)=d(a2)=c. The
        homotopy system A*K=b (over Z/3) has A=[[1,1]] (row=c, cols=a1,a2),
        so it's consistent iff b1==b2. This is a dedicated check for
        matrix-orientation: get the row/column transpose backwards and this
        would silently invert one of these two answers."""
        diff = [{(3,): 1}, {(3,): 1}, {}]
        dga = DGA.abstract(gradings=[0, 0, -1], differential=diff,
                           ring=GroundRing.Zn(3), rot=0, num_components=1)
        e0 = Augmentation({1: 0, 2: 0, ('lambda', 0): 2}, dga, grading_mod=0)
        e1_consistent = Augmentation({1: 1, 2: 1, ('lambda', 0): 2}, dga, grading_mod=0)
        e1_inconsistent = Augmentation({1: 1, 2: 0, ('lambda', 0): 2}, dga, grading_mod=0)
        assert dga.aug_homotopic(e0, e1_consistent) is True
        assert dga.aug_homotopic(e0, e1_inconsistent) is False
        assert dga.aug_homotopic(e1_consistent, e0) is True
        assert dga.aug_homotopic(e1_inconsistent, e0) is False

    def test_negative_control_z2(self):
        """Same shape as test_negative_control_zp, over Z/2."""
        diff = [{(3,): 1}, {(3,): 1}, {}]
        dga = DGA.abstract(gradings=[0, 0, -1], differential=diff,
                           ring=GroundRing.Z2, rot=0, num_components=1)
        e0 = Augmentation({}, dga, grading_mod=0)
        e1_consistent = Augmentation({1: 1, 2: 1}, dga, grading_mod=0)
        e1_inconsistent = Augmentation({1: 1}, dga, grading_mod=0)
        assert dga.aug_homotopic(e0, e1_consistent) is True
        assert dga.aug_homotopic(e0, e1_inconsistent) is False

    def test_equivalence_relation(self):
        """Reflexive, symmetric, transitive on mK3_1 over Z/3 (gm 0, k=30)."""
        dga = Leg('mK3_1').dga('Z3')
        augs = dga.augmentations(grading_mod=0)
        n = len(augs)
        rel = [[dga.aug_homotopic(augs[i], augs[j]) for j in range(n)] for i in range(n)]
        assert all(rel[i][i] for i in range(n))
        assert all(rel[i][j] == rel[j][i] for i in range(n) for j in range(n))
        assert all(not (rel[i][j] and rel[j][k]) or rel[i][k]
                   for i in range(n) for j in range(n) for k in range(n))

    def test_regression_counts_mk3_1(self):
        """mK3_1 over Z/3: pin the known homotopy-class and augmentation counts."""
        dga = Leg('mK3_1').dga('Z3')
        assert len(dga.aug_homotopy_classes(grading_mod=0)) == 10
        assert len(dga.augmentations(grading_mod=0)) == 30
        assert len(dga.aug_homotopy_classes(grading_mod=1)) == 30
        assert len(dga.augmentations(grading_mod=1)) == 810

    def test_consistency_with_lin_hom(self):
        """Homotopic aug0,aug1 must have identical bilinearised rows/columns
        against every other augmentation (BC's own Thm `equivaugisom`'s
        structure, checked against this implementation's aug_homotopic)."""
        dga = Leg('mK3_1').dga('Z3')
        augs = dga.augmentations(grading_mod=0)
        sample = augs[:8]
        for e0, e1 in product(sample, sample):
            if dga.aug_homotopic(e0, e1):
                for e in sample:
                    assert dga.lin_hom(e0, e) == dga.lin_hom(e1, e)
                    assert dga.lin_hom(e, e0) == dga.lin_hom(e, e1)

    def test_simplify_class_count_invariance(self):
        """The multiset of class *sizes* is NOT simplify-invariant (raw
        augmentation counts scale by a ring-size factor when a destabilized
        G_{-1} generator disappears, exactly why aug_count needs Ng-Sabloff
        normalization rather than a raw count) -- but the *class count* is."""
        for ring in ('Z2', 'Z3'):
            dga = Leg('mK3_1').dga(ring)
            s = dga.simplify()
            assert len(dga.aug_homotopy_classes()) == len(s.aug_homotopy_classes())

    def test_domain_checks(self):
        dga = Leg(TREFOIL).dga('Z3')
        other = Leg(FIG_EIGHT).dga('Z3')
        eps = dga.augmentations()[0]
        eps_other = other.augmentations()[0]
        with pytest.raises(ValueError, match='augmentations of this DGA'):
            dga.aug_homotopic(eps, eps_other)
        eps_gm2 = dga.augmentations(grading_mod=2)[0]
        with pytest.raises(ValueError, match='grading_mod'):
            dga.aug_homotopic(eps, eps_gm2)
        zlam = Leg(TREFOIL).dga('Zlambda')
        with pytest.raises(NotImplementedError):
            zlam.aug_homotopic(eps, eps)
        composite_dga = DGA(Leg(TREFOIL), GroundRing.Zn(4))
        composite_aug = Augmentation({1: 1}, composite_dga)
        with pytest.raises(NotImplementedError):
            composite_dga.aug_homotopic(composite_aug, composite_aug)

    def test_max_search_guard(self):
        dga = Leg('mK3_1').dga('Z3')
        with pytest.raises(AugSearchLimitError):
            dga.aug_homotopy_classes(grading_mod=0, max_search=10)  # 30 augs -> 435 pairs > 10
        # max_search=None disables the check even though the same pair count exceeds 10.
        assert len(dga.aug_homotopy_classes(grading_mod=0, max_search=None)) == 10


# ---------------------------------------------------------------------------
# Section 5: Z[lambda] differential
# ---------------------------------------------------------------------------

class TestZDiff:

    def test_trefoil_zdiff_crossings_zero(self):
        zd = Leg(TREFOIL).dga('Zlambda').differential
        assert zd[0] == {}
        assert zd[1] == {}
        assert zd[2] == {}

    def test_trefoil_zdiff_cusp_has_lambda(self):
        zd = Leg(TREFOIL).dga('Zlambda').differential
        has_lambda = any(
            isinstance(letter, tuple) and letter[2] == 1
            for word in zd[-1] for letter in word
        )
        assert has_lambda

    def test_link_zlambda_two_lambda_kinds(self):
        d = Leg(LINK_2, maslov=[0, 0]).dga('Zlambda').differential
        basepoints = {letter for entry in d for word in entry for letter in word
                      if isinstance(letter, tuple)}
        assert any(c == 0 and k == 1 for _, c, k in basepoints)
        assert any(c == 1 and k == 1 for _, c, k in basepoints)

    def test_zn_differential_link_symbolic(self):
        d = Leg(LINK_2, maslov=[0, 0]).dga('Z3').differential
        basepoints = {letter for entry in d for word in entry for letter in word
                      if isinstance(letter, tuple)}
        assert any(c == 0 and k == 1 for _, c, k in basepoints)
        assert any(c == 1 and k == 1 for _, c, k in basepoints)

    def test_atlas_basepoint_letters_always_standalone(self):
        """Every basepoint letter comes from a right-cusp constant term and so
        never multiplies a nonempty chord word (only simplify()'s
        destabilization can create a mixed word -- see
        test_two_sided_destabilization)."""
        for name, braids in ATLAS.items():
            for b in braids:
                d = Leg(b).dga('Zlambda').differential
                for poly in d:
                    for word in poly:
                        if any(isinstance(g, tuple) for g in word):
                            assert len(word) == 1, \
                                f"{name}: {b} has a non-standalone basepoint letter in {word}"


# ---------------------------------------------------------------------------
# Section 5b: Z/n augmentations for links
# ---------------------------------------------------------------------------

class TestZnLinkAugmentations:

    def test_augmentations_nonempty(self):
        augs = Leg(HOPF, maslov=HOPF_MASLOV).dga('Z3').augmentations()
        assert len(augs) == 7

    def test_lambda_keys_in_data(self):
        augs = Leg(HOPF, maslov=HOPF_MASLOV).dga('Z3').augmentations()
        for a in augs:
            assert ('lambda', 0) in a.data
            assert ('lambda', 1) in a.data

    def test_lambda_values_are_units(self):
        from math import gcd
        n = 3
        augs = Leg(HOPF, maslov=HOPF_MASLOV).dga('Z3').augmentations()
        for a in augs:
            for c in (0, 1):
                v = a.data[('lambda', c)]
                assert gcd(v, n) == 1, f"lambda_{c}={v} is not a unit mod {n}"

    def test_knot_default_lambda_preserved(self):
        augs = Leg(TREFOIL).dga('Z3').augmentations()
        assert len(augs) == 10
        assert all(a.data.get(('lambda', 0)) == 2 for a in augs)

    def test_knot_lambda_override_zero_augs(self):
        augs = Leg(TREFOIL).dga('Z3').augmentations(lambda_values={0: 1})
        assert len(augs) == 0

    def test_lambda_values_param_changes_result(self):
        dga = Leg(HOPF, maslov=HOPF_MASLOV).dga('Z3')
        fixed_augs = dga.augmentations(lambda_values={0: 1})
        assert isinstance(fixed_augs, list)
        assert all(a.data[('lambda', 0)] == 1 for a in fixed_augs)

    def test_lin_hom_grading_mod_nonzero(self):
        dga = Leg(HOPF, maslov=HOPF_MASLOV).dga('Z3')
        augs = dga.augmentations(grading_mod=2)
        assert len(augs) == 7
        lh = augs[0].lin_hom
        assert isinstance(lh, dict)
        set_gm2 = {frozenset(a.lin_hom.items()) for a in augs}
        set_gm0 = {frozenset(a.lin_hom.items()) for a in dga.augmentations(grading_mod=0)}
        assert set_gm2 == set_gm0

    @pytest.mark.parametrize("ring,n", [("Z3", 3), ("Z5", 5), ("Z7", 7)])
    def test_lambda_product_condition(self, ring, n):
        augs = Leg(HOPF, maslov=HOPF_MASLOV).dga(ring).augmentations()
        assert augs, f"no augmentations found over {ring}"
        for a in augs:
            prod = a.data[('lambda', 0)] * a.data[('lambda', 1)] % n
            assert prod == 1, f"λ_0·λ_1 = {prod} ≠ 1 mod {n}"

    @pytest.mark.parametrize("maslov", [[1, 0], [0, 1], [1, 1], [0, 0]])
    def test_lambda_product_condition_maslov_independent(self, maslov):
        n = 5
        augs = Leg(HOPF, maslov=maslov).dga('Z5').augmentations()
        for a in augs:
            prod = a.data[('lambda', 0)] * a.data[('lambda', 1)] % n
            assert prod == 1, f"maslov={maslov}: λ_0·λ_1 = {prod} ≠ 1 mod {n}"

    @pytest.mark.parametrize("ring", ["Z2", "Z3", "Z5"])
    def test_hopf_lin_hom_profiles_ring_independent(self, ring):
        """LCH profile set for the Hopf link is the same over Z/2, Z/3, Z/5."""
        augs = Leg(HOPF, maslov=HOPF_MASLOV).dga(ring).augmentations()
        profiles = {frozenset(a.lin_hom.items()) for a in augs}
        expected = {
            frozenset({0: 1, 1: 1}.items()),
            frozenset({0: 2, 1: 2}.items()),
        }
        assert profiles == expected

    def test_hopf_lin_hom_values_z3(self):
        """Concrete LCH values for the Hopf link over Z/3: 6 augs give {0:1,1:1}, 1 gives {0:2,1:2}."""
        augs = Leg(HOPF, maslov=HOPF_MASLOV).dga('Z3').augmentations()
        from collections import Counter
        counts = Counter(frozenset(a.lin_hom.items()) for a in augs)
        assert counts[frozenset({0: 1, 1: 1}.items())] == 6
        assert counts[frozenset({0: 2, 1: 2}.items())] == 1

    def test_three_copy_unknot_basic(self):
        """3-copy of the unknot: 3 components, tb=-9, rot=(0,0,0)."""
        lk = Leg(THREE_COPY_UNKNOT, maslov=THREE_COPY_MASLOV)
        assert lk.num_components == 3
        assert lk.tb == -9
        assert lk.rot == (0, 0, 0)

    def test_three_copy_unknot_dga_valid(self):
        """DGA of the 3-copy of the unknot satisfies d^2=0 and has 9 generators."""
        dga = Leg(THREE_COPY_UNKNOT, maslov=THREE_COPY_MASLOV).dga()
        assert dga.check_d_squared()
        total_gens = sum(len(s) for s in dga._gens_spaces)
        assert total_gens == 9

    @pytest.mark.parametrize("ring", ["Z2", "Z3", "Z5"])
    def test_three_copy_unknot_unique_graded_aug(self, ring):
        """3-copy of the unknot has exactly one Z-graded augmentation, with lin_hom {1:6, -1:3}."""
        augs = Leg(THREE_COPY_UNKNOT, maslov=THREE_COPY_MASLOV).dga(ring).augmentations(grading_mod=0)
        assert len(augs) == 1
        assert augs[0].lin_hom == {1: 6, -1: 3}

    def test_three_copy_unknot_aug_count(self):
        """Normalized augmentation count for the 3-copy of the unknot is 2."""
        assert Leg(THREE_COPY_UNKNOT, maslov=THREE_COPY_MASLOV).dga().aug_count() == 2

    def test_three_copy_unknot_dga_isomorphic_z2(self):
        """DGA of 3-copy of unknot is isomorphic (up to generator permutation) to the target over Z/2."""
        dga = Leg(THREE_COPY_UNKNOT, maslov=THREE_COPY_MASLOV).dga()
        target = {
            1: frozenset([frozenset([8, 4]), frozenset([7, 6])]),
            2: frozenset([frozenset([9, 5]), frozenset([4, 8])]),
            3: frozenset([frozenset([5, 9]), frozenset([6, 7])]),
            4: frozenset([frozenset([9, 6])]),
            5: frozenset([frozenset([6, 8])]),
            6: frozenset(),
            7: frozenset([frozenset([8, 9])]),
            8: frozenset(),
            9: frozenset(),
        }
        assert _find_dga_bijection_z2(dga, target) is not None

    def test_three_copy_unknot_dga_lambda_consistent(self):
        """The bijection found over Z/2 extends consistently to the lambda labels."""
        dga_z2 = Leg(THREE_COPY_UNKNOT, maslov=THREE_COPY_MASLOV).dga()
        dga_lam = Leg(THREE_COPY_UNKNOT, maslov=THREE_COPY_MASLOV).dga('Zlambda')
        target_z2 = {
            1: frozenset([frozenset([8, 4]), frozenset([7, 6])]),
            2: frozenset([frozenset([9, 5]), frozenset([4, 8])]),
            3: frozenset([frozenset([5, 9]), frozenset([6, 7])]),
            4: frozenset([frozenset([9, 6])]),
            5: frozenset([frozenset([6, 8])]),
            6: frozenset(),
            7: frozenset([frozenset([8, 9])]),
            8: frozenset(),
            9: frozenset(),
        }
        # target lambda: a_j (j in {1,2,3}) has lambda_j (0-indexed: j-1)
        target_lam = {1: 0, 2: 1, 3: 2}
        sigma = _find_dga_bijection_z2(dga_z2, target_z2)
        assert sigma is not None
        # Extract which component each generator's lambda belongs to
        our_lam = {}
        for i, d in enumerate(dga_lam.differential):
            if isinstance(d, dict):
                for word in d:
                    for letter in word:
                        if isinstance(letter, tuple) and letter[2] == -1:
                            our_lam[i + 1] = letter[1]
        # Check component mapping induced by sigma is a bijection
        comp_map = {}
        for g, our_c in our_lam.items():
            target_c = target_lam.get(sigma[g])
            if target_c is None:
                assert False, f'sigma({g})={sigma[g]} has no lambda label in target'
            if our_c in comp_map:
                assert comp_map[our_c] == target_c, 'lambda component mapping is inconsistent'
            comp_map[our_c] = target_c
        assert len(comp_map) == 3 and set(comp_map.values()) == {0, 1, 2}


# ---------------------------------------------------------------------------
# Section 6: Cup product
# ---------------------------------------------------------------------------

class TestCupProduct:

    def test_double_products_returns_square_table(self):
        augm = Leg(FIG_EIGHT).augmentations()[0]
        table, basis = augm.double_products()
        n = len(basis)
        assert len(table) == n
        assert all(len(row) == n for row in table)

    def test_double_products_entries_are_cohom_coords(self):
        """Every non-'.' entry is a list of valid 0-indexed positions into co_basis."""
        augm = Leg(FIG_EIGHT).augmentations()[0]
        table, basis = augm.double_products()
        n = len(basis)
        for row in table:
            for entry in row:
                assert entry == '.' or (
                    isinstance(entry, list) and
                    all(isinstance(i, int) and 0 <= i < n for i in entry)
                )

    @pytest.mark.parametrize('name', [
        'mK3_1', 'K4_1',  'mK5_1', 'mK5_2',
        'K6_1',  'mK6_2', 'K7_3',  'mK7_2',
        'mK7_1', 'mK7_5', 'mK7_7',
        'K9_46', 'mK9_44', 'mK9_45', 'mK9_47',
    ])
    def test_double_products_associative(self, name):
        """Cup product satisfies (a·b)·c == a·(b·c) for every basis triple."""
        augm = Leg(ATLAS[name][0]).augmentations()[0]
        table, basis = augm.double_products()
        n = len(basis)

        def mul(x, y):
            result = set()
            for j in x:
                for k in y:
                    entry = table[j][k]
                    if entry != '.':
                        result.symmetric_difference_update(entry)
            return frozenset(result)

        for a in range(n):
            for b in range(n):
                for c in range(n):
                    assert mul(mul({a}, {b}), {c}) == mul({a}, mul({b}, {c})), \
                        f"associativity fails at ({a},{b},{c}) for {name}"

    def test_trefoil_cup_product_sabloff(self):
        """Sabloff et al Example (lines 744-756): the standard trefoil has an augmentation
        where the two degree-0 basis elements b, c multiply to give the unique degree-1
        element a, with all other products zero, and the product is commutative."""
        for augm in Leg(TREFOIL).augmentations():
            table, basis = augm.double_products()
            if table[1][2] == '.':
                continue
            assert len(basis) == 3
            assert table[1][2] == [0]   # b * c = a
            assert table[2][1] == [0]   # c * b = a (commutative)
            assert all(table[i][j] == '.'
                       for i in range(3) for j in range(3)
                       if (i, j) not in [(1, 2), (2, 1)])
            return
        assert False, "no trefoil augmentation with non-trivial cup product found"

    def test_mK9_45_has_nontrivial_cup_products(self):
        """Sabloff et al Remark (lines 855-861): mK9_45 has augmentations with
        non-trivial (non-zero) cup products."""
        augms = Leg(ATLAS['mK9_45'][0]).augmentations()
        for augm in augms:
            table, basis = augm.double_products()
            if any(table[j][k] != '.' for j in range(len(basis)) for k in range(len(basis))):
                return
        assert False, "expected a non-trivial cup product for mK9_45"

    def test_mK9_47_has_noncommutative_cup_products(self):
        """Sabloff et al: mK9_47 has augmentations with non-commutative cup products."""
        augms = Leg(ATLAS['mK9_47'][0]).augmentations()
        for augm in augms:
            table, basis = augm.double_products()
            n = len(basis)
            if any(table[j][k] != table[k][j] for j in range(n) for k in range(n)):
                return
        assert False, "expected non-commutative cup products for mK9_47"

    def test_double_products_grading(self):
        """Cup product of degree-p and degree-q elements lies in degree p+q+1 (Maslov).

        Derivation: d₂(c) has pairs [a,b] with |a|+|b| = |c|-1 (DGA diff lowers by 1),
        so m₂(α,β)(c) can only be nonzero when |α|+|β| = |c|-1, i.e. |m₂(α,β)| = |α|+|β|+1.
        """
        augm = Leg(TREFOIL).augmentations()[0]
        table, co_basis = augm.double_products()
        if not co_basis:
            pytest.skip("no cohomology basis")
        gr = augm.dga.leg.grading
        deg = [gr[cb[0] - 1] for cb in co_basis]
        n = len(co_basis)
        for j in range(n):
            for k in range(n):
                if table[j][k] != '.':
                    expected = deg[j] + deg[k] + 1
                    for idx in table[j][k]:
                        assert deg[idx] == expected, (
                            f"table[{j}][{k}] → co_basis[{idx}] has degree {deg[idx]}, "
                            f"expected {expected} = {deg[j]}+{deg[k]}+1"
                        )

    def test_dual_cobasis_are_cochain_cocycles(self):
        """Every dual basis element used as m₂ input is a cochain-cocycle (d₁ᵀ = 0).

        The m₂ formula is the adjoint of d₂ and requires cochain-cocycle inputs.
        This checks that double_products(return_dual_basis=True) exposes inputs
        satisfying d₁ᵀ(α) = 0 for each α in dual_co_basis.
        """
        for label, braid in [('trefoil', TREFOIL), ('mK9_47', ATLAS['mK9_47'][0])]:
            augm = Leg(braid).augmentations()[0]
            allg = list(range(1, len(augm.dga.gradings) + 1))
            # d1[r][c] = coefficient of generator r+1 in d₁(generator c+1)
            d1 = _bilin_diff_mat_zp(allg, allg, augm.dga.differential, augm.data, augm.data, 2)
            _, _, dual_co_basis = augm.double_products(return_dual_basis=True)

            def apply_d1T(gen_support):
                # d₁ᵀ(h) = {a : h appears in d₁(a)}, summed over h in gen_support
                return {c + 1 for c in range(len(allg))
                        if sum(d1[h - 1][c] for h in gen_support) % 2}

            for alpha in dual_co_basis:
                d1T = apply_d1T(alpha)
                assert not d1T, (
                    f"dual basis element {alpha} has d₁ᵀ = {sorted(d1T)} ≠ 0 for {label}"
                )

    @slow  # CEKSW cup-product code is rarely touched; set RUN_SLOW=1 to run
    @pytest.mark.parametrize('k,l,m', [(8, 4, 1), (8, 5, 1)])
    def test_ceksw_knot_cup_products(self, k, l, m):
        """[CEKSW11] §3 Theorem: the (k,l,m) family knot has normalized aug_count 1.0,
        7-dimensional LCH at grades ±a, ±b, ±c, +1, and 9 specific cup products.

        Uses (8,4,1) [grades 3,6,2] and (8,5,1) [grades 2,6,3] — ~15s and ~50s each.
        All augmentations yield the same cohomology ring for these cases.
        """
        grade_a, grade_b, grade_c = k-l-1, k-m-1, l-m-1
        leg = _ceksw_knot(k, l, m)
        dga = leg.dga()
        assert dga.aug_count() == 1.0  # Ng-Sabloff normalized invariant (lines 795-853)
        augm = leg.augmentations()[0]  # all augmentations give the same ring

        # LCH is 7-dimensional with dim=1 at each of the predicted grades
        lh = augm.lin_hom
        for g in (grade_a, -grade_a, grade_b, -grade_b, grade_c, -grade_c, 1):
            assert lh.get(g, 0) == 1, f"({k},{l},{m}): expected dim 1 at grade {g}"
        assert sum(lh.values()) == 7

        # Cup products: each grade appears once so grade uniquely identifies the class
        table, co_basis = augm.double_products()
        gr = leg.grading
        grade_to_idx = {gr[cb[0] - 1]: i for i, cb in enumerate(co_basis)}

        def cup(g1, g2):
            return table[grade_to_idx[g1]][grade_to_idx[g2]]

        # Left column: Poincare duality pairings
        t_idx = grade_to_idx[1]
        for g in (grade_a, grade_b, grade_c):
            assert cup(g, -g)  == [t_idx], f"({k},{l},{m}): [+{g}]u[-{g}] should be [t]"
            assert cup(-g, g)  == [t_idx], f"({k},{l},{m}): [-{g}]u[+{g}] should be [t]"

        # Right column: non-symmetric products distinguishing K from its Legendrian mirror
        assert cup(grade_c,  -grade_b) == [grade_to_idx[-grade_a]]  # [c1]u[b2] = [a2]
        assert cup(grade_a,   grade_c) == [grade_to_idx[ grade_b]]  # [a1]u[c1] = [b1]
        assert cup(-grade_b,  grade_a) == [grade_to_idx[-grade_c]]  # [b2]u[a1] = [c2]

        # Exactly 9 nonzero products
        n = len(co_basis)
        total_nonzero = sum(table[j][kk] != '.' for j in range(n) for kk in range(n))
        assert total_nonzero == 9, f"({k},{l},{m}): expected 9 nonzero products, got {total_nonzero}"


# ---------------------------------------------------------------------------
# Section 7: Ruling invariant
# ---------------------------------------------------------------------------

class TestRulings:

    def test_trefoil_rulings_count(self):
        assert len(Leg(TREFOIL).rulings()) == 3

    def test_trefoil_ruling_invariant(self):
        assert Leg(TREFOIL).ruling_invariant() == {0: 2, 2: 1}

    def test_fig_eight_ruling_invariant(self):
        assert Leg(FIG_EIGHT).ruling_invariant() == {0: 1}

    def test_chekanov_pair_rulings_differ(self):
        assert Leg(M52_A).ruling_invariant() != Leg(M52_B).ruling_invariant()

    def test_ruling_implies_augmentation(self):
        """A knot with rulings has augmentations (Fuchs-Ishkhanov).
        Checked for all atlas entries through 9 crossings."""
        for name, braids in ATLAS.items():
            # parse crossing number: strip optional 'm' and leading 'K'
            s = name.lstrip('m')[1:]
            if int(s.split('_')[0].split('n')[0]) > 9:
                continue
            for b in braids:
                k = Leg(b)
                if k.rot == 0 and k.rulings():
                    # one_aug (existence only) rather than enumerating all
                    # augmentations -- same assertion, ~10x faster on this sweep.
                    assert k.one_aug() is not None, \
                        f"rulings but no augmentations: {name}"

    def test_rulings_z_graded_raises_for_nonzero_rot_link(self):
        with pytest.raises(ValueError):
            Leg(LINK_2, maslov=[0, 0]).rulings(grading_mod=0)

    def test_rulings_incompatible_mod_raises(self):
        with pytest.raises(ValueError):
            Leg(LINK_2, maslov=[0, 0]).rulings(grading_mod=3)

    def test_ruling_invariant_propagates_guard(self):
        with pytest.raises(ValueError):
            Leg(LINK_2, maslov=[0, 0]).ruling_invariant(grading_mod=0)

    def test_format_ruling_invariant_trefoil(self):
        assert Leg(TREFOIL).format_ruling_invariant() == 'z^2 + 2*z^0'

    def test_format_ruling_invariant_fig_eight_ungraded(self):
        assert Leg(FIG_EIGHT).format_ruling_invariant(grading_mod=1) == 'z^2 + z^0'

    def test_format_ruling_invariant_zero(self):
        assert Leg(ATLAS['K3_1'][0]).format_ruling_invariant(grading_mod=2) == '0'

    # --- ruling_summary tests ---

    def test_ruling_summary_path_equivalence(self):
        """ruling_invariant gives the same result via summary path and fallback path."""
        diagrams = [TREFOIL, FIG_EIGHT, M52_A, M52_B]
        for braid in diagrams:
            for m in [0, 1, 2, 3, 4]:
                k_fallback = Leg(braid)
                k_summary = Leg(braid)
                k_summary.ruling_summary()   # prime summary cache
                assert k_fallback.ruling_invariant(m) == k_summary.ruling_invariant(m), \
                    f"mismatch for braid={braid}, grading_mod={m}"

    def test_ruling_summary_link_path_equivalence(self):
        """Summary and fallback paths agree for a link on valid grading_mod values."""
        for m in [1, 2]:   # rot=(1,1) so grading_mod=0 is invalid; 2|2*1 so m=2 is valid
            k_fallback = Leg(LINK_2, maslov=[0, 0])
            k_summary = Leg(LINK_2, maslov=[0, 0])
            k_summary.ruling_summary()
            assert k_fallback.ruling_invariant(m) == k_summary.ruling_invariant(m), \
                f"mismatch for LINK_2, grading_mod={m}"

    def test_ruling_summary_sentinel(self):
        """Trefoil has all switches at degree 0 -> single N=0 bucket."""
        assert Leg(TREFOIL).ruling_summary() == {0: {0: 2, 2: 1}}

    def test_ruling_summary_sentinel_invariant_unchanged(self):
        """ruling_invariant is the same before and after ruling_summary for trefoil."""
        for m in [0, 1, 2, 3]:
            k1 = Leg(TREFOIL)
            k2 = Leg(TREFOIL)
            k2.ruling_summary()
            assert k1.ruling_invariant(m) == k2.ruling_invariant(m)

    def test_ruling_summary_multiple_buckets_sum_to_ungraded(self):
        """For a knot with >= 2 N-buckets, the bucket polys sum to ruling_invariant(1)."""
        # Find an atlas knot with > 1 bucket key; search 6-8 crossing knots.
        found = None
        for name, braids in ATLAS.items():
            s = name.lstrip('m')[1:]
            cx = int(s.split('_')[0].split('n')[0])
            if cx < 6 or cx > 8:
                continue
            for b in braids:
                k = Leg(b)
                if k.rot != 0:
                    continue
                summary = k.ruling_summary()
                if len(summary) >= 2:
                    found = k
                    break
            if found is not None:
                break
        assert found is not None, "no atlas knot with >= 2 N-buckets found in 6-8 crossings"
        summary = found.ruling_summary()
        # Sum all bucket polynomials
        total: Counter = Counter()
        for poly in summary.values():
            total.update(poly)
        assert dict(total) == found.ruling_invariant(grading_mod=1)

    def test_ruling_summary_out_of_domain_raises_z_graded(self):
        """After ruling_summary(), ruling_invariant(0) raises for non-zero rot link."""
        k = Leg(LINK_2, maslov=[0, 0])
        k.ruling_summary()
        with pytest.raises(ValueError):
            k.ruling_invariant(grading_mod=0)

    def test_ruling_summary_out_of_domain_raises_incompatible_mod(self):
        """After ruling_summary(), ruling_invariant(3) raises for rot=(1,1) link (3 ∤ 2)."""
        k = Leg(LINK_2, maslov=[0, 0])
        k.ruling_summary()
        with pytest.raises(ValueError):
            k.ruling_invariant(grading_mod=3)

    def test_ruling_summary_caching(self):
        """ruling_summary() returns the same object on repeated calls."""
        k = Leg(TREFOIL)
        s1 = k.ruling_summary()
        s2 = k.ruling_summary()
        assert s1 is s2


# ---------------------------------------------------------------------------
# Section 8: check_d_squared
# ---------------------------------------------------------------------------

class TestCheckDSquared:

    def test_atlas_d_squared_zero(self):
        """Every braid in ATLAS satisfies d^2 = 0 over Z/2."""
        for name, braids in ATLAS.items():
            for b in braids:
                assert Leg(b).dga().check_d_squared(), \
                    f"d^2 != 0 for {name}: {b}"

    def test_noncommutativity_detected(self):
        """
        Reversing the word (7,2,4) to (4,2,7) in d(gen 8) of M52_A breaks d^2=0.
        The monomials differ only in order, which matters in the noncommutative algebra.
        """
        k = Leg(M52_A)
        d_bad = copy.deepcopy(k.dga().differential)
        poly = d_bad[7]
        assert (7, 2, 4) in poly and (4, 2, 7) not in poly
        poly[(4, 2, 7)] = poly.pop((7, 2, 4))
        assert k.dga().check_d_squared(), "original should satisfy d^2 = 0"
        bad_dga = DGA(k, GroundRing.Z2)
        bad_dga._differential = d_bad
        assert not bad_dga.check_d_squared(), "permuted monomial should break d^2 = 0"


# ---------------------------------------------------------------------------
# Section 9: check_d_squared_z  (DGA over Z[λ])
# ---------------------------------------------------------------------------

class TestCheckDSquaredZ:

    def test_atlas_d_squared_z_zero(self):
        """Every braid in ATLAS satisfies d^2 = 0 over Z[λ]."""
        for name, braids in ATLAS.items():
            for b in braids:
                assert Leg(b).dga('Zlambda').check_d_squared(), \
                    f"d^2 != 0 over Z[λ] for {name}: {b}"

    def test_commuted_monomial_detected(self):
        """Commuting [1,3] → [3,1] in d(gen 7) of 4_1 breaks d^2=0."""
        k = Leg(FIG_EIGHT)
        zlam = k.dga('Zlambda')
        d_bad = copy.deepcopy(zlam.differential)
        d_bad[6][(3, 1)] = d_bad[6].pop((1, 3))
        assert zlam.check_d_squared(), "original should satisfy d^2 = 0"
        bad_dga = DGA(k, GroundRing.ZLAMBDA)
        bad_dga._differential = d_bad
        assert not bad_dga.check_d_squared(), "commuted word should break d^2 = 0"

    def test_wrong_sign_detected(self):
        """Flipping the sign of [7,8,11] in d(gen 12) of 4_1 from -1 to +1 breaks d^2=0."""
        k = Leg(FIG_EIGHT)
        zlam = k.dga('Zlambda')
        d_bad = copy.deepcopy(zlam.differential)
        assert d_bad[11][(7, 8, 11)] == -1
        d_bad[11][(7, 8, 11)] = +1
        assert zlam.check_d_squared(), "original should satisfy d^2 = 0"
        bad_dga = DGA(k, GroundRing.ZLAMBDA)
        bad_dga._differential = d_bad
        assert not bad_dga.check_d_squared(), "wrong sign should break d^2 = 0"


# ---------------------------------------------------------------------------
# Section 9b: DGA.abstract() round-trip (Leg-less DGA)
# ---------------------------------------------------------------------------

def _aug_key(aug):
    return frozenset(aug.data.items())


def _lin_hom_summary_key(summary):
    return {m: sorted(frozenset(poly.items()) for poly, _ in pairs)
            for m, pairs in summary.items()}


def _to_abstract(geo):
    """Build an equivalent DGA.abstract(...) copy of a geometric DGA."""
    abstract = DGA.abstract(
        gradings=geo.gradings,
        differential=copy.deepcopy(geo.differential),
        ring=geo.ring,
        rot=geo.rot,
        num_components=geo.num_components,
    )
    assert abstract.leg is None
    return abstract


class TestDGAAbstractRoundTrip:
    """DGA.abstract() must reproduce every algebraic method of the geometric DGA
    it was copied from, with leg=None throughout — the Leg-less path is faithful
    before simplify() relies on it."""

    def test_check_d_squared_zlambda(self):
        for braid in (TREFOIL, FIG_EIGHT, LINK_2):
            geo = Leg(braid).dga('Zlambda')
            abstract = _to_abstract(geo)
            assert geo.check_d_squared() is True
            assert abstract.check_d_squared() is True

    def test_check_d_squared_zlambda_detects_corruption(self):
        """A hand-corrupted differential injected via DGA.abstract also fails,
        same as the DGA(leg, ...) + _differential override used elsewhere."""
        zlam = Leg(FIG_EIGHT).dga('Zlambda')
        d_bad = copy.deepcopy(zlam.differential)
        d_bad[11][(11, 8, 7)] = +1
        abstract = DGA.abstract(
            gradings=zlam.gradings, differential=d_bad, ring=GroundRing.ZLAMBDA,
            rot=zlam.rot, num_components=zlam.num_components,
        )
        assert not abstract.check_d_squared()

    def test_augmentations_all_lin_hom_aug_count_lin_hom_summary_zp(self):
        cases = [
            (Leg(TREFOIL), GroundRing.Zn(3)),
            (Leg(HOPF, maslov=HOPF_MASLOV), GroundRing.Zn(3)),
            (Leg(M52_A), GroundRing.Zn(3)),
        ]
        for leg, ring in cases:
            geo = leg.dga(ring)
            abstract = _to_abstract(geo)

            assert {_aug_key(a) for a in abstract.augmentations()} == \
                   {_aug_key(a) for a in geo.augmentations()}

            assert {frozenset(d.items()) for d in abstract.all_lin_hom()} == \
                   {frozenset(d.items()) for d in geo.all_lin_hom()}

            assert abstract.aug_count() == pytest.approx(geo.aug_count())

            assert _lin_hom_summary_key(abstract.lin_hom_summary()) == \
                   _lin_hom_summary_key(geo.lin_hom_summary())


# ---------------------------------------------------------------------------
# Section 9c: DGA.simplify()
# ---------------------------------------------------------------------------

def _valid_grading_mods(rot):
    """grading_mod values for which augmentations()/all_lin_hom() are defined:
    divisors of gcd(2*rot_c over all components c), or {0, 1} when that gcd is 0."""
    rots = rot if isinstance(rot, tuple) else (rot,)
    g = 0
    for r in rots:
        g = _gcd(g, 2 * r)
    if g == 0:
        return [0, 1]
    return [d for d in range(1, g + 1) if g % d == 0]


class TestDGASimplify:
    """DGA.simplify(): algebraic handle cancellation by stable tame
    equivalence. Returns a new DGA.abstract(...); the existing algebraic
    methods on it are tested for agreement with the un-simplified geometric
    DGA."""

    def test_check_d_squared_zlambda(self):
        for braid in (TREFOIL, FIG_EIGHT, LINK_2):
            dga = Leg(braid).dga('Zlambda')
            assert dga.simplify().check_d_squared() is True

    def test_check_d_squared_zlambda_atlas_sweep(self):
        """check_d_squared() is cheap (no augmentation search), so this sweeps
        the whole atlas rather than a few hand-picked diagrams -- the
        broadest correctness check for simplify()'s interaction with
        Z[lambda]."""
        for name, braids in ATLAS.items():
            for b in braids:
                assert Leg(b).dga('Zlambda').simplify().check_d_squared(), \
                    f"simplified d^2 != 0 over Z[λ] for {name}: {b}"

    def test_two_sided_destabilization(self):
        """Hand-built worked example: one component, one basepoint t.
        d(x) = t*y*t^-1 + a*b, d(z) = y*a.  The unique pivot
        is (x, y), with y sandwiched between t and t^-1 -- exercising the
        genuinely two-sided noncommutative destabilization Y = -t^-1*(a*b)*t,
        not just bookkeeping.  Survivors a, b, z; d(z) = -t^-1*a*b*t*a."""
        diff = [
            {}, {},                                                # d(a), d(b)
            {},                                                     # d(y)
            {(('lambda', 0, 1), 3, ('lambda', 0, -1)): 1, (1, 2): 1},  # d(x) = t*y*t^-1 + a*b
            {(3, 1): 1},                                            # d(z) = y*a
        ]
        dga = DGA.abstract(
            gradings=[0, 0, 0, 1, 1], differential=diff,
            ring=GroundRing.ZLAMBDA, rot=0, num_components=1,
            names=['a', 'b', 'y', 'x', 'z'],
        )
        assert dga.check_d_squared() is True
        s = dga.simplify()
        assert s.names == ['a', 'b', 'z']
        assert s.gradings == [0, 0, 1]
        a_idx, b_idx, z_idx = 1, 2, 3
        expected_z_diff = {(('lambda', 0, -1), a_idx, b_idx, ('lambda', 0, 1), a_idx): -1}
        assert s.differential[z_idx - 1] == expected_z_diff
        assert s.check_d_squared() is True

    def test_shrinks_when_pivot_exists(self):
        # TREFOIL/LINK_2's specific braid words here happen to have no eligible
        # pivot (already minimal for this greedy search); FIG_EIGHT does, and
        # is the one diagram in this module asserted to actually shrink.
        dga = Leg(FIG_EIGHT).dga('Zlambda')
        assert len(dga.simplify().gradings) < len(dga.gradings)

    def test_invariance_zp(self):
        cases = [
            (Leg(TREFOIL), GroundRing.Zn(3)),
            (Leg(HOPF, maslov=HOPF_MASLOV), GroundRing.Zn(3)),
            (Leg(M52_A), GroundRing.Zn(3)),
        ]
        for leg, ring in cases:
            dga = leg.dga(ring)
            s = dga.simplify()
            for gm in _valid_grading_mods(leg.rot):
                assert {frozenset(d.items()) for d in s.all_lin_hom(gm)} == \
                       {frozenset(d.items()) for d in dga.all_lin_hom(gm)}
                if gm == 0 or gm % 2 == 1:  # aug_count undefined for even gm > 0
                    assert s.aug_count(gm) == pytest.approx(dga.aug_count(gm))
            assert _lin_hom_summary_key(s.lin_hom_summary()) == \
                   _lin_hom_summary_key(dga.lin_hom_summary())

    def test_invariance_z2(self):
        for braid in (TREFOIL, FIG_EIGHT, LINK_2):
            leg = Leg(braid)
            dga = leg.dga('Z2')
            s = dga.simplify()
            for gm in _valid_grading_mods(leg.rot):
                assert {frozenset(d.items()) for d in s.all_lin_hom(gm)} == \
                       {frozenset(d.items()) for d in dga.all_lin_hom(gm)}
                if gm == 0 or gm % 2 == 1:  # aug_count undefined for even gm > 0
                    assert s.aug_count(gm) == pytest.approx(dga.aug_count(gm))
            assert _lin_hom_summary_key(s.lin_hom_summary()) == \
                   _lin_hom_summary_key(dga.lin_hom_summary())

    def test_idempotent(self):
        for braid in (TREFOIL, FIG_EIGHT, LINK_2):
            s = Leg(braid).dga('Zlambda').simplify()
            assert len(s.simplify().gradings) == len(s.gradings)

    def test_termination_guard_no_eligible_pivot(self):
        """A hand-built d(x) = y + a*b + a*y: y appears in d(x) in two monomials
        (the bare (y,) term and the a*y term), so the 'y not in u' termination
        guard correctly finds no pivot -- simplify() must leave (x, y)
        uncancelled rather than attempt a non-terminating elimination."""
        diff = [
            {(2,): 1, (3, 4): 1, (3, 2): 1},  # d(x) = y + a*b + a*y
            {},  # d(y) = 0
            {},  # d(a) = 0
            {},  # d(b) = 0
        ]
        dga = DGA.abstract(
            gradings=[2, 1, 1, 1], differential=diff,
            ring=GroundRing.ZLAMBDA, rot=0, num_components=1,
        )
        assert dga.check_d_squared() is True
        s = dga.simplify()
        assert len(s.gradings) == len(dga.gradings)
        assert s.check_d_squared() is True

    def test_x_in_own_differential_guard(self):
        """A hand-built d(x) = y + a*x with d(z) = a*y: x occurs in its own
        differential, so the eliminating map's Y = -(a*x) would carry the deleted
        generator x into d(z) (which references y) -- a dangling reference, crashing
        the renumber step with KeyError. The 'x not in u' guard must skip (x, y) as a
        pivot. The d(z) = a*y term references y only inside a length-2 monomial, so z
        is itself ineligible as a pivot -- leaving x as the only candidate, which the
        guard then rejects, making simplify() a clean no-op. (x not in u holds
        automatically for geometric DGAs via the action filtration; this only bites
        hand-built abstract inputs.)"""
        diff_zl = [
            {(2,): 1, (3, 1): 1},  # d(x) = y + a*x
            {},  # d(y) = 0
            {},  # d(a) = 0
            {(3, 2): 1},  # d(z) = a*y
        ]
        dga = DGA.abstract(
            gradings=[2, 1, 1, 2], differential=diff_zl,
            ring=GroundRing.ZLAMBDA, rot=0, num_components=1,
        )
        s = dga.simplify()  # must not raise KeyError
        assert len(s.gradings) == len(dga.gradings)  # no eligible pivot -> no-op
        # Same structure over Z/2 (word-dict format, same as every ring).
        diff_z2 = [{(2,): 1, (3, 1): 1}, {}, {}, {(3, 2): 1}]
        dga2 = DGA.abstract(
            gradings=[2, 1, 1, 2], differential=diff_z2,
            ring=GroundRing.Z2, rot=0, num_components=1,
        )
        s2 = dga2.simplify()  # must not raise KeyError
        assert len(s2.gradings) == len(dga2.gradings)

    def test_simplify_propagates_original_labels(self):
        """simplify() on an unnamed (geometric) DGA labels each surviving
        generator with its original a[i] number, so print_differential refers
        back to the original generators rather than the renumbered survivors."""
        for braid, ring in ((FIG_EIGHT, 'Z2'), (FIG_EIGHT, 'Zlambda')):
            dga = Leg(braid).dga(ring)
            n = len(dga.gradings)
            s = dga.simplify()
            assert len(s.gradings) < n  # FIG_EIGHT actually shrinks
            # names is a subset of the original a[1..n], in increasing order.
            assert s.names is not None
            assert len(s.names) == len(s.gradings)
            survivors = [int(re.match(r'a\[(\d+)\]$', lbl).group(1)) for lbl in s.names]
            assert survivors == sorted(survivors)
            assert all(1 <= g <= n for g in survivors)
            assert len(set(survivors)) == len(survivors)

    def test_simplify_carries_explicit_names(self):
        """A named abstract DGA keeps survivor labels through simplify()."""
        # d(x) = y (cancels the (x, y) pair); z survives.
        diff = [{(2,): 1}, {}, {}]
        dga = DGA.abstract(
            gradings=[2, 1, 1], differential=diff, ring=GroundRing.ZLAMBDA,
            rot=0, num_components=1, names=['x', 'y', 'z'],
        )
        s = dga.simplify()
        assert s.names == ['z']

    def test_abstract_rejects_mismatched_names(self):
        with pytest.raises(ValueError, match='one entry per generator'):
            DGA.abstract(
                gradings=[1, 2], differential=[{}, {}], ring=GroundRing.Z2,
                rot=0, num_components=1, names=['only_one'],
            )


def _aug_canon(a):
    """Hashable canonical form of an Augmentation's data, for set comparison."""
    return tuple(sorted(a.data.items(), key=lambda kv: str(kv[0])))


class TestPullbackAugmentation:
    """DGA.pullback_augmentation: transport an augmentation of a simplified DGA
    back to its source along the destabilization projection π recorded by
    simplify(). The map ε ↦ ε∘π is injective with image exactly the source
    augmentations that vanish on the cancelled degree-0 generators."""

    def test_worked_example_z2(self):
        """d(x) = y + a*b cancels the pair (x, y) with π(y) = a*b. An
        augmentation of B={a,b} pulls back to A with ε(y) forced to ε(a)·ε(b)
        and ε(x)=0 -- the value the augmentation equation ε∘d(x)=0 demands."""
        # gens a=1, b=2, y=3 (deg 0), x=4 (deg 1); d(x) = y + a*b.
        dga = DGA.abstract(
            gradings=[0, 0, 0, 1],
            differential=[{}, {}, {}, {(3,): 1, (1, 2): 1}],
            ring=GroundRing.Z2, rot=0, num_components=1, names=['a', 'b', 'y', 'x'],
        )
        s = dga.simplify()
        assert s.names == ['a', 'b']           # survivors
        assert dga.check_d_squared() and s.check_d_squared()
        # B's generators are renumbered a->1, b->2.
        eps_both = Augmentation({1: 1, 2: 1}, s, 0)  # a=1, b=1
        assert s.pullback_augmentation(eps_both).support == [1, 2, 3]  # y forced to 1
        eps_a = Augmentation({1: 1}, s, 0)           # a=1, b=0
        assert s.pullback_augmentation(eps_a).support == [1]           # y forced to 0
        eps_none = Augmentation({}, s, 0)
        assert s.pullback_augmentation(eps_none).support == []
        # Every pulled-back augmentation is a genuine augmentation of the source.
        srcset = {_aug_canon(a) for a in dga.augmentations()}
        for e in (eps_both, eps_a, eps_none):
            assert _aug_canon(s.pullback_augmentation(e)) in srcset

    def test_pullback_lands_in_source_augmentations(self):
        """Over Z/2 and prime Z/p: every augmentation of the simplified DGA
        pulls back to a genuine augmentation of the source, the map is injective,
        and (since the lost freedom is only on free degree-0 generators) the
        existence of augmentations is preserved."""
        cases = [
            ('mK3_1', GroundRing.Z2), ('mK5_2.1', GroundRing.Z2),
            ('K6_1', GroundRing.Z2),
            ('mK3_1', GroundRing.Zn(3)), ('mK5_2.0', GroundRing.Zn(3)),
            ('mK3_1', GroundRing.Zn(5)),
        ]
        for name, ring in cases:
            A = Leg(name).dga(ring)
            B = A.simplify()
            srcset = {_aug_canon(a) for a in A.augmentations()}
            pulled = [B.pullback_augmentation(a) for a in B.augmentations()]
            canon = [_aug_canon(p) for p in pulled]
            assert all(c in srcset for c in canon), name          # valid + subset
            assert len(set(canon)) == len(canon), name            # injective
            assert (len(srcset) > 0) == (len(canon) > 0), name     # existence

    def test_inverse_is_restriction_to_survivors(self):
        """Restricting a pulled-back augmentation to the surviving generators
        recovers the original augmentation of B -- π is a section."""
        for name, ring in [('mK3_1', GroundRing.Z2), ('mK3_1', GroundRing.Zn(3))]:
            B = Leg(name).dga(ring).simplify()
            smap = B._simplify_survivor_map
            for aB in B.augmentations():
                aP = B.pullback_augmentation(aB)
                restr = {smap[g]: aP.data[g] for g in aP.support if g in smap}
                assert restr == {g: aB.data[g] for g in aB.support}

    def test_count_relation_degree0_cancellations(self):
        """|Aug(A)| = |Aug(B)| · |ring|^k, k = #cancelled pairs whose removed
        source generator x has degree 0 (each donates a free ε(x))."""
        for name, ring, modulus in [('mK3_1', GroundRing.Z2, 2),
                                    ('mK3_1', GroundRing.Zn(3), 3),
                                    ('mK3_1', GroundRing.Zn(5), 5)]:
            A = Leg(name).dga(ring)
            B = A.simplify()
            # A degree-0 removed generator that is NOT a y-image (proj value) is
            # an x; equivalently count removed degree-0 gens with empty proj.
            k = sum(1 for g, poly in B._simplify_proj.items()
                    if A.gradings[g - 1] == 0 and not poly)
            assert len(A.augmentations()) == len(B.augmentations()) * modulus ** k

    def test_requires_simplified_dga(self):
        A = Leg('mK3_1').dga(GroundRing.Z2)
        aug = A.augmentations()[0]
        with pytest.raises(ValueError, match='produced by simplify'):
            A.pullback_augmentation(aug)

    def test_rejects_foreign_augmentation(self):
        B = Leg('mK3_1').dga(GroundRing.Z2).simplify()
        other = Leg('K6_1').dga(GroundRing.Z2)
        foreign = other.augmentations()[0]
        with pytest.raises(ValueError, match='does not belong'):
            B.pullback_augmentation(foreign)


# ---------------------------------------------------------------------------
# Section 9d: DGA.simplify() atlas-wide invariance sweep (empirically bounded)
# ---------------------------------------------------------------------------
# Crossing-number cutoffs below were determined empirically, not guessed: for
# each (ring, grading) combination, crossing number n was swept upward from 3,
# accumulating wall-clock time, until cumulative time exceeded an 8s-per-bucket
# budget. The cost is a cliff, not a gradient -- e.g. graded Z/2 costs 1.3s
# cumulative through n=6 but 57s at n=7 alone (a handful of expensive
# 7-crossing diagrams); ungraded Z/2 costs 4.9s through n=6 but 159s at n=7
# (3 of those diagrams didn't even finish in 15s each); graded Z/3 costs 0.17s
# through n=4 but 13.8s at n=5 alone -- graded Z/3 is extended to n=5 anyway
# (user call: the extra ~14s is acceptable). The three full cutoffs (6, 6, 5)
# are now @slow (run with RUN_SLOW=1); by default each combination runs a
# fast through-4-crossings smoke version instead (~1s total, since graded Z/3 --
# the binding constraint -- costs 0.17s through 4 but 13.8s at 5).

def _crossing_number(atlas_name: str) -> int:
    m = re.match(r'm?K(\d+)[_n]', atlas_name)
    assert m is not None
    return int(m.group(1))


def _atlas_legs_up_to(max_crossing: int) -> list[Leg]:
    """Every individual Leg representative in ATLAS with crossing number <= max_crossing."""
    legs = []
    for name, reps in ATLAS.items():
        if _crossing_number(name) > max_crossing:
            continue
        if len(reps) == 1:
            legs.append(Leg(name))
        else:
            for i in range(len(reps)):
                legs.append(Leg(f'{name}.{i}'))
    return legs


class TestDGASimplifyAtlasSweep:
    """Same invariance property as TestDGASimplify.test_invariance_z2/_zp, swept
    over the atlas instead of a few hand-picked diagrams. Diagrams for which
    grading_mod is out of domain (ValueError) or whose augmentation search space
    is too large (AugSearchLimitError) are skipped, not failed.

    Each (ring, grading) combination has a fast version (run by default: a
    through-4-crossings smoke sweep) and a full version (@slow, run with
    RUN_SLOW=1: the empirically-bounded cutoff -- see the module comment
    above for how those were chosen)."""

    FAST_MAX = 4  # crossing cutoff for the default (fast) sweeps

    def _check(self, leg: Leg, ring: GroundRing, gm: int) -> None:
        dga = leg.dga(ring)
        try:
            orig = dga.all_lin_hom(grading_mod=gm)
        except (ValueError, AugSearchLimitError):
            return
        s = dga.simplify()
        assert {frozenset(p.items()) for p in s.all_lin_hom(grading_mod=gm)} == \
               {frozenset(p.items()) for p in orig}
        if gm == 0 or gm % 2 == 1:  # aug_count undefined for even gm > 0
            assert s.aug_count(grading_mod=gm) == pytest.approx(dga.aug_count(grading_mod=gm))
        assert _lin_hom_summary_key(s.lin_hom_summary()) == _lin_hom_summary_key(dga.lin_hom_summary())

    def _sweep(self, ring: GroundRing, gm: int, max_crossing: int) -> None:
        for leg in _atlas_legs_up_to(max_crossing):
            self._check(leg, ring, gm)

    def test_graded_z2_fast(self):
        self._sweep(GroundRing.Z2, 0, self.FAST_MAX)

    def test_ungraded_z2_fast(self):
        self._sweep(GroundRing.Z2, 1, self.FAST_MAX)

    def test_graded_z3_fast(self):
        self._sweep(GroundRing.Zn(3), 0, self.FAST_MAX)

    @slow
    def test_graded_z2_through_6_crossings(self):
        self._sweep(GroundRing.Z2, 0, 6)

    @slow
    def test_ungraded_z2_through_6_crossings(self):
        self._sweep(GroundRing.Z2, 1, 6)

    @slow
    def test_graded_z3_through_5_crossings(self):
        self._sweep(GroundRing.Zn(3), 0, 5)


# ---------------------------------------------------------------------------
# Section 10: Leg construction and ring dispatch
# ---------------------------------------------------------------------------

class TestLegConstruction:

    def test_braid_word_stores_braid(self):
        assert Leg(TREFOIL).braid == TREFOIL

    def test_atlas_lookup_braid(self):
        assert Leg('mK3_1').braid == ATLAS['mK3_1'][0]

    def test_atlas_explicit_index_zero(self):
        assert Leg('K4_1.0').braid == ATLAS['K4_1'][0]

    def test_atlas_multi_rep_no_index_raises(self):
        with pytest.raises(ValueError, match="Legendrian representative"):
            Leg('mK5_2')

    def test_atlas_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown knot name"):
            Leg('K99_99')

    def test_atlas_out_of_range_index_raises(self):
        with pytest.raises(IndexError):
            Leg('K4_1.5')

    def test_invalid_input_type_raises(self):
        with pytest.raises(TypeError):
            Leg(42)

    def test_repr_braid_roundtrips(self):
        k = Leg(TREFOIL)
        assert repr(k) == f'Leg({TREFOIL!r})'
        assert eval(repr(k)).braid == k.braid

    def test_repr_atlas_roundtrips(self):
        k = Leg('mK3_1')
        assert repr(k) == "Leg('mK3_1')"
        assert eval(repr(k)).braid == k.braid

    def test_repr_atlas_indexed_roundtrips(self):
        k = Leg('K4_1.0')
        assert repr(k) == "Leg('K4_1.0')"
        assert eval(repr(k)).braid == k.braid

    def test_repr_grid_roundtrips(self):
        grid = ([1, 0], [0, 1])
        k = Leg(grid)
        assert repr(k) == f'Leg({grid!r})'
        assert eval(repr(k)).tb == k.tb

    def test_repr_tangle_roundtrips(self):
        t = [('<', 0), ('X', 0), ('>', 0)]
        k = Leg(t)
        assert repr(k) == f'Leg({t!r})'
        assert eval(repr(k)).braid == k.braid

    def test_braid_is_copied(self):
        b = [2, 2, 2]
        k = Leg(b)
        b.append(99)
        assert k.braid == [2, 2, 2]

    # Ring dispatch

    def test_dga_default_is_z2(self):
        assert Leg(TREFOIL).dga().ring == GroundRing.Z2

    def test_dga_different_rings_are_distinct(self):
        k = Leg(TREFOIL)
        assert k.dga(GroundRing.Z2) is not k.dga(GroundRing.ZLAMBDA)

    def test_dga_back_reference_to_leg(self):
        k = Leg(TREFOIL)
        assert k.dga().leg is k


class TestGroundRing:

    def test_z2_equals_ground_ring_2(self):
        assert GroundRing.Z2 == GroundRing(2)

    def test_zlambda_equals_ground_ring_0(self):
        assert GroundRing.ZLAMBDA == GroundRing(0)

    def test_zn_factory(self):
        assert GroundRing.Zn(3) == GroundRing(3)

    def test_from_str_z2(self):
        assert GroundRing.from_str('Z2') == GroundRing.Z2

    def test_from_str_zlambda(self):
        assert GroundRing.from_str('Zlambda') == GroundRing.ZLAMBDA

    def test_from_str_zn(self):
        assert GroundRing.from_str('Z3') == GroundRing.Zn(3)

    def test_string_constructor_z2(self):
        assert GroundRing('Z2') == GroundRing.Z2

    def test_string_constructor_zlambda(self):
        assert GroundRing('Zlambda') == GroundRing.ZLAMBDA

    def test_hashable_as_dict_key(self):
        d = {GroundRing.Z2: 'a', GroundRing.ZLAMBDA: 'b', GroundRing.Zn(3): 'c'}
        assert d[GroundRing(2)] == 'a'
        assert d[GroundRing(0)] == 'b'
        assert d[GroundRing(3)] == 'c'

    def test_repr_z2(self):
        assert repr(GroundRing.Z2) == 'GroundRing.Z2'

    def test_repr_zlambda(self):
        assert repr(GroundRing.ZLAMBDA) == 'GroundRing.ZLAMBDA'

    def test_repr_zn(self):
        assert repr(GroundRing.Zn(3)) == 'GroundRing.Zn(3)'

    def test_invalid_string_raises(self):
        with pytest.raises(ValueError):
            GroundRing.from_str('nonsense')

    def test_default_ground_ring_is_z2(self):
        assert DEFAULT_GROUND_RING == GroundRing.Z2


class TestNotImplemented:
    """Operations not yet supported for certain rings should raise NotImplementedError."""

    def test_augmentations_zlambda_raises(self):
        with pytest.raises(NotImplementedError):
            Leg(TREFOIL).dga('Zlambda').augmentations()

    def test_lin_hom_zlambda_raises(self):
        with pytest.raises(NotImplementedError):
            Leg(TREFOIL).dga('Zlambda').all_lin_hom()

    def test_aug_count_zlambda_raises(self):
        with pytest.raises(NotImplementedError):
            Leg(TREFOIL).dga('Zlambda').aug_count()

    def test_check_d_squared_any_zn(self):
        """check_d_squared works over any Z/n, prime or composite."""
        assert Leg(TREFOIL).dga(GroundRing.Zn(3)).check_d_squared()

    def test_aug_lin_hom_zlambda_raises(self):
        k = Leg(TREFOIL)
        bad_dga = DGA(k, GroundRing.ZLAMBDA)
        augm = Augmentation({1: 1}, bad_dga)
        with pytest.raises(NotImplementedError):
            _ = augm.lin_hom

    def test_homology_basis_composite_zn_raises(self):
        """Prime Z/p is supported (see TestBilinHomologyBasis); composite Z/n
        is not, since homology dimensions require a field."""
        k = Leg(TREFOIL)
        bad_dga = DGA(k, GroundRing.Zn(4))
        augm = Augmentation({1: 1}, bad_dga)
        with pytest.raises(NotImplementedError):
            augm.homology_basis()

    def test_homology_basis_zlambda_raises(self):
        k = Leg(TREFOIL)
        bad_dga = DGA(k, GroundRing.ZLAMBDA)
        augm = Augmentation({1: 1}, bad_dga)
        with pytest.raises(NotImplementedError):
            augm.homology_basis()


# ---------------------------------------------------------------------------
# Section 11: Tangle input
# ---------------------------------------------------------------------------

# Tangle for mK3_1: two LCs, then crossings 2,3,1,3,1,3,2 (1-indexed) → 0-indexed,
# then two RCs — all in plat order, so no commutation rules fire.
_TREFOIL_TANGLE_PLAT = (
    [('<', 0), ('<', 0)]
    + [('X', g - 1) for g in [2, 3, 1, 3, 1, 3, 2]]
    + [('>', 0), ('>', 0)]
)

# Non-plat: second LC sits after two crossings; rule A must fire twice.
_TANGLE_NON_PLAT = [('<', 0), ('X', 0), ('X', 0), ('<', 0), ('>', 0), ('>', 0)]


class TestTangleInput:

    # --- round-trips (no commutation rules fire) ---

    def test_lc_x_rc_braid(self):
        assert Leg([('<', 0), ('X', 0), ('>', 0)]).braid == [1]

    def test_lc_x_rc_num_cusps(self):
        assert Leg([('<', 0), ('X', 0), ('>', 0)]).num_cusps == 1

    def test_lc_x_rc_tangle_stored(self):
        t = [('<', 0), ('X', 0), ('>', 0)]
        assert Leg(t).tangle == t

    def test_unknot_empty_braid(self):
        assert Leg([('<', 0), ('>', 0)]).braid == []

    def test_unknot_num_cusps(self):
        assert Leg([('<', 0), ('>', 0)]).num_cusps == 1

    def test_trefoil_braid_matches_atlas(self):
        assert Leg(_TREFOIL_TANGLE_PLAT).braid == Leg('mK3_1').braid

    def test_trefoil_tb_matches_atlas(self):
        assert Leg(_TREFOIL_TANGLE_PLAT).tb == Leg('mK3_1').tb

    def test_trefoil_rot_matches_atlas(self):
        assert Leg(_TREFOIL_TANGLE_PLAT).rot == Leg('mK3_1').rot

    def test_trefoil_num_cusps(self):
        assert Leg(_TREFOIL_TANGLE_PLAT).num_cusps == 2

    # --- rule A LR-II ---

    def test_rule_a_lrII_braid(self):
        assert Leg([('<', 0), ('X', 0), ('<', 1), ('>', 0), ('>', 0)]).braid == [3, 2, 1]

    def test_rule_a_lrII_num_cusps(self):
        assert Leg([('<', 0), ('X', 0), ('<', 1), ('>', 0), ('>', 0)]).num_cusps == 2

    def test_rule_a_lrII_tb_matches_ref(self):
        ra = Leg([('<', 0), ('X', 0), ('<', 1), ('>', 0), ('>', 0)])
        assert ra.tb == Leg([3, 2, 1]).tb

    def test_rule_a_lrII_rot_matches_ref(self):
        ra = Leg([('<', 0), ('X', 0), ('<', 1), ('>', 0), ('>', 0)])
        assert ra.rot == Leg([3, 2, 1]).rot

    # --- rule D ---

    def test_rule_d_braid(self):
        assert Leg([('<', 0), ('<', 1), ('>', 0), ('>', 0)]).braid == [2, 1]

    def test_rule_d_num_cusps(self):
        assert Leg([('<', 0), ('<', 1), ('>', 0), ('>', 0)]).num_cusps == 2

    # --- non-plat ---

    def test_nonplat_braid(self):
        assert Leg(_TANGLE_NON_PLAT).braid == [3, 3]

    def test_nonplat_num_cusps(self):
        assert Leg(_TANGLE_NON_PLAT).num_cusps == 2

    def test_nonplat_tb_matches_ref(self):
        assert Leg(_TANGLE_NON_PLAT).tb == Leg([3, 3]).tb

    def test_nonplat_rot_is_tuple(self):
        assert isinstance(Leg(_TANGLE_NON_PLAT).rot, tuple)

    # --- DGA ---

    def test_tangle_trefoil_d_squared_zero(self):
        assert Leg(_TREFOIL_TANGLE_PLAT).dga().check_d_squared()

    # --- name ---

    def test_name_kwarg(self):
        assert Leg([('<', 0), ('>', 0)], name='trivial').name == 'trivial'

    def test_auto_name_is_repr_of_tangle(self):
        t = [('<', 0), ('>', 0)]
        assert Leg(t).name == repr(t)

    # --- validation errors ---

    def test_validate_bad_op(self):
        with pytest.raises(ValueError):
            Leg([('Z', 0)])

    def test_validate_negative_height(self):
        with pytest.raises(ValueError):
            Leg([('<', -1)])

    def test_validate_unclosed(self):
        with pytest.raises(ValueError):
            Leg([('<', 0)])

    def test_validate_crossing_height_out_of_range(self):
        with pytest.raises(ValueError):
            Leg([('<', 0), ('X', 5), ('>', 0)])

    def test_validate_rc_height_out_of_range(self):
        with pytest.raises(ValueError):
            Leg([('<', 0), ('>', 5)])

    def test_validate_not_a_tuple(self):
        with pytest.raises(ValueError):
            Leg([('X',)])


# ---------------------------------------------------------------------------
# Section 11b: Visualization
# ---------------------------------------------------------------------------

class TestVisualization:

    def test_draw_plat_returns_figure(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig = Leg([2, 2, 2]).draw()
        assert hasattr(fig, 'savefig')
        plt.close(fig)

    def test_draw_plat_color_true(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig = Leg([2, 2, 2]).draw(color=True)
        assert hasattr(fig, 'savefig')
        plt.close(fig)

    def test_draw_tangle_returns_figure(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        t = [('<', 0), ('X', 0), ('>', 0)]
        fig = Leg(t).draw(method='tangle')
        assert hasattr(fig, 'savefig')
        plt.close(fig)

    def test_draw_tangle_no_tangle_raises(self):
        with pytest.raises(AttributeError):
            Leg([1]).draw(method='tangle')

    def test_draw_grid_returns_figure(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig = Leg(([1, 0], [0, 1])).draw(method='grid')
        assert hasattr(fig, 'savefig')
        plt.close(fig)

    def test_draw_grid_no_grid_raises(self):
        with pytest.raises(AttributeError):
            Leg([2, 2, 2]).draw(method='grid')

    def test_draw_grid_color_true(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig = Leg(([1, 0], [0, 1])).draw(method='grid', color=True)
        assert hasattr(fig, 'savefig')
        plt.close(fig)

    @staticmethod
    def _front_cases():
        legs = [Leg(v[0]) for v in list(GRID_ATLAS.values())[::11]]
        legs += [Leg(v[0]) for v in list(_LGA.values())[::17]]
        for L in legs:
            for method in ('plat', 'tangle'):
                for compact in (True, False):
                    yield L, method, compact

    def test_front_paths_components_and_arcs(self):
        """One closed path per component; with by_arc, one open path per arc
        (cusp to cusp), i.e. one per cusp."""
        for L, method, compact in self._front_cases():
            seq = L._front_sequence(method)
            plat = method == 'plat'
            paths, _ = Leg._front_paths(seq, compact, plat, by_arc=False)
            assert len(paths) == L.num_components
            assert all(closed and cmds[-1] == ('Z',) for _, closed, cmds in paths)
            arcs, _ = Leg._front_paths(seq, compact, plat, by_arc=True)
            assert len(arcs) == sum(1 for op, _ in seq if op in '<>')
            assert not any(closed for _, closed, _ in arcs)

    def test_front_paths_no_repeated_points(self):
        """Consecutive path points differ, and a closed path never repeats its
        start point before 'Z' (so it imports as one clean cyclic curve)."""
        for L, method, compact in self._front_cases():
            paths, _ = Leg._front_paths(L._front_sequence(method), compact,
                                        method == 'plat', by_arc=False)
            for _, _, cmds in paths:
                ends = [c[-1] for c in cmds if c[0] != 'Z']
                assert all(p != q for p, q in zip(ends, ends[1:]))
                assert ends[-1] != ends[0]

    def test_front_paths_cusps_and_crossings(self):
        """The path stops (zero velocity: a control point repeated at the end
        point) exactly at the cusp tips, two per plat cusp pair; and the labels
        cover every generator."""
        L = Leg('mK6_1.0')
        seq = L._front_sequence('plat')
        paths, labels = Leg._front_paths(seq, True, True, by_arc=False)
        cmds = paths[0][2]
        arrivals = [c[3] for c in cmds if c[0] == 'C' and c[2] == c[3]]
        departures = [prev[-1] for prev, c in zip(cmds, cmds[1:])
                      if c[0] == 'C' and c[1] == prev[-1]]
        assert len(arrivals) == len(departures) == 2 * L.num_cusps
        assert sorted(arrivals) == sorted(departures)
        # labels: every crossing and right cusp, numbered like the DGA generators
        assert sorted(labels) == list(range(1, len(L.braid) + L.num_cusps + 1))

    def test_compact_plat_is_narrower(self):
        """mK6_1.0's 17 crossings fit in 7 columns rather than 17."""
        L = Leg('mK6_1.0')

        def width(compact):
            paths, _ = Leg._front_paths(L._front_sequence('plat'), compact, True, False)
            xs = [q[0] for _, _, cmds in paths for c in cmds for q in c[1:]]
            return max(xs) - min(xs)
        assert width(True) < 0.5 * width(False)

    def test_compact_plat_keeps_rows(self):
        """Compact plats keep the plat rows: every point is at a row or between rows."""
        L = Leg('mK6_1.0')
        paths, _ = Leg._front_paths(L._front_sequence('plat'), True, True, False)
        ys = {q[1] for _, _, cmds in paths for c in cmds for q in c[1:]}
        assert min(ys) == -(2 * L.num_cusps - 1) and max(ys) == 0

    @pytest.mark.parametrize('method', ['plat', 'tangle'])
    @pytest.mark.parametrize('compact', [True, False])
    @pytest.mark.parametrize('color', [True, False])
    def test_draw_and_export_svg_options(self, tmp_path, method, compact, color):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import xml.etree.ElementTree as ET
        L = Leg(([1, 4, 7, 8, 6, 3, 2, 5, 0], [8, 0, 2, 5, 1, 7, 4, 3, 6]))
        fig = L.draw(method=method, compact=compact, color=color, label_generators=True)
        assert hasattr(fig, 'savefig')
        plt.close(fig)
        f = str(tmp_path / 'k.svg')
        assert L.export_svg(f, method=method, compact=compact, color=color,
                            label_generators=True) == f
        root = ET.parse(f).getroot()
        ns = '{http://www.w3.org/2000/svg}'
        n_paths = len(list(root.iter(ns + 'path')))
        n_cusps = sum(1 for op, _ in L._front_sequence(method) if op in '<>')
        assert n_paths == (n_cusps if color else L.num_components)
        n_text = len(list(root.iter(ns + 'text')))
        assert n_text == (len(L.braid) + L.num_cusps if method == 'plat' else 0)

    def test_export_svg_split_at_cusps(self, tmp_path):
        """split_at_cusps writes one black open path per arc (one per cusp)."""
        import xml.etree.ElementTree as ET
        L = Leg('mK6_1.0')
        f = str(tmp_path / 'k.svg')
        L.export_svg(f, split_at_cusps=True)
        paths = list(ET.parse(f).getroot().iter('{http://www.w3.org/2000/svg}path'))
        assert len(paths) == 2 * L.num_cusps
        assert all(p.get('stroke') == 'black' and not p.get('d').endswith('Z')
                   for p in paths)

    def test_stretched_tangle_shifts_clear_of_cusps(self):
        """compact=False: strands changing rows in a cusp's column do so
        before a left cusp's tip (after a right cusp's), not across the cusp."""
        L = Leg(([1, 4, 7, 8, 6, 3, 2, 5, 0], [8, 0, 2, 5, 1, 7, 4, 3, 6]))
        paths, _ = Leg._front_paths(L._front_sequence('tangle'), False, False, True)
        tips = []
        for _, _, cmds in paths:
            for c in cmds:
                if c[0] == 'C' and c[2] == c[3]:
                    tips.append(c[3])
        # no curve that changes rows passes within the cusp's horizontal reach at tip height
        for _, _, cmds in paths:
            prev = None
            for c in cmds:
                end = c[-1] if c[0] != 'Z' else None
                if c[0] == 'C' and prev is not None and abs(prev[1] - end[1]) >= 2:
                    lo_x, hi_x = sorted((prev[0], end[0]))
                    for tx, ty in tips:
                        assert not (lo_x < tx < hi_x and
                                    min(prev[1], end[1]) < ty < max(prev[1], end[1]))
                prev = end

    def test_bad_method_raises(self):
        with pytest.raises(ValueError):
            Leg([2, 2, 2]).export_svg('unused.svg', method='spline')
        with pytest.raises(ValueError, match="'plat' or 'tangle'"):
            Leg(([1, 0], [0, 1])).export_svg('unused.svg', method='grid')

    def test_export_svg_tangle_name_is_escaped(self, tmp_path):
        """A tangle-built Leg's default name contains '<'; the SVG must still parse."""
        import xml.etree.ElementTree as ET
        f = str(tmp_path / 't.svg')
        Leg([('<', 0), ('X', 0), ('>', 0)]).export_svg(f, method='tangle')
        ET.parse(f)


# ---------------------------------------------------------------------------
# Section 12: Grid diagram input
# ---------------------------------------------------------------------------

_UNKNOT_GRID_2x2 = ([1, 0], [0, 1])
_UNKNOT_GRID_3x3 = ([0, 1, 2], [1, 2, 0])


class TestGridInput:

    # --- classical invariants for the 2×2 unknot ---

    def test_2x2_unknot_nc(self):
        assert Leg(_UNKNOT_GRID_2x2).num_components == 1

    def test_2x2_unknot_tb(self):
        assert Leg(_UNKNOT_GRID_2x2).tb == -1

    def test_2x2_unknot_rot(self):
        assert Leg(_UNKNOT_GRID_2x2).rot == 0

    def test_2x2_unknot_braid(self):
        assert Leg(_UNKNOT_GRID_2x2).braid == []

    def test_2x2_unknot_num_cusps(self):
        assert Leg(_UNKNOT_GRID_2x2).num_cusps == 1

    def test_2x2_unknot_tangle(self):
        assert Leg(_UNKNOT_GRID_2x2).tangle == [('<', 0), ('>', 0)]

    # --- classical invariants for the 3×3 stabilised unknot ---

    def test_3x3_unknot_nc(self):
        assert Leg(_UNKNOT_GRID_3x3).num_components == 1

    def test_3x3_unknot_tb(self):
        assert Leg(_UNKNOT_GRID_3x3).tb == -2

    def test_3x3_unknot_rot(self):
        """Oriented as in [OST08] (vertical X -> O): one up cusp more than down."""
        assert Leg(_UNKNOT_GRID_3x3).rot == -1

    # --- storage ---

    def test_grid_attribute_stored(self):
        assert Leg(_UNKNOT_GRID_2x2).grid == ([1, 0], [0, 1])

    def test_tangle_attribute_set_by_grid(self):
        k = Leg(_UNKNOT_GRID_2x2)
        assert hasattr(k, 'tangle') and isinstance(k.tangle, list)

    # --- naming ---

    def test_name_kwarg_grid(self):
        assert Leg(_UNKNOT_GRID_2x2, name='unknot').name == 'unknot'

    def test_auto_name_is_repr_of_tuple(self):
        inp = ([1, 0], [0, 1])
        assert Leg(inp).name == repr(inp)

    # --- DGA self-consistency ---

    def test_2x2_unknot_d_squared_zero(self):
        assert Leg(_UNKNOT_GRID_2x2).dga().check_d_squared()

    def test_3x3_d_squared_zero(self):
        assert Leg(_UNKNOT_GRID_3x3).dga().check_d_squared()

    # --- validation errors ---

    def test_validate_unequal_lengths(self):
        with pytest.raises(ValueError):
            Leg(([0, 1], [0, 1, 2]))

    def test_validate_not_permutation_X(self):
        with pytest.raises(ValueError):
            Leg(([0, 0, 2], [1, 2, 0]))

    def test_validate_not_permutation_O(self):
        with pytest.raises(ValueError):
            Leg(([0, 1, 2], [0, 0, 1]))

    def test_validate_grid_size_one(self):
        with pytest.raises(ValueError):
            Leg(([0], [0]))

    def test_validate_same_cell(self):
        with pytest.raises(ValueError):
            Leg(([0, 1], [0, 2]))

    # --- Legendrian trefoil: mK3_1 ---

    _TREFOIL_MIRROR_GRID = ([4, 3, 2, 1, 0], [1, 0, 4, 3, 2])

    def test_trefoil_mirror_grid_nc(self):
        assert Leg(self._TREFOIL_MIRROR_GRID).num_components == 1

    def test_trefoil_mirror_grid_tb(self):
        assert Leg(self._TREFOIL_MIRROR_GRID).tb == 1

    def test_trefoil_mirror_grid_rot(self):
        assert Leg(self._TREFOIL_MIRROR_GRID).rot == 0

    # --- Legendrian trefoil: K3_1 ---

    _TREFOIL_GRID = ([4, 0, 1, 2, 3], [1, 2, 3, 4, 0])

    def test_trefoil_grid_nc(self):
        assert Leg(self._TREFOIL_GRID).num_components == 1

    def test_trefoil_grid_tb(self):
        assert Leg(self._TREFOIL_GRID).tb == -6

    def test_trefoil_grid_rot(self):
        assert abs(Leg(self._TREFOIL_GRID).rot) == 1


# ---------------------------------------------------------------------------
# Section 13: Grid-atlas round-trips
# ---------------------------------------------------------------------------

from legendrian.data.grid_atlas import GRID_ATLAS as _GA


def _build_grid_cases():
    rows = []
    ids = []
    for name in sorted(_GA.keys()):
        for i, grid in enumerate(_GA[name]):
            g = Leg(grid)
            ruling = g.ruling_invariant() if g.rot == 0 else None
            rows.append((grid, g.num_components, g.tb, g.rot, ruling))
            ids.append(f"{name}.{i}")
    return rows, ids


_grid_cases_cache: list | None = None
_grid_ids_cache: list | None = None


def _get_grid_cases():
    global _grid_cases_cache, _grid_ids_cache
    if _grid_cases_cache is None:
        _grid_cases_cache, _grid_ids_cache = _build_grid_cases()
    return _grid_cases_cache, _grid_ids_cache


def pytest_generate_tests(metafunc):
    if metafunc.cls is TestGridAtlas:
        cases, ids = _get_grid_cases()
        ruling_cases = [c for c in cases if c[4] is not None]
        ruling_ids = [id_ for id_, c in zip(ids, cases) if c[4] is not None]
        if metafunc.function.__name__ == "test_ruling":
            metafunc.parametrize("grid,nc,tb,rot,ruling", ruling_cases, ids=ruling_ids)
        else:
            metafunc.parametrize("grid,nc,tb,rot,ruling", cases, ids=ids)


class TestGridAtlas:
    """Round-trip tests for every grid representative in GRID_ATLAS."""

    def test_nc(self, grid, nc, tb, rot, ruling):
        assert Leg(grid).num_components == nc

    def test_tb(self, grid, nc, tb, rot, ruling):
        assert Leg(grid).tb == tb

    def test_rot(self, grid, nc, tb, rot, ruling):
        assert Leg(grid).rot == rot

    def test_ruling(self, grid, nc, tb, rot, ruling):
        assert Leg(grid).ruling_invariant() == ruling


# ---------------------------------------------------------------------------
# Section 14: HOMFLY and Kauffman polynomial reality checks
# ---------------------------------------------------------------------------

_POLY_EXPECTED = {
    'mK3_1': ({0: 2, 2: 1}, {0: 2, 2: 1}),
    'K4_1': ({0: 1}, {0: 1, 2: 1}),
    'mK5_1': ({0: 3, 2: 4, 4: 1}, {0: 3, 2: 4, 4: 1}),
    'mK5_2.0': ({0: 1, 2: 1}, {0: 1, 2: 1}),
    'mK5_2.1': ({0: 1, 2: 1}, {0: 1, 2: 1}),
    'K6_1': ({0: 1}, {0: 1, 2: 3, 4: 1}),
    'mK6_1.0': ({0: 1}, {0: 1, 2: 1}),
    'mK6_1.1': ({0: 1}, {0: 1, 2: 1}),
    'K6_2.0': ({}, {2: 1}),
    'mK6_2': ({0: 2, 2: 1}, {0: 2, 2: 3, 4: 1}),
    'mK7_1': ({0: 4, 2: 10, 4: 6, 6: 1}, {0: 4, 2: 10, 4: 6, 6: 1}),
    'mK7_2.0': ({0: 1, 2: 1}, {0: 1, 2: 1}),
    'mK7_2.1': ({0: 1, 2: 1}, {0: 1, 2: 1}),
    'mK7_2.2': ({0: 1, 2: 1}, {0: 1, 2: 1}),
    'mK7_2.3': ({0: 1, 2: 1}, {0: 1, 2: 1}),
    'K7_3.0': ({0: 1, 2: 3, 4: 1}, {0: 1, 2: 3, 4: 1}),
    'K7_3.1': ({0: 1, 2: 3, 4: 1}, {0: 1, 2: 3, 4: 1}),
    'K7_4.0': ({2: 1}, {2: 1}),
    'K7_4.1': ({2: 1}, {2: 1}),
    'K7_4.2': ({2: 1}, {2: 1}),
    'K7_4.3': ({2: 1}, {2: 1}),
    'mK7_5.0': ({0: 2, 2: 3, 4: 1}, {0: 2, 2: 3, 4: 1}),
    'mK7_5.1': ({0: 2, 2: 3, 4: 1}, {0: 2, 2: 3, 4: 1}),
    'mK7_6.0': ({0: 1, 2: 1}, {0: 1, 2: 2, 4: 1}),
    'mK7_6.1': ({0: 1, 2: 1}, {0: 1, 2: 2, 4: 1}),
    'mK7_6.2': ({0: 1, 2: 1}, {0: 1, 2: 2, 4: 1}),
    'mK7_7.0': ({0: 1}, {0: 1, 2: 2, 4: 1}),
    'mK7_7.1': ({0: 1}, {0: 1, 2: 2, 4: 1}),
    'K8_19': ({0: 5, 2: 10, 4: 6, 6: 1}, {0: 5, 2: 10, 4: 6, 6: 1}),
    'K8_21.0': ({}, {2: 2, 4: 1}),
    'K8_21.1': ({}, {2: 2, 4: 1}),
    'mK8_21': ({0: 3, 2: 2}, {0: 3, 2: 3}),
    'K9_42': ({0: 2, 2: 1}, {0: 2, 2: 6, 4: 5, 6: 1}),
    'mK9_42': ({}, {}),
    'K9_43': ({0: 3, 2: 4, 4: 1}, {0: 3, 2: 7, 4: 5, 6: 1}),
    'mK9_44': ({0: 1}, {0: 1, 2: 1}),
    'mK9_45.0': ({0: 2, 2: 2}, {0: 2, 2: 3}),
    'mK9_45.1': ({0: 2, 2: 2}, {0: 2, 2: 3}),
    'K9_46': ({0: 1}, {0: 1, 2: 6, 4: 5, 6: 1}),
    'mK9_46': ({0: 2}, {0: 2}),
    'mK9_47': ({0: 1}, {0: 1, 2: 3}),
    'K9_48.0': ({2: 1}, {2: 1, 4: 1}),
    'K9_48.1': ({2: 1}, {2: 1, 4: 1}),
    'K9_48.2': ({2: 1}, {2: 1, 4: 1}),
    'K9_48.3': ({2: 1}, {2: 1, 4: 1}),
    'K9_49.0': ({2: 2, 4: 1}, {2: 2, 4: 1}),
    'K9_49.1': ({2: 2, 4: 1}, {2: 2, 4: 1}),
    'K10_124': ({0: 7, 2: 21, 4: 21, 6: 8, 8: 1}, {0: 7, 2: 21, 4: 21, 6: 8, 8: 1}),
    'K10_128.0': ({0: 2, 2: 6, 4: 5, 6: 1}, {0: 2, 2: 6, 4: 5, 6: 1}),
    'K10_128.1': ({0: 2, 2: 6, 4: 5, 6: 1}, {0: 2, 2: 6, 4: 5, 6: 1}),
    'K10_132': ({}, {1: 5, 3: 10, 5: 6, 7: 1}),
    'K10_136.0': ({0: 1, 2: 1}, {0: 1, 2: 3, 4: 4, 6: 1}),
    'K10_136.1': ({0: 1, 2: 1}, {0: 1, 2: 3, 4: 4, 6: 1}),
    'K10_136.2': ({0: 1, 2: 1}, {0: 1, 2: 3, 4: 4, 6: 1}),
    'K10_136.3': ({0: 1, 2: 1}, {0: 1, 2: 3, 4: 4, 6: 1}),
    'K10_139': ({0: 6, 2: 21, 4: 21, 6: 8, 8: 1}, {0: 6, 2: 21, 4: 21, 6: 8, 8: 1}),
    'mK10_140.0': ({0: 1}, {0: 1}),
    'mK10_140.1': ({0: 1}, {0: 1}),
    'K10_142.0': ({0: 1, 2: 6, 4: 5, 6: 1}, {0: 1, 2: 6, 4: 5, 6: 1}),
    'K10_142.1': ({0: 1, 2: 6, 4: 5, 6: 1}, {0: 1, 2: 6, 4: 5, 6: 1}),
    'mK10_145.0': ({0: 2, 2: 4, 4: 1}, {0: 2, 2: 4, 4: 1}),
    'K10_160.0': ({0: 1, 2: 3, 4: 1}, {0: 1, 2: 4, 4: 4, 6: 1}),
    'K10_160.1': ({0: 1, 2: 3, 4: 1}, {0: 1, 2: 4, 4: 4, 6: 1}),
    'mK10_161.0': ({0: 3, 2: 9, 4: 6, 6: 1}, {0: 3, 2: 9, 4: 6, 6: 1}),
    'K3_1': ({}, {1: 1}),
    'K5_1.0': ({}, {1: 1}),
    'K5_2': ({}, {1: 2, 3: 1}),
    'K6_3.0': ({}, {1: 1, 3: 1}),
    'K7_1.0': ({}, {1: 1}),
    'K7_2': ({}, {1: 3, 3: 4, 5: 1}),
    'K7_5.0': ({}, {1: 1, 3: 1}),
    'K7_6.0': ({}, {1: 1, 3: 1}),
    'K7_7.0': ({}, {3: 1}),
    'K8_20': ({}, {1: 3, 3: 4, 5: 1}),
    'K9_44.0': ({}, {3: 3, 5: 1, 1: 1}),
    'K9_45.0': ({}, {1: 2, 3: 3, 5: 1}),
    'K9_47': ({}, {3: 2, 5: 1}),
    'K10_140': ({}, {1: 4, 3: 10, 5: 6, 7: 1}),
    'K10_145': ({}, {1: 5, 3: 10, 5: 6, 7: 1}),
    'K10_161.0': ({}, {1: 3, 3: 4, 5: 1}),
    'mK7_3.0': ({}, {1: 2, 3: 1}),
    'mK7_4': ({}, {1: 4, 3: 4, 5: 1}),
    'mK8_19': ({}, {}),
    'mK8_20': ({}, {1: 1}),
    'mK9_43': ({}, {1: 1}),
    'mK9_48': ({}, {1: 4, 3: 3}),
    'mK9_49': ({}, {1: 4, 3: 3}),
    'mK10_124': ({}, {}),
    'mK10_128': ({}, {}),
    'mK10_132.0': ({}, {}),
    'mK10_136': ({}, {}),
    'mK10_139.0': ({}, {1: 2, 3: 1}),
    'mK10_142': ({}, {1: 2}),
    'mK10_160': ({}, {1: 2}),
}

_POLY_CASES = [(rep, r2, r1) for rep, (r2, r1) in _POLY_EXPECTED.items()]
_POLY_IDS = list(_POLY_EXPECTED.keys())


class TestPolynomialRealityCheck:
    """
    Verify ruling polynomials against HOMFLY and Kauffman polynomial data
    (Rutherford 2006).
    """

    @pytest.mark.parametrize('rep,expected_r2,expected_r1', _POLY_CASES, ids=_POLY_IDS)
    def test_r2_ruling_polynomial(self, rep, expected_r2, expected_r1):
        k = Leg(rep)
        assert k.ruling_invariant(grading_mod=2) == expected_r2

    @pytest.mark.parametrize('rep,expected_r2,expected_r1', _POLY_CASES, ids=_POLY_IDS)
    def test_r1_ruling_polynomial(self, rep, expected_r2, expected_r1):
        k = Leg(rep)
        assert k.ruling_invariant(grading_mod=1) == expected_r1


# ---------------------------------------------------------------------------
# Section 15: Link grid atlas — structural and DGA sanity checks
# ---------------------------------------------------------------------------

from legendrian.data.link_grid_atlas import LINK_GRID_ATLAS as _LGA


def _build_link_cases():
    rows, ids = [], []
    for name in sorted(_LGA.keys()):
        for i, grid in enumerate(_LGA[name]):
            rows.append((name, i, grid))
            ids.append(f"{name}.{i}")
    return rows, ids


_LINK_CASES, _LINK_IDS = _build_link_cases()

_PRODUCT_CHECK_LINKS = ['L2a1', 'L4a1', 'L6a1', 'L6a3', 'm(L4a1)', 'm(L5a1)']


class TestLinkGridAtlas:
    """Structural and DGA sanity checks for every link in LINK_GRID_ATLAS."""

    @pytest.mark.parametrize("name,i,grid", _LINK_CASES, ids=_LINK_IDS)
    def test_nc(self, name, i, grid):
        assert Leg(grid).num_components == 2

    @pytest.mark.parametrize("name,i,grid", _LINK_CASES, ids=_LINK_IDS)
    def test_d_squared_zero(self, name, i, grid):
        assert Leg(grid).dga().check_d_squared()

    @pytest.mark.parametrize("name,i,grid", _LINK_CASES, ids=_LINK_IDS)
    def test_rot_is_tuple(self, name, i, grid):
        assert isinstance(Leg(grid).rot, tuple)

    @pytest.mark.parametrize("name,i,grid", _LINK_CASES, ids=_LINK_IDS)
    def test_z2_rulings_works(self, name, i, grid):
        result = Leg(grid, maslov=[0, 0]).rulings(grading_mod=2)
        assert isinstance(result, list)

    @pytest.mark.parametrize("name,i,grid", _LINK_CASES, ids=_LINK_IDS)
    def test_z_graded_rulings_guard(self, name, i, grid):
        leg = Leg(grid, maslov=[0, 0])
        if any(r != 0 for r in leg.rot):
            with pytest.raises(ValueError):
                leg.rulings(grading_mod=0)
        else:
            assert isinstance(leg.rulings(grading_mod=0), list)

    @pytest.mark.parametrize("name", _PRODUCT_CHECK_LINKS)
    def test_lambda_product_condition_z3(self, name):
        grid = _LGA[name][0]
        augs = Leg(grid).dga('Z3').augmentations()
        for a in augs:
            prod = a.data[('lambda', 0)] * a.data[('lambda', 1)] % 3
            assert prod == 1, f"{name}: λ_0·λ_1 = {prod} ≠ 1 mod 3"

    @pytest.mark.parametrize("name,i,grid", _LINK_CASES, ids=_LINK_IDS)
    def test_zlambda_d_squared_zero(self, name, i, grid):
        assert Leg(grid, maslov=[0, 0]).dga('Zlambda').check_d_squared()


# ---------------------------------------------------------------------------
# Section 16: Cyclic permutation invariance (knots only)
# ---------------------------------------------------------------------------

def _col_shift(grid, k):
    """Shift all columns left by k (cyclic)."""
    X, O = list(grid[0]), list(grid[1])
    return (X[k:] + X[:k], O[k:] + O[:k])


def _row_shift(grid, k):
    """Shift all rows up by k (cyclic)."""
    n = len(grid[0])
    return ([(x + k) % n for x in grid[0]], [(o + k) % n for o in grid[1]])


def _cyclic_variants(grid):
    """Return [(desc, perm_grid)] for shifts of size 1 and n//2, both axes."""
    n = len(grid[0])
    result = []
    for k in sorted({1, n // 2}):
        result.append((f'col+{k}', _col_shift(grid, k)))
        result.append((f'row+{k}', _row_shift(grid, k)))
    return result


_CYCLIC_KNOT_GRIDS = [
    ('mK3_1', _GA['mK3_1'][0]),
    ('K4_1',  _GA['K4_1'][0]),
    ('mK5_2', _GA['mK5_2'][0]),
    ('mK7_1', _GA['mK7_1'][0]),
    ('mK6_2', _GA['mK6_2'][0]),
]

_KNOT_PERM_CASES, _KNOT_PERM_IDS = [], []
for _cp_name, _cp_grid in _CYCLIC_KNOT_GRIDS:
    for _cp_desc, _cp_perm in _cyclic_variants(_cp_grid):
        _KNOT_PERM_CASES.append((_cp_name, _cp_grid, _cp_perm))
        _KNOT_PERM_IDS.append(f'{_cp_name}/{_cp_desc}')


class TestCyclicPermutationKnots:
    """Legendrian invariants of knots are unchanged by cyclic row/column shift."""

    @pytest.mark.parametrize('name,orig,perm', _KNOT_PERM_CASES, ids=_KNOT_PERM_IDS)
    def test_tb(self, name, orig, perm):
        assert Leg(perm).tb == Leg(orig).tb

    @pytest.mark.parametrize('name,orig,perm', _KNOT_PERM_CASES, ids=_KNOT_PERM_IDS)
    def test_rot(self, name, orig, perm):
        assert Leg(perm).rot == Leg(orig).rot

    @pytest.mark.parametrize('name,orig,perm', _KNOT_PERM_CASES, ids=_KNOT_PERM_IDS)
    def test_ruling_z_graded(self, name, orig, perm):
        ref = Leg(orig)
        if ref.rot != 0:
            pytest.skip('rot ≠ 0; Z-graded ruling undefined')
        assert Leg(perm).ruling_invariant() == ref.ruling_invariant()

    @pytest.mark.parametrize('name,orig,perm', _KNOT_PERM_CASES, ids=_KNOT_PERM_IDS)
    def test_ruling_mod2(self, name, orig, perm):
        assert (Leg(perm).ruling_invariant(grading_mod=2) ==
                Leg(orig).ruling_invariant(grading_mod=2))

    @pytest.mark.parametrize('name,orig,perm', _KNOT_PERM_CASES, ids=_KNOT_PERM_IDS)
    def test_ruling_mod1(self, name, orig, perm):
        assert (Leg(perm).ruling_invariant(grading_mod=1) ==
                Leg(orig).ruling_invariant(grading_mod=1))

    @pytest.mark.parametrize('name,orig,perm', _KNOT_PERM_CASES, ids=_KNOT_PERM_IDS)
    def test_all_lin_hom(self, name, orig, perm):
        expected = {frozenset(d.items()) for d in Leg(orig).all_lin_hom()}
        actual   = {frozenset(d.items()) for d in Leg(perm).all_lin_hom()}
        assert actual == expected


# ---------------------------------------------------------------------------
# Section 17: Reference augmentation implementations
#
# Verbatim copies of ac / aug_q / aug_zn from DGA.augmentations(), lifted to
# module scope with gr and r passed explicitly.  Used to verify that any future
# optimisation of the production code produces identical output.
# ---------------------------------------------------------------------------

def _ref_rmv(dd, z):
    z_set = set(z)
    return [[m for m in poly if not z_set.intersection(m)] for poly in dd]


def _ref_sub(dd, a):
    a_set = set(a)
    return [[[x for x in m if x not in a_set] for m in poly] for poly in dd]


def _ref_trim(dd):
    def mod2(poly):
        cnt = Counter(tuple(sorted(m)) for m in poly)
        return [list(k) for k, v in cnt.items() if v % 2 == 1]
    reduced = [mod2(poly) for poly in dd]
    seen, result = set(), []
    for poly in reduced:
        if not poly:
            continue
        key = frozenset(tuple(m) for m in poly)
        if key not in seen:
            seen.add(key)
            result.append(poly)
    return result


def _ref_ac(dd, grading_mod, gr, r):
    """Reference Z/2 constraint propagation (ac), with gr/r as explicit params."""
    a1_local: list = []
    g = gr[:]
    if grading_mod == 0 and isinstance(r, int) and r != 0:
        g = [x % (2 * r) for x in g]

    def is_active(x):
        return x == 0 if grading_mod == 0 else x % grading_mod == 0

    def is_grade_one(x):
        if grading_mod == 0: return x == 1
        if grading_mod == 1: return True
        return x % grading_mod == 1

    aQ_l = [i + 1 for i, x in enumerate(g) if is_active(x)]
    a0_l = [i + 1 for i in range(len(g)) if i + 1 not in set(aQ_l)]
    grade1_idx = [i for i, x in enumerate(g) if is_grade_one(x)]
    work = _ref_trim(_ref_rmv([dd[i] for i in grade1_idx], a0_l))

    def is_impossible(w): return any(poly == [[]] for poly in w)
    def get_c0(w): return sorted({poly[0][0] for poly in w if len(poly) == 1 and len(poly[0]) == 1})
    def get_c1(w):
        res = []
        for poly in w:
            if len(poly) == 2 and [] in poly:
                others = [m for m in poly if m]
                if len(others) == 1:
                    res.extend(others[0])
        return sorted(set(res))

    if is_impossible(work):
        return None, None, None, None
    c0, c1 = get_c0(work), get_c1(work)
    while c0 or c1:
        if set(c0) & set(c1):
            return None, None, None, None
        work = _ref_trim(_ref_sub(_ref_rmv(work, c0), c1))
        aQ_l = [x for x in aQ_l if x not in c0 and x not in c1]
        a1_local = sorted(set(a1_local) | set(c1))
        a0_l = sorted(set(a0_l) | set(c0))
        if is_impossible(work):
            return None, None, None, None
        c0, c1 = get_c0(work), get_c1(work)
    return aQ_l, a1_local, a0_l, work


def _ref_aug_q(dd, s):
    """Reference Z/2 augmentation verifier (aug_q)."""
    s_set = set(s)
    for poly in dd:
        subbed = [[x for x in m if x not in s_set] for m in poly]
        if sum(1 for m in subbed if not m) % 2 != 0:
            return False
    return True


def _ref_aug_zn(zn_d, grading_mod, n, num_comp, lv_inner, gr, r):
    """Reference Z/n brute-force augmentation search (aug_zn), with gr/r explicit."""
    g_eff = [x % (2 * r) for x in gr] if (grading_mod == 0 and isinstance(r, int) and r != 0) else gr[:]

    def is_grade0(x):
        return x == 0 if grading_mod == 0 else x % grading_mod == 0

    def is_grade1(x):
        if grading_mod == 0: return x == 1
        if grading_mod == 1: return True
        return x % grading_mod == 1

    grade0_gens = [i + 1 for i, x in enumerate(g_eff) if is_grade0(x)]
    grade1_gens = [i + 1 for i, x in enumerate(g_eff) if is_grade1(x)]
    grade0_set = set(grade0_gens)

    units = [v for v in range(1, n) if _gcd(v, n) == 1]
    lambda_ranges = [
        [lv_inner[c]] if (lv_inner is not None and c in lv_inner) else units
        for c in range(num_comp)
    ]

    conditions = [
        [(w, coeff) for w, coeff in zn_d[g1 - 1].items()
         if all(gi in grade0_set for gi in w if isinstance(gi, int))]
        for g1 in grade1_gens
    ]

    def eval_cond(poly_terms, augm_dict):
        total = 0
        for word, coeff in poly_terms:
            term = coeff % n
            for letter in word:
                if isinstance(letter, int):
                    term = (term * augm_dict.get(letter, 0)) % n
                else:
                    _, c, k = letter
                    term = (term * pow(augm_dict[('lambda', c)], k, n)) % n
            total = (total + term) % n
        return total

    result = []
    for gen_vals in product(range(n), repeat=len(grade0_gens)):
        base = dict(zip(grade0_gens, gen_vals))
        for lam_vals in product(*lambda_ranges):
            augm_dict = dict(base)
            for c, v in enumerate(lam_vals):
                augm_dict[('lambda', c)] = v
            if all(eval_cond(cond, augm_dict) == 0 for cond in conditions):
                result.append(dict(augm_dict))
    return result


def _ref_augmentations_z2(dga, grading_mod=0):
    """Run the reference Z/2 pipeline; return list of sorted generator-index lists.

    dga.differential is the general word-dict format (every ring, including
    Z/2); this independent reference implementation works on a simpler Z/2
    monomial-list format (chord indices only, no basepoint letters -- Z/2
    never needed them, since its only unit is 1), so convert here. Z/2's
    surviving dict entries always have coefficient 1 (0-entries are dropped);
    basepoint letters ('lambda', c, k) always evaluate to 1 for Z/2, so
    dropping them from a word is exact, not an approximation (a word that was
    purely basepoint letters becomes the empty/constant monomial).
    """
    d = [[[g for g in word if isinstance(g, int)] for word in poly]
         for poly in dga.differential]
    gr = dga.leg.grading
    r = dga.leg.rot
    aQ, a1, a0, d_red = _ref_ac(d, grading_mod, gr, r)
    if aQ is None:
        return []
    if not aQ and not a1:
        return [[]]
    result = []
    for sz in range(len(aQ) + 1):
        for subset in combinations(aQ, sz):
            s = sorted(a1 + list(subset))
            if _ref_aug_q(d_red, s):
                result.append(s)
    return result


def _ref_augmentations_zn(dga, grading_mod=0, lambda_values=None):
    """Run the reference Z/n pipeline; return list of augmentation dicts."""
    n = dga.ring.modulus
    num_comp = dga.leg.num_components
    gr = dga.leg.grading
    r = dga.leg.rot
    if lambda_values is not None:
        lv = lambda_values
    elif num_comp == 1:
        lv = {0: n - 1}
    else:
        lv = None
    # Drop zero-valued generators, matching Augmentation.data's sparse format.
    return [{k: v for k, v in a.items() if not (isinstance(k, int) and v == 0)}
            for a in _ref_aug_zn(dga.differential, grading_mod, n, num_comp, lv, gr, r)]


_AUG_Z2_CASES = [
    ('trefoil',  Leg(TREFOIL).dga(GroundRing.Z2)),
    ('fig_eight', Leg(FIG_EIGHT).dga(GroundRing.Z2)),
    ('M52_A',    Leg(M52_A).dga(GroundRing.Z2)),
    ('M52_B',    Leg(M52_B).dga(GroundRing.Z2)),
]

_AUG_ZN_CASES = [
    ('trefoil_Z3',      Leg(TREFOIL).dga('Z3'),                          0,  None),
    ('trefoil_Z3_lv1',  Leg(TREFOIL).dga('Z3'),                          0,  {0: 1}),
    ('hopf_Z3',         Leg(HOPF, maslov=HOPF_MASLOV).dga('Z3'),         0,  None),
    ('hopf_Z3_lv01',    Leg(HOPF, maslov=HOPF_MASLOV).dga('Z3'),         0,  {0: 1}),
]


class TestAugReferenceImpl:
    """Production augmentations() output matches the copied reference implementations."""

    @pytest.mark.parametrize('name,dga', _AUG_Z2_CASES, ids=[c[0] for c in _AUG_Z2_CASES])
    def test_z2_count_matches_reference(self, name, dga):
        prod = dga.augmentations()
        ref  = _ref_augmentations_z2(dga)
        assert len(prod) == len(ref)

    @pytest.mark.parametrize('name,dga', _AUG_Z2_CASES, ids=[c[0] for c in _AUG_Z2_CASES])
    def test_z2_set_matches_reference(self, name, dga):
        prod = {frozenset(a.support) for a in dga.augmentations()}
        ref  = {frozenset(raw)   for raw in _ref_augmentations_z2(dga)}
        assert prod == ref

    @pytest.mark.parametrize('name,dga,gm,lv', _AUG_ZN_CASES, ids=[c[0] for c in _AUG_ZN_CASES])
    def test_zn_count_matches_reference(self, name, dga, gm, lv):
        prod = dga.augmentations(grading_mod=gm, lambda_values=lv)
        ref  = _ref_augmentations_zn(dga, grading_mod=gm, lambda_values=lv)
        assert len(prod) == len(ref)

    @pytest.mark.parametrize('name,dga,gm,lv', _AUG_ZN_CASES, ids=[c[0] for c in _AUG_ZN_CASES])
    def test_zn_set_matches_reference(self, name, dga, gm, lv):
        prod = {frozenset(a.data.items()) for a in dga.augmentations(grading_mod=gm, lambda_values=lv)}
        ref  = {frozenset(d.items())      for d  in _ref_augmentations_zn(dga, grading_mod=gm, lambda_values=lv)}
        assert prod == ref


# ---------------------------------------------------------------------------
# Bulk parametrised tests: atlas knots ≤9 crossings and link grids ≤8 crossings
# grading_mod ∈ {0, 1, 2}; invalid (rot, grading_mod) pairs are filtered out.
# ---------------------------------------------------------------------------

def _knot_cx_num(name: str) -> int:
    s = name.lstrip('m')[1:]   # 'mK7_2' → '7_2', 'K10_139' → '10_139'
    digits = ''
    for ch in s:
        if ch.isdigit():
            digits += ch
        else:
            break
    return int(digits) if digits else 999


def _link_cx_num(name: str) -> int:
    idx = name.index('L')
    s = name[idx + 1:]
    digits = ''
    for ch in s:
        if ch.isdigit():
            digits += ch
        else:
            break
    return int(digits) if digits else 999


def _gm_ok(leg, gm: int) -> bool:
    """Return True iff grading_mod=gm is compatible with this Leg's rot values."""
    rots = leg.rot if isinstance(leg.rot, tuple) else (leg.rot,)
    if gm == 0:
        return all(r == 0 for r in rots)
    return all((2 * r) % gm == 0 for r in rots)


def _z3_grade0_count(leg, gm: int) -> int:
    """Count the grade-0 (mod gm) generators; proxy for Z/3 brute-force cost."""
    gr = leg.grading
    r_raw = leg.rot
    r = r_raw[0] if isinstance(r_raw, tuple) else r_raw
    if gm == 0:
        g_eff = [x % (2 * r) for x in gr] if isinstance(r, int) and r != 0 else gr[:]
        return sum(1 for x in g_eff if x == 0)
    return sum(1 for x in gr if x % gm == 0)


# Thresholds for brute-force reference tests.
# gm=1 treats every generator as grade-0; cap total generators at 14 to avoid
# exponential blowup in the Z/2 reference (2^14 = 16k, typically <0.5s).
# gm=0,2: grade-0 is a strict subset; all cases in scope are fast for Z/2.
# Z/3 reference (3^n brute force): cap grade-0 count at 10 (3^10 = 59k).
_MAX_GM1_TOTAL_GENS = 14
_MAX_Z3_GRADE0 = 10


def _z2_feasible(leg, gm: int) -> bool:
    """Return True iff the Z/2 reference brute force is expected to be fast."""
    if gm == 1:
        return len(leg.grading) <= _MAX_GM1_TOTAL_GENS
    return True


_KNOT_AUG_CASES: list = []
_KNOT_AUG_IDS:   list = []
_Z3_KNOT_AUG_CASES: list = []
_Z3_KNOT_AUG_IDS:   list = []
for _kac_name, _kac_braids in sorted(ATLAS.items()):
    if _knot_cx_num(_kac_name) > 9:
        continue
    for _kac_i, _kac_b in enumerate(_kac_braids):
        _kac_leg  = Leg(_kac_b)
        _kac_dga2 = _kac_leg.dga(GroundRing.Z2)
        _kac_dga3 = _kac_leg.dga('Z3')
        _kac_sfx  = '' if len(_kac_braids) == 1 else f'.{_kac_i}'
        for _kac_gm in (0, 1, 2):
            if not _gm_ok(_kac_leg, _kac_gm):
                continue
            if not _z2_feasible(_kac_leg, _kac_gm):
                continue
            _entry = (_kac_dga2, _kac_dga3, _kac_gm)
            _id    = f'{_kac_name}{_kac_sfx}_gm{_kac_gm}'
            _KNOT_AUG_CASES.append(_entry)
            _KNOT_AUG_IDS.append(_id)
            if _z3_grade0_count(_kac_leg, _kac_gm) <= _MAX_Z3_GRADE0:
                _Z3_KNOT_AUG_CASES.append(_entry)
                _Z3_KNOT_AUG_IDS.append(_id)

_LINK_AUG_CASES: list = []
_LINK_AUG_IDS:   list = []
_Z3_LINK_AUG_CASES: list = []
_Z3_LINK_AUG_IDS:   list = []
for _lac_name in sorted(_LGA.keys()):
    if _link_cx_num(_lac_name) > 8:
        continue
    for _lac_i, _lac_grid in enumerate(_LGA[_lac_name]):
        _lac_leg  = Leg(_lac_grid)
        _lac_dga2 = _lac_leg.dga(GroundRing.Z2)
        _lac_dga3 = _lac_leg.dga('Z3')
        for _lac_gm in (0, 1, 2):
            if not _gm_ok(_lac_leg, _lac_gm):
                continue
            if not _z2_feasible(_lac_leg, _lac_gm):
                continue
            _entry = (_lac_dga2, _lac_dga3, _lac_gm)
            _id    = f'{_lac_name}.{_lac_i}_gm{_lac_gm}'
            _LINK_AUG_CASES.append(_entry)
            _LINK_AUG_IDS.append(_id)
            if _z3_grade0_count(_lac_leg, _lac_gm) <= _MAX_Z3_GRADE0:
                _Z3_LINK_AUG_CASES.append(_entry)
                _Z3_LINK_AUG_IDS.append(_id)


class TestAugSearchLimit:
    """Tests for the max_search guard in DGA.augmentations()."""

    def test_z2_auto_raises_when_limit_exceeded(self):
        # mK3_1 has 10 Z/2 augmentations (gm=0), so aQ after ac() is non-empty.
        # max_search=1 forces a raise whenever any brute-force search is needed.
        dga = Leg(ATLAS['mK3_1'][0]).dga(GroundRing.Z2)
        with pytest.raises(AugSearchLimitError):
            dga.augmentations(grading_mod=0, max_search=1)

    def test_z2_auto_succeeds_with_larger_limit(self):
        dga = Leg(ATLAS['mK3_1'][0]).dga(GroundRing.Z2)
        augs = dga.augmentations(grading_mod=0, max_search=DEFAULT_AUG_SEARCH_LIMIT)
        assert len(augs) == 10

    def test_z2_auto_no_limit(self):
        dga = Leg(ATLAS['mK3_1'][0]).dga(GroundRing.Z2)
        augs = dga.augmentations(grading_mod=0, max_search=None)
        assert len(augs) == 10

    def test_zn_raises_when_limit_exceeded(self):
        # mK3_1 has 30 Z/3 augmentations (gm=0); search space is 3^5 = 243 after presolve.
        dga = Leg(ATLAS['mK3_1'][0]).dga('Z3')
        with pytest.raises(AugSearchLimitError):
            dga.augmentations(grading_mod=0, max_search=1)

    def test_zn_succeeds_with_larger_limit(self):
        dga = Leg(ATLAS['mK3_1'][0]).dga('Z3')
        augs = dga.augmentations(grading_mod=0, max_search=DEFAULT_AUG_SEARCH_LIMIT)
        assert len(augs) == 30

    def test_inconsistent_dga_no_raise(self):
        # K6_2 has 0 Z/3 augmentations; presolve detects inconsistency immediately,
        # so no brute-force search runs and the limit is never reached.
        dga = Leg(ATLAS['K6_2'][0]).dga('Z3')
        augs = dga.augmentations(grading_mod=0, max_search=1)
        assert augs == []

    def test_limit_enforced_on_cache_hit(self):
        # max_search is a resource guard, not part of the augmentations cache key
        # (the result is max_search-independent). A first call under a generous
        # limit caches the result; a later, *stricter* call on the same key must
        # still be checked against the cached search size, not silently bypassed.
        dga = Leg(ATLAS['mK3_1'][0]).dga(GroundRing.Z2)
        augs = dga.augmentations(grading_mod=0, max_search=None)  # populate cache
        assert len(augs) == 10
        with pytest.raises(AugSearchLimitError):
            dga.augmentations(grading_mod=0, max_search=1)  # cache hit, still enforced
        # And a stricter-but-sufficient limit on the cache hit still returns.
        assert len(dga.augmentations(grading_mod=0, max_search=DEFAULT_AUG_SEARCH_LIMIT)) == 10

    def test_default_limit_global_reassignable(self):
        # Omitting max_search resolves DEFAULT_AUG_SEARCH_LIMIT at call time (via a
        # sentinel default), so reassigning the module global takes effect -- it does
        # not get frozen into the function's __defaults__ at import time.
        import legendrian as _leg
        saved = _leg.DEFAULT_AUG_SEARCH_LIMIT
        try:
            _leg.DEFAULT_AUG_SEARCH_LIMIT = 1  # absurdly strict
            dga = Leg(ATLAS['mK3_1'][0]).dga(GroundRing.Z2)
            with pytest.raises(AugSearchLimitError):
                dga.augmentations(grading_mod=0)  # omitted -> resolves to the new global
            # Explicit None still disables, regardless of the global.
            assert len(dga.augmentations(grading_mod=0, max_search=None)) == 10
        finally:
            _leg.DEFAULT_AUG_SEARCH_LIMIT = saved

    def test_all_lin_hom_forwards_max_search(self):
        # all_lin_hom must be able to push a large search space through the limit
        # directly via max_search=None -- and a strict limit on the first
        # computation must propagate.
        dga = Leg(ATLAS['mK3_1'][0]).dga(GroundRing.Z2)
        with pytest.raises(AugSearchLimitError):
            dga.all_lin_hom(grading_mod=0, max_search=1)
        fresh = Leg(ATLAS['mK3_1'][0]).dga(GroundRing.Z2)
        assert fresh.all_lin_hom(grading_mod=0, max_search=None) == [{1: 1, 0: 2}]

    def test_leg_shorthands_forward_max_search(self):
        # The Leg-level convenience delegators forward max_search to the DGA methods.
        leg = Leg(ATLAS['mK3_1'][0])
        with pytest.raises(AugSearchLimitError):
            leg.augmentations(grading_mod=0, max_search=1)
        with pytest.raises(AugSearchLimitError):
            leg.all_lin_hom(grading_mod=0, max_search=1)
        assert len(leg.augmentations(grading_mod=0, max_search=None)) == 10
        assert leg.all_lin_hom(grading_mod=0, max_search=None) == [{1: 1, 0: 2}]


class TestAugReferenceBulk:
    """Agreement between new and old aug code for all atlas knots ≤9 and links ≤8 crossings,
    across grading_mod ∈ {0, 1, 2}.

    Z/3 reference comparison (brute-force O(3^n)) is restricted to cases with ≤ 10
    grade-0 generators to keep the suite fast; larger cases are covered by Z/2 checks.
    """

    # --- knots ---

    @pytest.mark.parametrize('dga2,dga3,gm', _KNOT_AUG_CASES, ids=_KNOT_AUG_IDS)
    def test_knot_z2_auto_matches_reference(self, dga2, dga3, gm):
        prod = dga2.augmentations(grading_mod=gm)
        ref  = _ref_augmentations_z2(dga2, grading_mod=gm)
        assert len(prod) == len(ref)
        assert {frozenset(a.support) for a in prod} == {frozenset(r) for r in ref}

    @pytest.mark.parametrize('dga2,dga3,gm', _Z3_KNOT_AUG_CASES, ids=_Z3_KNOT_AUG_IDS)
    def test_knot_z3_matches_reference(self, dga2, dga3, gm):
        prod = dga3.augmentations(grading_mod=gm)
        ref  = _ref_augmentations_zn(dga3, grading_mod=gm)
        assert len(prod) == len(ref)
        assert {frozenset(a.data.items()) for a in prod} == {frozenset(d.items()) for d in ref}

    # --- links ---

    @pytest.mark.parametrize('dga2,dga3,gm', _LINK_AUG_CASES, ids=_LINK_AUG_IDS)
    def test_link_z2_auto_matches_reference(self, dga2, dga3, gm):
        prod = dga2.augmentations(grading_mod=gm)
        ref  = _ref_augmentations_z2(dga2, grading_mod=gm)
        assert len(prod) == len(ref)
        assert {frozenset(a.support) for a in prod} == {frozenset(r) for r in ref}

    @pytest.mark.parametrize('dga2,dga3,gm', _Z3_LINK_AUG_CASES, ids=_Z3_LINK_AUG_IDS)
    def test_link_z3_matches_reference(self, dga2, dga3, gm):
        prod = dga3.augmentations(grading_mod=gm)
        ref  = _ref_augmentations_zn(dga3, grading_mod=gm)
        assert len(prod) == len(ref)
        assert {frozenset(a.data.items()) for a in prod} == {frozenset(d.items()) for d in ref}


# ---------------------------------------------------------------------------
# Section 17b: DGA.one_aug -- single augmentation via backtracking search
# ---------------------------------------------------------------------------

def _aug_satisfies_diff(dga, aug):
    """True iff eps∘∂ = 0, i.e. aug is a genuine augmentation: every differential
    polynomial vanishes mod n under aug.  Independent of augmentations() so it can
    validate one_aug results on diagrams too large for augmentations() to list."""
    n = dga.ring.modulus
    data = aug.data
    gen_val = lambda g: data.get(g, 0)
    lam_val = lambda c: data[('lambda', c)]

    def ev(letter):
        if isinstance(letter, int):
            return gen_val(letter)
        _, c, k = letter
        return pow(lam_val(c), k, n)

    for poly in dga.differential:
        items = poly.items() if isinstance(poly, dict) else [(tuple(m), 1) for m in poly]
        total = 0
        for word, coeff in items:
            term = coeff % n
            for letter in word:
                term = (term * ev(letter)) % n
            total = (total + term) % n
        if total != 0:
            return False
    return True


# A spread of atlas knots and links over Z/2 and Z/3, subsampled from the bulk
# augmentation case lists (Z/3 uses the grade-0-capped lists so augmentations()
# is enumerable for the membership comparison).
_ONE_AUG_CASES = (
    [(e[0], e[2]) for e in _KNOT_AUG_CASES[::6]] +
    [(e[0], e[2]) for e in _LINK_AUG_CASES[::6]] +
    [(e[1], e[2]) for e in _Z3_KNOT_AUG_CASES[::6]] +
    [(e[1], e[2]) for e in _Z3_LINK_AUG_CASES[::6]]
)
_ONE_AUG_IDS = (
    ['z2_' + i for i in _KNOT_AUG_IDS[::6]] +
    ['z2_' + i for i in _LINK_AUG_IDS[::6]] +
    ['z3_' + i for i in _Z3_KNOT_AUG_IDS[::6]] +
    ['z3_' + i for i in _Z3_LINK_AUG_IDS[::6]]
)


class TestOneAug:
    """DGA.one_aug returns one augmentation (or None), agreeing with the full
    enumeration in augmentations() on existence and membership."""

    @pytest.mark.parametrize('dga,gm', _ONE_AUG_CASES, ids=_ONE_AUG_IDS)
    def test_existence_and_membership(self, dga, gm):
        """Headline: one_aug exists iff augmentations() is nonempty, and when it
        exists it is one of them.  Both simplify modes, Z/2 and Z/3."""
        augs = dga.augmentations(grading_mod=gm)
        canon = {frozenset(a.data.items()) for a in augs}
        for simplify in (True, False):
            dga._augmentations_cache.clear()   # force the backtracking search,
            oa = dga.one_aug(grading_mod=gm, simplify=simplify)  # not the read-back
            assert (oa is not None) == bool(augs)
            if oa is not None:
                assert frozenset(oa.data.items()) in canon
                assert _aug_satisfies_diff(dga, oa)

    def test_validity_hand_case(self):
        """eps∘∂ = 0 holds directly for one_aug on the trefoil, both rings."""
        for ring in ('Z2', 'Z3'):
            oa = Leg(TREFOIL).dga(ring).one_aug()
            assert oa is not None
            assert _aug_satisfies_diff(Leg(TREFOIL).dga(ring), oa)

    @pytest.mark.parametrize('modulus', [4, 6])
    def test_composite_n(self, modulus):
        """Composite Z/n exercises the substitution-only propagate branch (no
        Gaussian step).  Agrees with augmentations() on existence and membership."""
        ring = GroundRing.Zn(modulus)
        for braid in (TREFOIL, FIG_EIGHT):
            dga = Leg(braid).dga(ring)
            for gm in (0, 1):
                if not _gm_ok(Leg(braid), gm):
                    continue
                try:
                    augs = dga.augmentations(grading_mod=gm, max_search=2 * 10**6)
                except AugSearchLimitError:
                    continue   # too large to enumerate for a membership comparison
                canon = {frozenset(a.data.items()) for a in augs}
                for simplify in (True, False):
                    dga._augmentations_cache.clear()   # force the search branch
                    oa = dga.one_aug(grading_mod=gm, simplify=simplify)
                    assert (oa is not None) == bool(augs)
                    if oa is not None:
                        assert frozenset(oa.data.items()) in canon
                        assert _aug_satisfies_diff(dga, oa)

    def test_no_augmentation(self):
        """A DGA with a constant term d(c)=1 has no augmentation -> None."""
        for ring in (GroundRing.Z2, GroundRing.Zn(3), GroundRing.Zn(4)):
            dga = DGA.abstract(gradings=[1], differential=[{(): 1}],
                               ring=ring, rot=0, num_components=1)
            assert dga.augmentations() == []
            for simplify in (True, False):
                assert dga.one_aug(simplify=simplify) is None

    def test_no_augmentation_geometric(self):
        """A geometric diagram with empty augmentations() in some grading_mod."""
        for braid in (TREFOIL, FIG_EIGHT):
            leg = Leg(braid)
            for ring in ('Z2', 'Z3'):
                dga = leg.dga(ring)
                for gm in (0, 1, 2):
                    if not _gm_ok(leg, gm):
                        continue
                    if dga.augmentations(grading_mod=gm):
                        continue
                    # augmentations() empty here -> one_aug must agree
                    assert dga.one_aug(grading_mod=gm, simplify=True) is None
                    assert dga.one_aug(grading_mod=gm, simplify=False) is None

    def test_pruning_win_real_diagram(self):
        """mK6_1.0 over Z/3, ungraded: augmentations() blows the default search
        limit, but one_aug finds a valid augmentation by pruning."""
        dga = Leg('mK6_1.0').dga('Z3')
        with pytest.raises(AugSearchLimitError):
            dga.augmentations(grading_mod=1)
        for simplify in (True, False):
            oa = dga.one_aug(grading_mod=1, simplify=simplify)
            assert oa is not None
            assert _aug_satisfies_diff(dga, oa)

    def test_pruning_with_forced_nonzero(self):
        """A constructed DGA where the all-zero augmentation is INVALID (d(c)=1+a
        forces eps(a) = -1), so the search must backtrack off its 0-first guess
        rather than accept the first leaf."""
        for ring, n in [(GroundRing.Z2, 2), (GroundRing.Zn(3), 3), (GroundRing.Zn(5), 5)]:
            # gen1 = a (deg 0), gen2 = c (deg 1); d(a) = 0, d(c) = 1 + a
            dga = DGA.abstract(gradings=[0, 1], differential=[{}, {(): 1, (1,): 1}],
                               ring=ring, rot=0, num_components=1)
            oa = dga.one_aug(simplify=False)
            assert oa is not None
            a_val = oa.data.get(1, 0)
            assert a_val == n - 1                     # eps(a) = -1 mod n
            assert _aug_satisfies_diff(dga, oa)

    def test_unconstrained_lambda(self):
        """Regression: a 2-component DGA whose conditions mention no basepoint
        leaves both lambda_c unconstrained.  one_aug must default them to units
        (not omit them -> _eval_letter KeyError), and land in augmentations()."""
        dga = DGA.abstract(gradings=[0, 1], differential=[{}, {(1,): 1}],
                           ring=GroundRing.Zn(3), rot=(0, 0), num_components=2)
        augs = dga.augmentations()
        canon = {frozenset(a.data.items()) for a in augs}
        for simplify in (True, False):
            dga._augmentations_cache.clear()   # exercise the search's λ-defaulter,
            oa = dga.one_aug(simplify=simplify)  # not the cache read-back
            assert oa is not None
            assert ('lambda', 0) in oa.data and ('lambda', 1) in oa.data
            assert oa.data[('lambda', 0)] in (1, 2) and oa.data[('lambda', 1)] in (1, 2)
            assert frozenset(oa.data.items()) in canon

    def test_respects_knot_lambda_convention(self):
        """augmentations() pins a knot's λ to its default (−1); one_aug must use
        the same convention.  A constructed DGA whose equation linearly forces λ
        to a DIFFERENT unit therefore has no augmentation under the convention --
        one_aug must return None, not an off-convention λ.  (For a genuine knot
        the equations force λ=−1 anyway, so this only bites on abstract DGAs, but
        it keeps one_aug consistent with augmentations() on them.)"""
        # d(c) = λ_0 + 2 over Z/5 forces λ_0 = 3, but the knot default is 4.
        dga = DGA.abstract(gradings=[0, 1], differential=[{}, {(('lambda', 0, 1),): 1, (): 2}],
                           ring=GroundRing.Zn(5), rot=0, num_components=1)
        assert dga.augmentations() == []
        for simplify in (True, False):
            assert dga.one_aug(simplify=simplify) is None
        # d(c) = λ_0 + 1 forces λ_0 = 4 = the default -> augmentation exists.
        dga2 = DGA.abstract(gradings=[0, 1], differential=[{}, {(('lambda', 0, 1),): 1, (): 1}],
                            ring=GroundRing.Zn(5), rot=0, num_components=1)
        oa = dga2.one_aug(simplify=False)
        assert oa is not None and oa.data[('lambda', 0)] == 4
        assert frozenset(oa.data.items()) in {frozenset(a.data.items()) for a in dga2.augmentations()}

    def test_budget_guard(self):
        """max_nodes raises AugSearchLimitError when exceeded; None disables it."""
        dga = Leg('mK6_1.0').dga('Z3')
        with pytest.raises(AugSearchLimitError):
            dga.one_aug(grading_mod=1, simplify=False, max_nodes=1)
        # No cap -> succeeds (the diagram does have an augmentation).
        assert dga.one_aug(grading_mod=1, simplify=False, max_nodes=None) is not None

    def test_default_node_limit_used_when_omitted(self):
        """Omitting max_nodes uses DEFAULT_ONE_AUG_NODE_LIMIT (a generous guard):
        a tiny diagram resolves well within it."""
        assert DEFAULT_ONE_AUG_NODE_LIMIT >= 10**4
        assert Leg(TREFOIL).dga('Z3').one_aug() is not None

    @staticmethod
    def _unsat_nonlinear_dga(K=6):
        """A DGA with no augmentation that linear presolve CANNOT prune: d(c1)=1+P,
        d(c2)=2+P with P = a_1...a_K over Z/3 (1=2 mod 3 is impossible).  The space
        is 3^K, so brute force must enumerate, but the conditions are nonlinear."""
        gens = [0] * K + [1, 1]
        prod = tuple(range(1, K + 1))
        diff = [{} for _ in range(K)] + [{(): 1, prod: 1}, {(): 2, prod: 1}]
        return DGA.abstract(gradings=gens, differential=diff,
                            ring=GroundRing.Zn(3), rot=0, num_components=1)

    def test_none_caches_emptiness(self):
        """one_aug returning None certifies no augmentation exists and records []
        in augmentations()'s cache, so a later augmentations() returns []."""
        for simplify in (True, False):
            dga = self._unsat_nonlinear_dga()
            assert dga.one_aug(simplify=simplify) is None
            assert dga.augmentations() == []

    def test_certifies_empty_where_brute_force_would_raise(self):
        """one_aug certifies emptiness even when augmentations()'s own brute force
        would exceed max_search; the cached [] then lets it return without raising."""
        # Without one_aug first, a tight max_search raises (nonlinear -> no presolve cut).
        fresh = self._unsat_nonlinear_dga()
        with pytest.raises(AugSearchLimitError):
            fresh.augmentations(max_search=1)
        # one_aug certifies empty, caches [], and now even the tight limit returns [].
        dga = self._unsat_nonlinear_dga()
        assert dga.one_aug(simplify=False) is None
        assert dga.augmentations(max_search=1) == []

    def test_found_does_not_cache(self):
        """When one_aug finds an augmentation it must NOT poison the augmentations
        cache with a partial result -- augmentations() still returns the full set."""
        expected = len(Leg(TREFOIL).dga('Z3').augmentations())   # fresh, full set
        assert expected > 1
        dga = Leg(TREFOIL).dga('Z3')
        assert dga.one_aug(simplify=False) is not None
        assert len(dga.augmentations()) == expected   # full set, not a cached singleton/empty

    def test_reuses_cached_augmentations(self):
        """When augmentations() has already enumerated the set, one_aug returns
        one of those directly -- nonempty (a) and empty (b) -- without searching."""
        # (a) nonempty: returns a member of the cached set.
        dga = Leg(TREFOIL).dga('Z3')
        augs = dga.augmentations()
        assert len(augs) > 1
        oa = dga.one_aug(simplify=False)
        assert oa is not None
        assert frozenset(oa.data.items()) in {frozenset(a.data.items()) for a in augs}
        # It genuinely reads the cache: overwrite the cached list with a sentinel
        # under one_aug's key (knot λ→−1 = 2 mod 3) and get that object back.
        sentinel = Augmentation({1: 0, ('lambda', 0): 2}, dga, 0)
        dga._augmentations_cache[(0, frozenset({(0, 2)}))] = [sentinel]
        assert dga.one_aug(simplify=False) is sentinel
        # (b) empty: a cached [] yields None without searching or simplifying.
        empty = self._unsat_nonlinear_dga()
        assert empty.augmentations() == []
        for simplify in (True, False):
            assert empty.one_aug(simplify=simplify) is None

    def test_determinism(self):
        """Two calls return equal augmentation data (deterministic search)."""
        for ring in ('Z2', 'Z3'):
            dga = Leg(FIG_EIGHT).dga(ring)
            a = dga.one_aug(grading_mod=1, simplify=False)
            b = dga.one_aug(grading_mod=1, simplify=False)
            assert a is not None and b is not None
            assert a.data == b.data

    def test_simplify_default_is_true(self):
        """one_aug() defaults to simplify=True; both branches give valid augs."""
        dga = Leg(FIG_EIGHT).dga('Z3')
        oa_default = dga.one_aug()
        oa_true = dga.one_aug(simplify=True)
        oa_false = dga.one_aug(simplify=False)
        assert oa_default is not None and oa_true is not None and oa_false is not None
        assert _aug_satisfies_diff(dga, oa_default)
        assert _aug_satisfies_diff(dga, oa_false)
        # default matches simplify=True
        assert oa_default.data == oa_true.data

    def test_domain_guards(self):
        """Z[λ] -> NotImplementedError; grading_mod ∤ 2*rot -> ValueError."""
        with pytest.raises(NotImplementedError):
            Leg(TREFOIL).dga('Zlambda').one_aug()
        # rot = 1 -> 2*rot = 2; grading_mod = 3 does not divide 2.
        dga = DGA.abstract(gradings=[0], differential=[{}],
                           ring=GroundRing.Zn(3), rot=1, num_components=1)
        with pytest.raises(ValueError):
            dga.one_aug(grading_mod=3)

    def test_leg_shorthand(self):
        """Leg.one_aug delegates to the DGA method."""
        oa = Leg(TREFOIL).one_aug(modulus=3)
        assert oa is not None
        assert _aug_satisfies_diff(Leg(TREFOIL).dga('Z3'), oa)


# ---------------------------------------------------------------------------
# Section 18: minimize_generators
# ---------------------------------------------------------------------------

from legendrian.data.grid_atlas import minimize_generators as _min_gen


def _ng(grid):
    leg = Leg(grid)
    return len(leg.braid) + leg.num_cusps


_MINGEN_STRIDE = 4  # sample every Nth entry to keep test time ~1s; full atlas covered


def _minimize_generators_check(atlas):
    # Flatten all (name, rep_index, grid) triples, sample every _MINGEN_STRIDE-th
    # entry across the sorted atlas so coverage is spread throughout, not front-loaded.
    all_cases = [
        (name, i, grid)
        for name in sorted(atlas)
        for i, grid in enumerate(atlas[name])
    ]
    failures = []
    for idx, (name, i, grid) in enumerate(all_cases):
        if idx % _MINGEN_STRIDE != 0:
            continue
        orig_ng = _ng(grid)
        best_xp, best_op, best_ng = _min_gen(*grid)
        best_grid = (list(best_xp), list(best_op))
        actual_ng = _ng(best_grid)
        if best_ng != actual_ng:
            failures.append(f'{name}.{i}: reported {best_ng} but actual {actual_ng}')
        if best_ng > orig_ng:
            failures.append(f'{name}.{i}: minimized ({best_ng}) > original ({orig_ng})')
    return failures


def test_minimize_generators_knot_atlas():
    failures = _minimize_generators_check(_GA)
    assert not failures, '\n'.join(failures)


def test_minimize_generators_link_atlas():
    failures = _minimize_generators_check(_LGA)
    assert not failures, '\n'.join(failures)


# ---------------------------------------------------------------------------
# Section 19: Petkova atlas loader
# ---------------------------------------------------------------------------

from legendrian.data.petkova_atlas import (
    _DATA_DIR as _PETKOVA_DATA_DIR,
    layer1 as _petkova_layer1,
    layer2 as _petkova_layer2,
    layer3 as _petkova_layer3,
    layer1_by_id as _petkova_layer1_by_id,
    layer1_by_knot as _petkova_layer1_by_knot,
    to_leg_grid as _petkova_to_leg_grid,
)

_PETKOVA_AVAILABLE = (_PETKOVA_DATA_DIR / 'layer1.csv').exists()
_petkova_skip = pytest.mark.skipif(
    not _PETKOVA_AVAILABLE,
    reason='Petkova CSV data not present in legendrian/data/',
)

_PETKOVA_STRIDE = 4  # sample every Nth layer-1 entry for to_leg_grid checks


@_petkova_skip
def test_petkova_layer_counts():
    assert sum(1 for _ in _petkova_layer1()) == 2696
    assert sum(1 for _ in _petkova_layer2()) == 2219
    assert sum(1 for _ in _petkova_layer3()) == 2888


@_petkova_skip
def test_petkova_layer1_by_knot_count():
    assert len(_petkova_layer1_by_knot()) == 466


@_petkova_skip
def test_petkova_layer1_by_id_roundtrip():
    by_id = _petkova_layer1_by_id()
    for e in _petkova_layer1():
        assert by_id[e.grid_id] is e or by_id[e.grid_id].grid_id == e.grid_id


@_petkova_skip
def test_petkova_to_leg_grid():
    # Verify tb and rot match the CSV metadata for every _PETKOVA_STRIDE-th entry.
    # The CSV's r has the opposite sign to ours, uniformly (all 1498 layer-1
    # entries with r != 0).
    failures = []
    for idx, e in enumerate(_petkova_layer1()):
        if idx % _PETKOVA_STRIDE != 0:
            continue
        x, o = _petkova_to_leg_grid(e)
        leg = Leg((list(x), list(o)))
        if leg.tb != e.tb:
            failures.append(f'{e.grid_id}: tb {leg.tb} != {e.tb}')
        if leg.rot != -e.r:
            failures.append(f'{e.grid_id}: rot {leg.rot} != -{e.r}')
    assert not failures, '\n'.join(failures)


# ---------------------------------------------------------------------------
# Section 20: Satellite constructions
# ---------------------------------------------------------------------------
# Universal formulas (verified across all 109 single-component atlas knots):
#   whitehead_double(K):  num_components=1, tb=1,       rot=0
#   twisted_2cable(K):    num_components=1, tb=4*tb+1,  rot=2*rot
#   two_copy(K):          num_components=2, tb=4*tb,    rot=(0,0) when rot(K)=0;
#                         for rot(K)≠0, rot depends on more than just (tb,rot)
#   two_copy_shifted(K):  num_components=2, tb=0,       rot same pattern as two_copy

def _all_atlas_knots():
    """All single-component Leg objects from ATLAS."""
    return [Leg(b) for braids in ATLAS.values() for b in braids
            if Leg(b).num_components == 1]


def _small_atlas_knots(max_crossings=9):
    """Single-component atlas knots with crossing number at most max_crossings."""
    result = []
    for name, braids in ATLAS.items():
        m = re.match(r'm?K(\d+)', name)
        if m and int(m.group(1)) <= max_crossings:
            for b in braids:
                k = Leg(b)
                if k.num_components == 1:
                    result.append(k)
    return result


class TestConstructions:

    def test_atlas_num_components(self):
        for k in _all_atlas_knots():
            assert whitehead_double(k).num_components == 1, k.name
            assert twisted_2cable(k).num_components == 1, k.name
            assert two_copy(k).num_components == 2, k.name
            assert two_copy_shifted(k).num_components == 2, k.name

    def test_atlas_whitehead_double_tb_rot(self):
        for k in _all_atlas_knots():
            wd = whitehead_double(k)
            assert wd.tb == 1, k.name
            assert wd.rot == 0, k.name

    def test_atlas_twisted_2cable_tb_rot(self):
        for k in _all_atlas_knots():
            tc = twisted_2cable(k)
            assert tc.tb == 4 * k.tb + 1, k.name
            assert tc.rot == 2 * k.rot, k.name

    def test_atlas_two_copy_tb_rot(self):
        for k in _all_atlas_knots():
            assert two_copy(k).tb == 4 * k.tb, k.name
            assert two_copy(k).rot == (k.rot, k.rot), k.name

    def test_atlas_two_copy_shifted_tb_rot(self):
        for k in _all_atlas_knots():
            assert two_copy_shifted(k).tb == 0, k.name
            # maslov=[1, 0]: the first component is reversed
            assert two_copy_shifted(k).rot == (-k.rot, k.rot), k.name

    def test_atlas_two_copy_rot_zero_for_rot0_knots(self):
        for k in _all_atlas_knots():
            if k.rot == 0:
                assert two_copy(k).rot == (0, 0), k.name
                assert two_copy_shifted(k).rot == (0, 0), k.name

    def test_raises_on_link_input(self):
        lk = Leg(LINK_2, maslov=[0, 0])
        for fn in (whitehead_double, twisted_2cable, two_copy, two_copy_shifted):
            with pytest.raises(ValueError):
                fn(lk)

    # --- Ruling polynomial lower bounds (Ng) ---
    # For K with rot=0 and R = ruling_invariant():
    #   R(two_copy(K))         >= R^2 / z
    #   R(two_copy_shifted(K)) >= R^2 / z + z
    #   R(whitehead_double(K)) >= R^2 + 1
    # (">=": difference has nonneg coefficients)

    @staticmethod
    def _poly_mul(p, q):
        r = {}
        for a, ca in p.items():
            for b, cb in q.items():
                r[a+b] = r.get(a+b, 0) + ca*cb
        return r

    @staticmethod
    def _poly_geq(big, small):
        return all(big.get(k, 0) >= v for k, v in small.items())

    def test_ruling_lower_bound_two_copy(self):
        for k in _small_atlas_knots(8):
            if k.rot != 0:
                continue
            R = k.ruling_invariant()
            if not R:
                continue
            R2z = {d-1: c for d, c in self._poly_mul(R, R).items()}  # R^2/z
            assert self._poly_geq(two_copy(k).ruling_invariant(), R2z), k.name

    def test_ruling_lower_bound_two_copy_shifted(self):
        for k in _small_atlas_knots(8):
            if k.rot != 0:
                continue
            R = k.ruling_invariant()
            if not R:
                continue
            R2z = {d-1: c for d, c in self._poly_mul(R, R).items()}
            bound = dict(R2z)
            bound[1] = bound.get(1, 0) + 1  # add z
            assert self._poly_geq(two_copy_shifted(k).ruling_invariant(), bound), k.name

    def test_ruling_lower_bound_whitehead_double(self):
        for k in _small_atlas_knots(8):
            if k.rot != 0:
                continue
            R = k.ruling_invariant()
            if not R:
                continue
            bound = self._poly_mul(R, R)
            bound[0] = bound.get(0, 0) + 1  # add 1
            assert self._poly_geq(whitehead_double(k).ruling_invariant(), bound), k.name

    # --- LCH lower bound (Ng): for each Z-graded aug ε of K, split_augmentation(ε,ε)
    # has lin_hom rank >= 2x K's rank at each grade.  Tested over all rot=0 atlas
    # knots up to 8 crossings, capped at 10 augs per knot to bound runtime.

    @staticmethod
    def _lch_bound_knots():
        return [k for k in _small_atlas_knots(8) if k.rot == 0]

    def test_lch_lower_bound_two_copy(self):
        for k in self._lch_bound_knots():
            try:
                augs = k.dga().augmentations(grading_mod=0)
            except AugSearchLimitError:
                continue
            tc_dga = two_copy(k).dga()
            for eps in augs[:10]:
                s = split_augmentation(eps, eps)
                for g, rank in eps.lin_hom.items():
                    assert s.lin_hom.get(g, 0) >= 2 * rank, \
                        f'{k.name}: two_copy split lin_hom[{g}]={s.lin_hom.get(g,0)} < 2*{rank}'

    def test_lch_lower_bound_two_copy_shifted(self):
        for k in self._lch_bound_knots():
            try:
                augs = k.dga().augmentations(grading_mod=0)
            except AugSearchLimitError:
                continue
            for eps in augs[:10]:
                s = split_augmentation(eps, eps, shifted=True)
                for g, rank in eps.lin_hom.items():
                    assert s.lin_hom.get(g, 0) >= 2 * rank, \
                        f'{k.name}: two_copy_shifted split lin_hom[{g}]={s.lin_hom.get(g,0)} < 2*{rank}'

    # --- split_augmentation produces genuine augmentations of two_copy(K)

    def test_split_augmentation_graded(self):
        """split_augmentation gives a valid Z-graded aug of two_copy(K) for knots with rot=0."""
        # Each entry: (atlas name, list of (i,j) index pairs into augmentations list)
        cases = [
            # 2 augs: test all 4 pairs, including asymmetric ones
            ('mK5_2', [(0, 0), (0, 1), (1, 0), (1, 1)]),
            # 4 augs: varied pairs, not all the same
            ('mK6_1', [(0, 1), (1, 0), (2, 3), (3, 0), (1, 3)]),
            # 4 augs from a different 7-crossing knot
            ('mK7_2', [(0, 1), (1, 2), (3, 0), (2, 3)]),
            # 20 augs: sample from different parts of the list
            ('mK6_2', [(0, 1), (5, 12), (19, 3), (11, 7), (8, 0)]),
        ]
        for name, pairs in cases:
            K = Leg(ATLAS[name][0])
            augs = K.dga().augmentations(grading_mod=0)
            for i, j in pairs:
                s = split_augmentation(augs[i], augs[j])
                assert _is_valid_z2_aug(s), \
                    f'{name}: graded split_augmentation invalid for pair ({i},{j})'

    def test_split_augmentation_ungraded(self):
        """split_augmentation gives a valid ungraded aug of two_copy(K)."""
        cases = [
            # K4_1: 48 ungraded augs; sample pairs with different augs
            ('K4_1', [(0, 1), (1, 0), (5, 11), (23, 47), (47, 0)]),
            # mK5_2: 384 ungraded augs
            ('mK5_2', [(0, 1), (1, 0), (50, 200), (383, 10), (100, 250)]),
        ]
        for name, pairs in cases:
            K = Leg(ATLAS[name][0])
            augs = K.dga().augmentations(grading_mod=1)
            for i, j in pairs:
                s = split_augmentation(augs[i], augs[j])
                assert _is_valid_z2_aug(s), \
                    f'{name}: ungraded split_augmentation invalid for pair ({i},{j})'


# ---------------------------------------------------------------------------
# Section 21: Integer Smith normal form
# ---------------------------------------------------------------------------

def _mat_mul_z(a, b):
    """Plain integer matrix multiply (no modulus)."""
    n, k = len(a), len(b)
    m = len(b[0]) if b else 0
    return [[sum(a[i][t] * b[t][j] for t in range(k)) for j in range(m)] for i in range(n)]


def _int_det(mat):
    """Determinant of a square integer matrix via cofactor expansion (small matrices only,
    used only to check unimodularity of U/V in these tests)."""
    n = len(mat)
    if n == 0:
        return 1
    if n == 1:
        return mat[0][0]
    total = 0
    for j in range(n):
        if mat[0][j] == 0:
            continue
        minor = [row[:j] + row[j + 1:] for row in mat[1:]]
        sign = 1 if j % 2 == 0 else -1
        total += sign * mat[0][j] * _int_det(minor)
    return total


class TestIntegerSNF:

    def test_uav_equals_d_and_unimodular(self):
        """U*A*V = D exactly, with U, V unimodular, for a variety of shapes."""
        matrices = [
            [[2]],
            [[6, 0], [0, 4]],
            [[1, 2, 3], [4, 5, 6]],       # rectangular, wide
            [[1, 2], [3, 4], [5, 6]],     # rectangular, tall
            [[0, 0], [0, 0]],             # zero matrix
            [[2, 4, 4], [-6, 6, 12], [10, -4, -16]],
            [[-3, 7], [5, -2]],
        ]
        for A in matrices:
            D, U, V = _smith_normal_form(A)
            assert _mat_mul_z(_mat_mul_z(U, A), V) == D, f'U*A*V != D for {A}'
            assert abs(_int_det(U)) == 1, f'U not unimodular for {A}'
            assert abs(_int_det(V)) == 1, f'V not unimodular for {A}'

    def test_invariant_factors(self):
        cases = [
            ([[2]], [2]),
            ([[6, 0], [0, 4]], [2, 12]),
            ([[0, 0], [0, 0]], []),
        ]
        for A, expected in cases:
            D, _, _ = _smith_normal_form(A)
            r = min(len(D), len(D[0]))
            factors = [D[i][i] for i in range(r) if D[i][i] != 0]
            assert factors == expected, f'{A}: got {factors}, expected {expected}'

        # Rectangular full-rank case: rank 2, and the two invariant factors divide each other.
        D, _, _ = _smith_normal_form([[1, 2, 3], [4, 5, 6]])
        r = min(len(D), len(D[0]))
        factors = [D[i][i] for i in range(r) if D[i][i] != 0]
        assert len(factors) == 2
        assert factors[1] % factors[0] == 0

    def test_divisibility_chain(self):
        """Every nonzero diagonal entry divides the next, for a battery of hand-built matrices
        chosen to force the fixup step (their naive diagonalization doesn't already satisfy it)."""
        matrices = [
            [[6, 0], [0, 4]],
            [[4, 2, 0], [0, 6, 3], [8, 4, 12]],
            [[12, 8, 4], [4, 4, 8], [8, 12, 4]],
        ]
        for A in matrices:
            D, _, _ = _smith_normal_form(A)
            r = min(len(D), len(D[0]))
            diag = [D[i][i] for i in range(r)]
            nonzero = [d for d in diag if d != 0]
            for a, b in zip(nonzero, nonzero[1:]):
                assert b % a == 0, f'{A}: invariant factors {nonzero} not a divisibility chain'

    def test_int_rank_matches_snf(self):
        for A in ([[2]], [[6, 0], [0, 4]], [[0, 0], [0, 0]], [[1, 2, 3], [4, 5, 6]]):
            D, _, _ = _smith_normal_form(A)
            r = min(len(D), len(D[0]))
            expected = sum(1 for i in range(r) if D[i][i] != 0)
            assert _int_rank(A) == expected

    def test_int_rank_empty(self):
        assert _int_rank([]) == 0
        assert _int_rank([[]]) == 0

    def test_kernel_basis_spans_and_is_saturated(self):
        matrices = [
            [[1, 1, 1]],                    # rank 1, kernel rank 2
            [[2, 4, 6], [1, 2, 3]],         # rank 1 (rows proportional), kernel rank 2
            [[1, 0, 0], [0, 1, 0]],         # rank 2, kernel rank 1
            [[6, 0], [0, 4]],               # rank 2, kernel rank 0
        ]
        for A in matrices:
            ncols = len(A[0])
            K = _int_kernel_basis(A)
            for v in K:
                Av = [sum(A[i][j] * v[j] for j in range(ncols)) for i in range(len(A))]
                assert all(x == 0 for x in Av), f'{A}: kernel vector {v} not in ker(A)'
            expected_rank = ncols - _int_rank(A)
            assert len(K) == expected_rank, f'{A}: kernel rank {len(K)} != {expected_rank}'
            if K:
                # Saturation: K as an ncols x m matrix has SNF with only unit
                # diagonal entries -- no torsion in the sublattice it spans.
                K_mat = [[K[j][i] for j in range(len(K))] for i in range(ncols)]
                D, _, _ = _smith_normal_form(K_mat)
                r = min(len(D), len(D[0]))
                assert all(D[i][i] in (0, 1) for i in range(r)), \
                    f'{A}: kernel basis not saturated, D={D}'
                assert _int_rank(K_mat) == len(K)

    def test_kernel_basis_of_empty_codomain_needs_explicit_ncols(self):
        """A 0-row matrix (map into an empty codomain, e.g. bilin_hom_z_gens's
        top grading) carries no width information on its own -- ncols must be
        passed explicitly, or the kernel (which should be the full domain)
        would silently come back as an empty list instead."""
        A: list = []
        assert _int_kernel_basis(A, 3) == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        assert _int_kernel_basis(A) == []  # without ncols, can't recover width 3

    def test_solve_in_basis_round_trips(self):
        A = [[1, 0, 1, 0], [0, 1, 0, 1]]  # rank 2, kernel rank 2
        K = _int_kernel_basis(A)
        assert len(K) == 2
        # Vectors known to lie in span_Z(K) by construction (random integer combinations).
        random.seed(0)
        n = len(K[0])
        cols, coeffs = [], []
        for _ in range(6):
            c = [random.randint(-5, 5) for _ in K]
            coeffs.append(c)
            cols.append([sum(c[i] * K[i][j] for i in range(len(K))) for j in range(n)])
        xs = _int_solve_in_basis(K, cols)
        for c, x, col in zip(coeffs, xs, cols):
            rebuilt = [sum(x[i] * K[i][j] for i in range(len(K))) for j in range(n)]
            assert rebuilt == col, f'solve_in_basis did not round-trip for coeffs {c}'

    def test_snf_timing_sanity(self):
        """Sanity check at a scale reflecting the actual workload: bilin_hom_z's
        inputs are hand-supplied Z-augmentations (finding them automatically is
        out of scope), so real _bilin_diff_mat_z matrices are expected to be
        modest and sparse with small entries -- not large dense ones.
        _clear_column/_clear_row's multi-way reduction tames coefficient
        blowup in practice (see their docstrings) but isn't a proven bound,
        so this test is deliberately scaled to the realistic case, not an
        adversarial one."""
        random.seed(1)
        size = 20
        A = [[random.choice([0, 0, 0, 0, 0, 1, -1, 2]) for _ in range(size)] for _ in range(size)]
        start = time.time()
        _smith_normal_form(A)
        elapsed = time.time() - start
        assert elapsed < 5, f'SNF on a {size}x{size} sparse matrix took {elapsed:.1f}s'


# ---------------------------------------------------------------------------
# Section 22: Z-valued augmentation validation
# ---------------------------------------------------------------------------

def _lambda_only_z_dga():
    """Hand-built abstract DGA over Z[λ]: a1 grade0 (unused, ∂=0), a2 grade1
    with ∂(a2) = λ - λ^{-1}. Has no pure-λ *constant* term, so ε(a1)=0 with
    either λ=1 or λ=-1 both satisfy ε∘∂=0."""
    diff = [{}, {(('lambda', 0, 1),): 1, (('lambda', 0, -1),): -1}]
    return DGA.abstract(gradings=[0, 1], differential=diff, ring=GroundRing.ZLAMBDA,
                         rot=0, num_components=1)


def _nonzero_int_z_dga():
    """Hand-built abstract DGA over Z[λ]: a1, a2 grade0 (∂=0), a3 grade1 with
    ∂(a3) = a1 - 2*a2 - 3, a4 grade1 with ∂(a4) = 0 (always satisfied, used to
    isolate the "nonzero on a non-grade-0 generator" check from the "equation
    fails" check -- both would otherwise report generator 3)."""
    diff = [{}, {}, {(1,): 1, (2,): -2, (): -3}, {}]
    return DGA.abstract(gradings=[0, 0, 1, 1], differential=diff, ring=GroundRing.ZLAMBDA,
                         rot=0, num_components=1)


class TestZAugmentationValidation:

    def test_eval_letter_z_chord(self):
        assert _eval_letter_z(5, {5: 7, 6: -3}) == 7
        assert _eval_letter_z(6, {5: 7, 6: -3}) == -3
        assert _eval_letter_z(9, {5: 7}) == 0  # missing chord defaults to 0

    def test_eval_letter_z_lambda_positive_and_negative_exponents(self):
        data = {('lambda', 0): -1}
        assert _eval_letter_z(('lambda', 0, 1), data) == -1
        assert _eval_letter_z(('lambda', 0, -1), data) == -1   # (-1)**-1 == -1, exactly (not -1.0)
        assert _eval_letter_z(('lambda', 0, 2), data) == 1
        assert _eval_letter_z(('lambda', 0, -3), data) == -1
        data1 = {('lambda', 0): 1}
        assert _eval_letter_z(('lambda', 0, -5), data1) == 1
        # Results must be exact ints, never floats (the bug _eval_letter(..., None) has).
        assert isinstance(_eval_letter_z(('lambda', 0, -1), data), int)

    def test_lambda_only_dga_valid_for_either_sign(self):
        dga = _lambda_only_z_dga()
        assert _is_z_augmentation(dga, {('lambda', 0): -1}, 0) is None
        assert _is_z_augmentation(dga, {('lambda', 0): 1}, 0) is None

    def test_lambda_not_a_unit_reported_first(self):
        dga = _lambda_only_z_dga()
        assert _is_z_augmentation(dga, {('lambda', 0): 2}, 0) == ('lambda', 0)
        assert _is_z_augmentation(dga, {}, 0) == ('lambda', 0)  # missing lambda key

    def test_nonzero_integer_augmentation_valid(self):
        dga = _nonzero_int_z_dga()
        data = {1: 5, 2: 1, ('lambda', 0): -1}
        assert _is_z_augmentation(dga, data, 0) is None

    def test_equation_failure_reports_failing_generator(self):
        dga = _nonzero_int_z_dga()
        data = {1: 0, 2: 0, ('lambda', 0): -1}  # 1*0 - 2*0 - 3 = -3 != 0
        assert _is_z_augmentation(dga, data, 0) == 3

    def test_nonzero_on_non_grade0_generator_reported(self):
        dga = _nonzero_int_z_dga()
        data = {1: 5, 2: 1, 4: 7, ('lambda', 0): -1}  # a4 is grade 1, not grade 0
        assert _is_z_augmentation(dga, data, 0) == 4

    def test_another_valid_solution_of_the_same_equation(self):
        dga = _nonzero_int_z_dga()
        data = {1: 3, 2: 0, ('lambda', 0): 1}  # 1*3 - 2*0 - 3 = 0
        assert _is_z_augmentation(dga, data, 0) is None


# ---------------------------------------------------------------------------
# Section 23: DGA.bilin_hom_z
# ---------------------------------------------------------------------------

def _torsion_z_dga(ring):
    """Hand-built DGA over `ring` (ZLAMBDA or Zn(p)): gens 1,2 grade0 (∂=0),
    gen3 grade1 with ∂(gen3) = 3*gen1, gen4 grade2 with ∂(gen4) = 0.
    d^2=0 trivially (gen1, gen2, and hence 3*gen1, all have zero differential).

    Over Z, the all-zero augmentation (eps=0, lambda=-1) is valid (gen3's
    equation is 3*eps(1) = 0), and its bilinearized (= linearized, diagonal)
    homology is {0: (1, [3]), 2: (1, [])} -- Z ⊕ Z/3 at grading 0 (mat_in at
    grade 0 is [[3],[0]], an explicit [[3]]-type block), Z at grading 2,
    grading 1 trivial (dim 1 - rank(mat_out)=1 - rank(mat_in)=0 = 0)."""
    diff = [{}, {}, {(1,): 3}, {}]
    return DGA.abstract(gradings=[0, 0, 1, 2], differential=diff, ring=ring,
                         rot=0, num_components=1)


def _ref_bilin_diff_full_z(dga, aug0, aug1):
    """Reference (independent of _bilin_diff_mat_z) full n x n bilinearized
    differential matrix over Z, built directly from dga.differential --
    the Z analogue of test_legendrian.py's _ref_bilin_diff_full."""
    n = len(dga.gradings)
    d = dga.differential
    e0, e1 = aug0.data, aug1.data

    def ev(letter, aug):
        if isinstance(letter, int):
            return aug.get(letter, 0)
        _, c, k = letter
        return aug[('lambda', c)] ** (k % 2)

    mat = [[0] * n for _ in range(n)]
    for col in range(n):
        for word, coeff in d[col].items():
            for pos, a in enumerate(word):
                if not isinstance(a, int):
                    continue
                prod = coeff
                for li, letter in enumerate(word):
                    if li < pos:
                        prod *= ev(letter, e0)
                    elif li > pos:
                        prod *= ev(letter, e1)
                mat[a - 1][col] += prod
    return mat


def _rich_z_dga(ring):
    """Hand-built DGA over `ring` with a richer differential than _torsion_z_dga,
    one that actually exercises λ-letter evaluation and the bilinearized
    prefix/suffix split (both invisible to _torsion_z_dga's single-chord ∂):
    gens 1,2,3 grade0 (∂=0), gen4 grade1 with
    ∂(gen4) = gen1·gen2·gen3 + t⁻¹·gen1 -- a three-chord product AND a
    negative-exponent basepoint letter. d²=0 since gens 1-3 have ∂=0.

    e0={2:1,3:1,λ:−1} and e1={2:1,3:1,λ:1} (both with ε(gen1)=0) are valid over
    `ring` for any λ, and the ordered pair's bilinearized differential is
    order-sensitive: d_{e0,e1}(gen4)=0 but d_{e1,e0}(gen4)=2·gen1."""
    diff = [{}, {}, {}, {(1, 2, 3): 1, (('lambda', 0, -1), 1): 1}]
    return DGA.abstract(gradings=[0, 0, 0, 1], differential=diff, ring=ring,
                        rot=0, num_components=1)


class TestBilinHomZ:

    def test_d_squared_zero(self):
        """Direct d^2=0 sanity check over Z (Z-analogue of
        TestBilinHom.test_d_squared_zero_knots), for the torsion example and
        for a couple of hand-built ordered augmentation pairs."""
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        aug1 = Augmentation({('lambda', 0): 1}, dga, 0)
        for e0, e1 in ((aug0, aug0), (aug0, aug1), (aug1, aug0)):
            mat = _ref_bilin_diff_full_z(dga, e0, e1)
            mat2 = _mat_mul_z(mat, mat)
            assert all(x == 0 for row in mat2 for x in row), \
                f"d^2 != 0 for pair ({e0.data}, {e1.data})"

    def test_bilin_diff_mat_z_matches_reference(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        allg = list(range(1, len(dga.gradings) + 1))
        prod_mat = _bilin_diff_mat_z(allg, allg, dga.differential, aug0.data, aug0.data)
        ref_mat = _ref_bilin_diff_full_z(dga, aug0, aug0)
        assert prod_mat == ref_mat

    def test_free_rank_and_torsion_structure(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        result = dga.bilin_hom_z(aug0)
        assert result == {0: (1, [3]), 2: (1, [])}

    def test_as_str(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        assert dga.bilin_hom_z(aug0, as_str=True) == {0: "Z + Z/3", 2: "Z"}

    def test_diagonal_default_matches_explicit_aug1(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        assert dga.bilin_hom_z(aug0) == dga.bilin_hom_z(aug0, aug0)

    def test_uct_cross_check_against_lin_hom_zp(self):
        """Universal Coefficients cross-check: dim_{Z/p} H_j == free_rank_j +
        #{d in T_j: p|d} + #{d in T_{j-1}: p|d}, comparing bilin_hom_z's Z
        structure against the already-tested lin_hom over several primes."""
        z_dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug_z = Augmentation({('lambda', 0): -1}, z_dga, 0)
        z_hom = z_dga.bilin_hom_z(aug_z)
        free = {g: fr for g, (fr, _) in z_hom.items()}
        torsion = {g: t for g, (_, t) in z_hom.items()}
        gradings = set(z_dga.gradings)

        for p in (2, 3, 5, 7, 11):
            p_dga = _torsion_z_dga(GroundRing.Zn(p))
            aug_p = Augmentation({('lambda', 0): p - 1}, p_dga, 0)
            lhz = p_dga.lin_hom(aug_p)
            for g in gradings:
                lhs = lhz.get(g, 0)
                rhs = (free.get(g, 0)
                       + sum(1 for d in torsion.get(g, []) if d % p == 0)
                       + sum(1 for d in torsion.get(g - 1, []) if d % p == 0))
                assert lhs == rhs, f"p={p}, grading={g}: lin_hom={lhs} != UCT prediction={rhs}"

    def test_rejects_non_zlambda_ring(self):
        p_dga = _torsion_z_dga(GroundRing.Zn(3))
        aug = Augmentation({('lambda', 0): 2}, p_dga, 0)
        with pytest.raises(NotImplementedError):
            p_dga.bilin_hom_z(aug)

    def test_rejects_wrong_dga(self):
        dga1 = _torsion_z_dga(GroundRing.ZLAMBDA)
        dga2 = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug1 = Augmentation({('lambda', 0): -1}, dga1, 0)
        aug2 = Augmentation({('lambda', 0): -1}, dga2, 0)
        with pytest.raises(ValueError):
            dga1.bilin_hom_z(aug1, aug2)

    def test_rejects_grading_mod_mismatch(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug = Augmentation({('lambda', 0): -1}, dga, grading_mod=1)
        with pytest.raises(ValueError):
            dga.bilin_hom_z(aug, grading_mod=0)

    def test_rejects_lambda_not_a_unit(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug = Augmentation({('lambda', 0): 2}, dga, 0)
        with pytest.raises(ValueError, match='not a Z-valued augmentation'):
            dga.bilin_hom_z(aug)

    def test_rejects_failed_equation(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug = Augmentation({1: 1, ('lambda', 0): -1}, dga, 0)  # 3*1 = 3 != 0
        with pytest.raises(ValueError, match='not a Z-valued augmentation'):
            dga.bilin_hom_z(aug)

    def test_names_which_augmentation_failed(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        good = Augmentation({('lambda', 0): -1}, dga, 0)
        bad = Augmentation({('lambda', 0): 2}, dga, 0)
        with pytest.raises(ValueError, match='aug1'):
            dga.bilin_hom_z(good, bad)

    # --- richer differential (λ letter + product): _torsion_z_dga's single-chord
    # ∂ never evaluates a λ letter (the code path the pow-float fix targets) nor
    # exercises the bilinearized prefix/suffix split, so these cover both. ---

    def test_rich_diff_matches_reference_with_lambda(self):
        """_bilin_diff_mat_z on a differential with a negative-exponent λ letter
        and a multi-chord product matches the independent reference, with exact
        integer entries -- exercising _eval_letter_z's λ branch (pow float-bug
        path) and the aug0-left/aug1-right split that a single-chord ∂ cannot."""
        dga = _rich_z_dga(GroundRing.ZLAMBDA)
        e0 = Augmentation({2: 1, 3: 1, ('lambda', 0): -1}, dga, 0)
        e1 = Augmentation({2: 1, 3: 1, ('lambda', 0): 1}, dga, 0)
        allg = list(range(1, len(dga.gradings) + 1))
        for x, y in ((e0, e0), (e0, e1), (e1, e0)):
            prod = _bilin_diff_mat_z(allg, allg, dga.differential, x.data, y.data)
            assert prod == _ref_bilin_diff_full_z(dga, x, y)
            assert all(isinstance(v, int) for row in prod for v in row)  # not float

    def test_rich_diff_d_squared_zero(self):
        dga = _rich_z_dga(GroundRing.ZLAMBDA)
        e0 = Augmentation({2: 1, 3: 1, ('lambda', 0): -1}, dga, 0)
        e1 = Augmentation({2: 1, 3: 1, ('lambda', 0): 1}, dga, 0)
        for x, y in ((e0, e0), (e0, e1), (e1, e0)):
            mat = _ref_bilin_diff_full_z(dga, x, y)
            assert all(v == 0 for row in _mat_mul_z(mat, mat) for v in row)

    def test_bilinearized_split_is_order_sensitive(self):
        """With a genuine product in ∂, swapping (aug0, aug1) changes the
        homology -- the defining behaviour of *bi*linearized homology, invisible
        to _torsion_z_dga's single-chord ∂ (there aug0/aug1 never both act)."""
        dga = _rich_z_dga(GroundRing.ZLAMBDA)
        e0 = Augmentation({2: 1, 3: 1, ('lambda', 0): -1}, dga, 0)
        e1 = Augmentation({2: 1, 3: 1, ('lambda', 0): 1}, dga, 0)
        assert dga.bilin_hom_z(e0, e1) == {0: (3, []), 1: (1, [])}
        assert dga.bilin_hom_z(e1, e0) == {0: (2, [2])}   # Z² ⊕ Z/2, from d(gen4)=2·gen1

    def test_rich_diff_uct_cross_check(self):
        """UCT cross-check on the richer DGA: its Z structure (Z/2 torsion, from a
        λ/product ∂) agrees with lin_hom over Z/p, validating _eval_letter_z and
        the split against the independent mod-p path. p=2 excluded (Zn(2)≡Z2)."""
        z_dga = _rich_z_dga(GroundRing.ZLAMBDA)
        e0 = Augmentation({2: 1, 3: 1, ('lambda', 0): -1}, z_dga, 0)
        e1 = Augmentation({2: 1, 3: 1, ('lambda', 0): 1}, z_dga, 0)
        z_hom = z_dga.bilin_hom_z(e1, e0)
        free = {g: fr for g, (fr, _) in z_hom.items()}
        torsion = {g: t for g, (_, t) in z_hom.items()}
        for p in (3, 5, 7, 11):
            p_dga = _rich_z_dga(GroundRing.Zn(p))
            a0 = Augmentation({2: 1, 3: 1, ('lambda', 0): p - 1}, p_dga, 0)
            a1 = Augmentation({2: 1, 3: 1, ('lambda', 0): 1}, p_dga, 0)
            lh = p_dga.lin_hom(a1, a0)   # same order as z_hom = bilin_hom_z(e1, e0)
            for g in set(z_dga.gradings):
                rhs = (free.get(g, 0)
                       + sum(1 for d in torsion.get(g, []) if d % p == 0)
                       + sum(1 for d in torsion.get(g - 1, []) if d % p == 0))
                assert lh.get(g, 0) == rhs, f'p={p}, grading={g}'


# ---------------------------------------------------------------------------
# Section 24: DGA.bilin_hom_z_gens
# ---------------------------------------------------------------------------

def _is_in_z_image(mat, v):
    """True iff v is an integer linear combination of mat's columns (i.e.
    v in im(mat) over Z, not just over Q -- rank equality alone isn't enough,
    e.g. mat=[[2]], v=[1] have equal rank but no integer solution)."""
    D, U, _ = _smith_normal_form(mat)
    nrows = len(mat)
    r = min(nrows, len(mat[0]) if mat else 0)
    w = [sum(U[i][t] * v[t] for t in range(nrows)) for i in range(nrows)]
    for i in range(nrows):
        d = D[i][i] if i < r else 0
        if d != 0:
            if w[i] % d != 0:
                return False
        elif w[i] != 0:
            return False
    return True


def _ref_z_augmentations(dga, lo, hi, grading_mod=0):
    """Independent brute-force reference for DGA.z_augmentations: try every
    integer assignment to grade-0 generators in [lo, hi] directly (no CRT),
    keep the ones _is_z_augmentation accepts. Only for small dga/range in
    tests -- the whole point of the CRT-based production code is to avoid
    this blowing up."""
    sysm = dga._augmentation_system(dga.differential, grading_mod, 2, None)
    grade0_gens = sysm.grade0_gens
    result = []
    for vals in product(range(lo, hi + 1), repeat=len(grade0_gens)):
        data = {g: v for g, v in zip(grade0_gens, vals) if v != 0}
        data[('lambda', 0)] = -1
        if _is_z_augmentation(dga, data, grading_mod) is None:
            result.append(dict(data))
    return result


def _z_aug_canon(data):
    """Sparse canonical form (drop zero-valued generators) -- z_augmentations'
    production output (via pullback_augmentation) includes every grade-0
    generator explicitly, including zeros, while _ref_z_augmentations omits
    them; compare on the same footing."""
    return tuple(sorted(
        ((k, v) for k, v in data.items() if isinstance(k, tuple) or v != 0),
        key=lambda kv: str(kv[0]),
    ))


class TestZAugmentations:

    def test_hand_built_free_generator_exact_count(self):
        """gen1,gen2 grade0, gen3 grade1 with d(gen3) = 3*gen1: gen1 is
        forced to 0 (3x=0 over Z => x=0), gen2 is unconstrained, so every
        value in [lo,hi] gives a distinct augmentation -- exactly hi-lo+1 of
        them (lambda forced to -1, the sole knot-default choice)."""
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        lo, hi = -4, 3
        augs = dga.z_augmentations(lo, hi)
        assert len(augs) == hi - lo + 1
        seen = sorted(a.data.get(2, 0) for a in augs)
        assert seen == list(range(lo, hi + 1))
        assert all(a.data.get(1, 0) == 0 and a.data[('lambda', 0)] == -1 for a in augs)

    def test_matches_brute_force_reference(self):
        """d(gen3) = gen1 - gen2 forces eps(gen1) == eps(gen2); compare the
        full result set against an independent brute-force search over the
        same range (no CRT), which is both a correctness and a completeness
        check (misses candidates just as much as wrong ones would fail this)."""
        diff = [{}, {}, {(1,): 1, (2,): -1}]
        dga = DGA.abstract(gradings=[0, 0, 1], differential=diff,
                            ring=GroundRing.ZLAMBDA, rot=0, num_components=1)
        lo, hi = -5, 4
        prod = {_z_aug_canon(a.data) for a in dga.z_augmentations(lo, hi)}
        ref = {_z_aug_canon(d) for d in _ref_z_augmentations(dga, lo, hi)}
        assert prod == ref
        assert len(prod) == hi - lo + 1  # one per diagonal value eps(gen1)=eps(gen2)

    def test_matches_simplified_pullback_semantics(self):
        """z_augmentations' actual contract: exactly the pullbacks of the
        *simplified* DGA's range-bounded Z-augmentations. On a knot where
        simplify() cancels a free degree-0 generator this is a PROPER SUBSET of
        self's own Z-augmentations -- the docstring's "not every Z-augmentation
        of self" caveat. mK3_1 is such a knot (simplify drops a grade-0
        generator). Guards against a regression to a false "complete for self"
        claim in either direction: == pins the contract, < pins the caveat."""
        dga = Leg('mK3_1').dga('Zlambda')
        lo, hi = -1, 1
        s = dga.simplify()
        prod = {_z_aug_canon(a.data) for a in dga.z_augmentations(lo, hi)}
        # Reference: brute-force the simplified DGA's range-bounded Z-augs,
        # pull each back -- exactly what z_augmentations claims to compute.
        ref = {_z_aug_canon(s.pullback_augmentation(Augmentation(dict(d), s, 0)).data)
               for d in _ref_z_augmentations(s, lo, hi)}
        assert prod == ref
        # This case is genuinely the subset one: self has strictly more.
        ref_self = {_z_aug_canon(d) for d in _ref_z_augmentations(dga, lo, hi)}
        assert prod < ref_self

    def test_pullback_augmentations_valid_on_source(self):
        """Returned augmentations are pulled back to self (not the internal
        simplify()'d DGA), and must independently validate against self's
        own (unsimplified) differential."""
        leg = Leg(FIG_EIGHT)
        dga = leg.dga('Zlambda')
        augs = dga.z_augmentations(-3, 3)
        assert augs  # sanity: this diagram has at least one
        for a in augs:
            assert a.dga is dga
            assert _is_z_augmentation(dga, a.data, 0) is None

    def test_mk8_21_has_torsion_and_torsion_free_augmentations(self):
        """Literature-motivated smoke test (mK8_21, cf. [LN25]):
        genuine Z-augmentations exist whose bilinearized homology has torsion,
        and others whose homology is torsion-free -- torsion is
        augmentation-dependent, not just a diagram artifact."""
        dga = Leg('mK8_21').dga('Zlambda')
        augs = dga.z_augmentations(-2, 2)
        has_torsion = [a for a in augs if any(t for _, t in dga.bilin_hom_z(a).values())]
        torsion_free = [a for a in augs if not any(t for _, t in dga.bilin_hom_z(a).values())]
        assert has_torsion and torsion_free

    def test_rejects_non_zlambda_ring(self):
        dga = _torsion_z_dga(GroundRing.Zn(3))
        with pytest.raises(ValueError, match='GroundRing.ZLAMBDA'):
            dga.z_augmentations(-2, 2)

    def test_rejects_links(self):
        dga = Leg(LINK_2, maslov=[0, 0]).dga('Zlambda')
        with pytest.raises(NotImplementedError, match='knots'):
            dga.z_augmentations(-2, 2)

    def test_rejects_lo_greater_than_hi(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        with pytest.raises(ValueError, match='lo'):
            dga.z_augmentations(3, -3)

    def test_search_limit_raises(self):
        dga = Leg('mK8_21').dga('Zlambda')
        with pytest.raises(AugSearchLimitError):
            dga.z_augmentations(-15, 14, max_search=10)


class TestBilinHomZGens:

    def test_exact_structure(self):
        """Manually-traced expected output for _torsion_z_dga's diagonal
        all-zero augmentation: gen1 has order 3 (from ∂(gen3)=3*gen1), gen2
        is a free generator (never appears in any differential), gen4 is a
        free generator at grading 2."""
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        gens = dga.bilin_hom_z_gens(aug0)
        assert gens == {0: [(3, [(1, 1)]), (inf, [(2, 1)])], 2: [(inf, [(4, 1)])]}

    def test_reps_are_cycles(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        gr = dga.gradings
        gens = dga.bilin_hom_z_gens(aug0)
        for j, entries in gens.items():
            domain = [i + 1 for i, g in enumerate(gr) if g == j]
            rng = [i + 1 for i, g in enumerate(gr) if g == j - 1]
            mat_out = _bilin_diff_mat_z(domain, rng, dga.differential, aug0.data, aug0.data)
            for order, rep in entries:
                v = [0] * len(domain)
                for gen, coeff in rep:
                    v[domain.index(gen)] = coeff
                image = [sum(mat_out[r][c] * v[c] for c in range(len(domain)))
                         for r in range(len(rng))]
                assert all(x == 0 for x in image), f"grading {j}: {rep} is not a cycle"

    def test_torsion_order_is_exact(self):
        """A torsion rep of claimed order d has d*rep in im(mat_in), and no
        proper divisor of d does -- i.e. d is the true order, not just some
        multiple of it."""
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        gr = dga.gradings
        gens = dga.bilin_hom_z_gens(aug0)
        for j, entries in gens.items():
            domain = [i + 1 for i, g in enumerate(gr) if g == j]
            rng_in = [i + 1 for i, g in enumerate(gr) if g == j + 1]
            mat_in = _bilin_diff_mat_z(rng_in, domain, dga.differential, aug0.data, aug0.data)
            for order, rep in entries:
                if order == inf:
                    continue
                v = [0] * len(domain)
                for gen, coeff in rep:
                    v[domain.index(gen)] = coeff
                dv = [order * x for x in v]
                assert _is_in_z_image(mat_in, dv), \
                    f"grading {j}: order {order} claimed but {order}*rep not in im(mat_in)"
                for d in range(1, order):
                    if order % d:
                        continue
                    dv2 = [d * x for x in v]
                    assert not _is_in_z_image(mat_in, dv2), \
                        f"grading {j}: {d} < claimed order {order} but {d}*rep already in im(mat_in)"

    def test_free_reps_have_no_small_torsion(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        gr = dga.gradings
        gens = dga.bilin_hom_z_gens(aug0)
        for j, entries in gens.items():
            domain = [i + 1 for i, g in enumerate(gr) if g == j]
            rng_in = [i + 1 for i, g in enumerate(gr) if g == j + 1]
            mat_in = _bilin_diff_mat_z(rng_in, domain, dga.differential, aug0.data, aug0.data)
            for order, rep in entries:
                if order != inf:
                    continue
                v = [0] * len(domain)
                for gen, coeff in rep:
                    v[domain.index(gen)] = coeff
                for k in range(1, 6):
                    kv = [k * x for x in v]
                    assert not _is_in_z_image(mat_in, kv), \
                        f"grading {j}: claimed-free rep has {k}*rep in im(mat_in)"

    def test_multiset_matches_bilin_hom_z_structure(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        structure = dga.bilin_hom_z(aug0)
        gens = dga.bilin_hom_z_gens(aug0)
        gradings = set(structure) | set(gens)
        for j in gradings:
            free_rank, torsion = structure.get(j, (0, []))
            entries = gens.get(j, [])
            free_count = sum(1 for order, _ in entries if order == inf)
            torsion_orders = sorted(order for order, _ in entries if order != inf)
            assert free_count == free_rank, f"grading {j}: free count {free_count} != {free_rank}"
            assert torsion_orders == sorted(torsion), \
                f"grading {j}: torsion orders {torsion_orders} != {sorted(torsion)}"

    def test_gradings_with_no_generators_omitted(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        gens = dga.bilin_hom_z_gens(aug0)
        assert 1 not in gens  # grading 1 is trivial homology for this example

    def test_rejects_same_as_bilin_hom_z(self):
        p_dga = _torsion_z_dga(GroundRing.Zn(3))
        aug = Augmentation({('lambda', 0): 2}, p_dga, 0)
        with pytest.raises(NotImplementedError):
            p_dga.bilin_hom_z_gens(aug)


# ---------------------------------------------------------------------------
# Section 25: Augmentation.bilin_hom_z / bilin_hom_z_gens
# ---------------------------------------------------------------------------

class TestAugmentationBilinHomZWrappers:

    def test_bilin_hom_z_diagonal_matches_dga_method(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        assert aug0.bilin_hom_z() == dga.bilin_hom_z(aug0)

    def test_bilin_hom_z_pair_matches_dga_method(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        aug1 = Augmentation({('lambda', 0): 1}, dga, 0)
        assert aug0.bilin_hom_z(aug1) == dga.bilin_hom_z(aug0, aug1)

    def test_bilin_hom_z_gens_diagonal_matches_dga_method(self):
        dga = _torsion_z_dga(GroundRing.ZLAMBDA)
        aug0 = Augmentation({('lambda', 0): -1}, dga, 0)
        assert aug0.bilin_hom_z_gens() == dga.bilin_hom_z_gens(aug0)


# ---------------------------------------------------------------------------
# Section 26: Torsion examples from the literature ([LN25])
# ---------------------------------------------------------------------------
#
# The first known examples of torsion in linearized Legendrian contact
# homology, transcribed directly from the differentials in [LN25].
#
# All words below are written exactly as in the paper (left to right), which
# is also DGA.differential's word order.

def _m8_21_dga():
    """Lambda_0, [LN25] Section 3.2 ("Torsion for m(8_21)"): 11 generators
    a1..a11, basepoint at the cusp a8. Augmentations eps_n(a1..a6,t) =
    (n,-1,1,0,0,1,-1) for n in Z; the paper computes LCH^{eps_n}(Lambda_0) in
    closed form (see test_m8_21_matches_paper)."""
    gradings = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, -1]           # a1..a11
    diff = [
        {}, {(4, 11): 1}, {}, {}, {(11, 1): -1}, {}, {(1, 4): -1},
        {(('lambda', 0, 1),): 1, (1,): 1, (3,): 1, (1, 2, 3): 1, (7, 11, 3): 1},
        {(): 1, (1, 6): -1, (3, 2, 1, 6): -1, (3, 4): -1, (3, 6): -1, (3, 4, 5, 6): -1},
        {(): 1, (4,): -1, (6,): -1, (6, 5, 4): -1, (6, 11, 7): -1},
        {},
    ]
    return DGA.abstract(gradings=gradings, differential=diff, ring=GroundRing.ZLAMBDA,
                         rot=0, num_components=1)


def _m8_21_aug(dga, n):
    return Augmentation({1: n, 2: -1, 3: 1, 4: 0, 5: 0, 6: 1, ('lambda', 0): -1}, dga, 0)


def _m9_45_dga():
    """Lambda_1 (the k=1 case of the Lambda_k family, "the second m(9_45) knot
    in the Legendrian knot atlas"), [LN25] Section 3.3: 13 generators
    a1..a13, basepoint at a8. Augmentations eps_n(a1,a2,a3,t) = (n,-1,1,-1),
    eps_n(a10)=eps_n(a11)=1; the paper computes LCH^{eps_n}(Lambda_1) in
    closed form (see test_m9_45_matches_paper)."""
    gradings = [0, 0, 0, 1, 2, -2, -1, 1, 1, 0, 0, 1, 1]      # a1..a13 (k=1)
    diff = [
        {}, {(4, 6): 1}, {}, {}, {(1, 4): -1}, {}, {(6, 1): 1},
        {(('lambda', 0, 1),): 1, (1,): 1, (3,): 1, (1, 2, 3): 1, (5, 6, 3): 1},
        {(): 1, (1, 10): -1, (3, 10): -1, (3, 2, 1, 10): -1, (3, 4, 7, 10): -1},
        {}, {},
        {(): 1, (10, 11): -1},
        {(): 1, (11,): -1, (11, 6, 5): -1, (11, 7, 4): -1},
    ]
    return DGA.abstract(gradings=gradings, differential=diff, ring=GroundRing.ZLAMBDA,
                         rot=0, num_components=1)


def _m9_45_aug(dga, n):
    return Augmentation({1: n, 2: -1, 3: 1, 10: 1, 11: 1, ('lambda', 0): -1}, dga, 0)


class TestTorsionLiteratureExamples:

    def test_m8_21_d_squared(self):
        assert _m8_21_dga().check_d_squared()

    def test_m9_45_d_squared(self):
        assert _m9_45_dga().check_d_squared()

    def test_m8_21_matches_paper(self):
        """LCH^{eps_n}_*(Lambda_0) = Z at *=1, Z^2+Z/n at *=0, Z/n at *=-1."""
        dga = _m8_21_dga()
        for n in (2, 3, 4, 5, 6, -3):
            eps = _m8_21_aug(dga, n)
            m = abs(n)
            assert dga.bilin_hom_z(eps) == {-1: (0, [m]), 0: (2, [m]), 1: (1, [])}

    def test_m8_21_no_torsion_at_n_equals_1(self):
        """At n=+-1 the Z/n summands are trivial and omitted."""
        dga = _m8_21_dga()
        for n in (1, -1):
            eps = _m8_21_aug(dga, n)
            assert dga.bilin_hom_z(eps) == {0: (2, []), 1: (1, [])}

    def test_m9_45_matches_paper(self):
        """LCH^{eps_n}_*(Lambda_1) = Z+Z/n at *=1, Z^2 at *=0, Z/n at *=-2."""
        dga = _m9_45_dga()
        for n in (2, 3, 4, 5, 6, -3):
            eps = _m9_45_aug(dga, n)
            m = abs(n)
            assert dga.bilin_hom_z(eps) == {-2: (0, [m]), 0: (2, []), 1: (1, [m])}

    def test_m9_45_no_torsion_at_n_equals_1(self):
        dga = _m9_45_dga()
        for n in (1, -1):
            eps = _m9_45_aug(dga, n)
            assert dga.bilin_hom_z(eps) == {0: (2, []), 1: (1, [])}

    def test_m8_21_gens_torsion_order_is_exact(self):
        """Cross-check bilin_hom_z_gens against bilin_hom_z's structure for one
        genuinely torsioned case, reusing _is_in_z_image from TestBilinHomZGens."""
        dga = _m8_21_dga()
        eps = _m8_21_aug(dga, 6)
        structure = dga.bilin_hom_z(eps)
        gens = dga.bilin_hom_z_gens(eps)
        gr = dga.gradings
        for j, entries in gens.items():
            domain = [i + 1 for i, g in enumerate(gr) if g == j]
            rng_in = [i + 1 for i, g in enumerate(gr) if g == j + 1]
            mat_in = _bilin_diff_mat_z(rng_in, domain, dga.differential, eps.data, eps.data)
            free_rank, torsion = structure[j]
            free_count = sum(1 for order, _ in entries if order == inf)
            torsion_orders = sorted(order for order, _ in entries if order != inf)
            assert free_count == free_rank
            assert torsion_orders == sorted(torsion)
            for order, rep in entries:
                if order == inf:
                    continue
                v = [0] * len(domain)
                for gen, coeff in rep:
                    v[domain.index(gen)] = coeff
                dv = [order * x for x in v]
                assert _is_in_z_image(mat_in, dv)


# ============================================================
# Section: December 2026 review fixes (input validation, Z/2 pullback)
# ============================================================

class TestInputValidation:
    @pytest.mark.parametrize('braid', [[0], [-1], [2, 0, 2], [1.5], [2.0, 2, 2], [True]])
    def test_bad_braid_entries_rejected(self, braid):
        with pytest.raises(ValueError, match='positive ints'):
            Leg(braid)

    def test_empty_braid_still_allowed(self):
        k = Leg([])
        assert (k.tb, k.rot) == (-1, 0)

    @pytest.mark.parametrize('make', [
        lambda: GroundRing.Zn(1), lambda: GroundRing.Zn(0), lambda: GroundRing.Zn(-3),
        lambda: GroundRing('Z0'), lambda: GroundRing('Z1'), lambda: GroundRing(1),
    ])
    def test_bad_moduli_rejected(self, make):
        with pytest.raises(ValueError):
            make()

    def test_good_rings_unchanged(self):
        assert GroundRing.Zn(2) == GroundRing.Z2 == GroundRing('Z2')
        assert GroundRing('Zlambda') == GroundRing.ZLAMBDA
        assert GroundRing('Z4').modulus == 4

    @pytest.mark.parametrize('call', [
        lambda k: k.rulings(grading_mod=-2),
        lambda k: k.ruling_invariant(grading_mod=-1),
        lambda k: k.dga().augmentations(grading_mod=-2),
        lambda k: k.dga().one_aug(grading_mod=-2),
    ])
    def test_negative_grading_mod_rejected(self, call):
        with pytest.raises(ValueError, match='non-negative'):
            call(Leg('mK3_1'))

    def test_repr_does_not_trust_name(self):
        assert repr(Leg([1, 1, 1], name='mK3_1')) == 'Leg([1, 1, 1])'
        assert repr(Leg('mK3_1')) == "Leg('mK3_1')"
        assert repr(Leg(ATLAS['mK5_2'][1], name='mK5_2.1')) == "Leg('mK5_2.1')"


class TestPullbackBasepointLetters:
    """pullback_augmentation must evaluate basepoint letters inside the recorded
    projection (to 1 over Z/2), not drop the words containing them.  Geometric
    DGAs never put a basepoint letter there; an abstract DGA can:
    y, w in degree 0; x, z in degree 1; d(x) = λ·y + w, d(z) = 1 + w.
    The unique augmentation sends y and w to the unit forced by λ."""

    @staticmethod
    def _dga(ring):
        lam = ('lambda', 0, 1)
        diff = [{}, {}, {(lam, 1): 1, (2,): 1}, {(): 1, (2,): 1}]
        return DGA.abstract(gradings=[0, 0, 1, 1], differential=diff, ring=ring,
                            rot=0, num_components=1)

    @pytest.mark.parametrize('ring', [GroundRing.Z2, GroundRing.Zn(3), GroundRing.Zn(5)])
    def test_pullback_is_an_augmentation(self, ring):
        d = self._dga(ring)
        s = d.simplify()
        assert any(isinstance(l, tuple) for poly in s._simplify_proj.values()
                   for w in poly for l in w)   # the case under test actually arises
        expected = [a.data for a in d.augmentations()]
        assert len(expected) == 1
        assert [s.pullback_augmentation(a).data for a in s.augmentations()] == expected

    def test_one_aug_with_simplify(self):
        d = self._dga(GroundRing.Z2)
        assert d.one_aug(simplify=True).support == [1, 2]


class TestLinkTbOrientation:
    """A Maslov potential orients a link (strands of equal potential parity point
    the same way) and tb uses that orientation: the 2-copy is parallel, the
    shifted 2-copy antiparallel, so tb = 2 tb(K) ± 2 lk = 4 tb(K) or 0."""

    @pytest.mark.parametrize('name', ['mK3_1', 'K4_1', 'mK5_2.0', 'mK6_2.0'])
    def test_two_copy_tb(self, name):
        k = Leg(name)
        assert two_copy(k).tb == 4 * k.tb
        assert two_copy_shifted(k).tb == 0

    def test_odd_seed_shift_reverses_component(self):
        """L2a1: an odd shift of one seed changes tb by -4 lk = -4."""
        from legendrian.data.link_grid_atlas import LINK_GRID_ATLAS
        g = LINK_GRID_ATLAS['L2a1'][0]
        assert Leg(g, maslov=[0, 0]).tb - Leg(g, maslov=[1, 0]).tb == 4
        assert Leg(g, maslov=[0, 0]).tb == Leg(g, maslov=[2, 0]).tb


class TestWordOrder:
    """Words are in the standard order ([Ch02], [BC14], [NRSSZ20]): Leibniz rule
    ∂(xy) = (∂x)y + (-1)^|x| x(∂y), and the bilinearized differential applies
    aug0 left of the differentiated chord, aug1 right."""

    def test_reversed_words_break_d_squared(self):
        """Over Z the Leibniz sign fixes the word order: the geometric
        differential has d²=0, its word-reversal does not."""
        dga = Leg(FIG_EIGHT).dga('Zlambda')
        rev = [{tuple(reversed(w)): c for w, c in poly.items()} for poly in dga.differential]
        bad = DGA.abstract(gradings=dga.gradings, differential=rev,
                           ring=GroundRing.ZLAMBDA, rot=0, num_components=1)
        assert dga.check_d_squared() and not bad.check_d_squared()

    def test_bilinear_sides(self):
        """∂x = ab, ε0 = {a}, ε1 = {b}: d^{ε0,ε1}x = ε0(a)b + aε1(b) = a + b,
        while d^{ε1,ε0}x = 0."""
        d = DGA.abstract(gradings=[0, 0, 1], differential=[{}, {}, {(1, 2): 1}],
                         ring=GroundRing.Z2, rot=0, num_components=1)
        e0 = Augmentation({1: 1}, d, 0)
        e1 = Augmentation({2: 1}, d, 0)
        assert d.lin_hom(e0, e1) == {0: 1}
        assert d.lin_hom(e1, e0) == {0: 2, 1: 1}

    def test_mk8_21_asymmetric_pair(self):
        """Regression pin for a geometric asymmetric pair (the old reversed
        word order gave these two answers swapped)."""
        d = Leg('mK8_21').dga()
        e0 = Augmentation({g: 1 for g in [7, 10, 11, 14]}, d, 0)
        e1 = Augmentation({g: 1 for g in [3, 6, 10, 12, 14]}, d, 0)
        assert d.lin_hom(e0, e1) == {-1: 1, 0: 2}
        assert d.lin_hom(e1, e0) == {0: 2, 1: 1}


class TestPackage:

    def test_init_lists_every_public_name(self):
        """legendrian/__init__.py exports every public class, function and
        constant defined in legendrian/core.py."""
        import inspect
        import legendrian
        import legendrian.core as core
        public = {name for name, obj in vars(core).items()
                  if not name.startswith('_')
                  and (name.isupper()
                       or ((inspect.isclass(obj) or inspect.isfunction(obj))
                           and obj.__module__ == core.__name__))}
        assert public == set(legendrian.__all__)
        assert all(hasattr(legendrian, name) for name in legendrian.__all__)

    def test_settings_forward_to_core(self):
        """Setting a DEFAULT_* on the package changes what core reads."""
        import legendrian
        import legendrian.core as core
        new = {'DEFAULT_GROUND_RING': GroundRing.Zn(3),
               'DEFAULT_AUG_SEARCH_LIMIT': 7, 'DEFAULT_ONE_AUG_NODE_LIMIT': 11}
        saved = {name: getattr(core, name) for name in new}
        try:
            for name, value in new.items():
                setattr(legendrian, name, value)
                assert getattr(core, name) == value == getattr(legendrian, name)
            assert Leg('mK3_1').dga().ring == GroundRing.Zn(3)
        finally:
            for name, value in saved.items():
                setattr(legendrian, name, value)

    def test_split_augmentation_ignores_default_ring(self):
        """split_augmentation builds a Z/2 augmentation whatever DEFAULT_GROUND_RING is."""
        import legendrian
        a1, a2 = Leg('K4_1').dga(GroundRing.Z2).augmentations()
        saved = legendrian.DEFAULT_GROUND_RING
        try:
            legendrian.DEFAULT_GROUND_RING = GroundRing.Zn(5)
            assert split_augmentation(a1, a2).dga.ring == GroundRing.Z2
        finally:
            legendrian.DEFAULT_GROUND_RING = saved

    def test_settings_listed_and_not_deletable(self):
        import legendrian
        assert {'DEFAULT_GROUND_RING', 'DEFAULT_AUG_SEARCH_LIMIT',
                'DEFAULT_ONE_AUG_NODE_LIMIT'} <= set(dir(legendrian))
        saved = legendrian.DEFAULT_GROUND_RING
        with pytest.raises(AttributeError, match='cannot delete'):
            del legendrian.DEFAULT_GROUND_RING
        assert legendrian.DEFAULT_GROUND_RING is saved

    def test_readme_examples_run(self, tmp_path, monkeypatch):
        """Every python block in README.md runs, in order, in one namespace, as
        a reader working through it would run them."""
        matplotlib = pytest.importorskip('matplotlib')
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, 'README.md'), encoding='utf-8') as f:
            readme = f.read()
        blocks = [(readme[:m.start()].count('\n') + 2, m.group(1))
                  for m in re.finditer(r'```python\n(.*?)```', readme, re.S)]
        assert len(blocks) > 10
        monkeypatch.chdir(tmp_path)      # export_svg writes files
        ns = {}
        try:
            for line, code in blocks:
                exec(compile(code, f'README.md:{line}', 'exec'), ns)
        finally:
            plt.close('all')


def _grid_rot(xp, op):
    """Rotation number of a grid's Legendrian, counted directly on the grid
    (independently of Leg): orient vertical segments X -> O and horizontal
    O -> X ([OST08]); r = (D - U)/2. A marker is a left cusp when the other
    marker in its row is to the right and the one in its column below (its
    horizontal branch is then the upper one), a right cusp when they are left
    and above (horizontal branch lower). The knot arrives at an X horizontally
    and at an O vertically, and a cusp is down when it arrives on the upper
    branch."""
    n = len(xp)
    x_col = {xp[j]: j for j in range(n)}
    o_col = {op[j]: j for j in range(n)}
    d_minus_u = 0
    for j in range(n):
        for r, is_x in ((xp[j], True), (op[j], False)):
            oc = o_col[r] if is_x else x_col[r]
            orow = op[j] if is_x else xp[j]
            if oc > j and orow < r:
                d_minus_u += 1 if is_x else -1
            elif oc < j and orow > r:
                d_minus_u += -1 if is_x else 1
    return d_minus_u // 2


class TestGridOrientation:
    """Grid input is oriented as in [MOST07], [OST08], [NT09] (vertical segments
    X -> O) through the default Maslov potential; an explicit maslov wins."""

    @staticmethod
    def _lambda_inverted(d):
        inv = lambda w: tuple(('lambda', l[1], -l[2]) if isinstance(l, tuple) else l
                              for l in w)
        return [{inv(w): c for w, c in poly.items()} for poly in d]

    def test_rot_matches_direct_grid_count(self):
        for name, grids in GRID_ATLAS.items():
            for xp, op in grids:
                assert Leg((xp, op)).rot == _grid_rot(xp, op), name

    def test_every_left_cusp_matches_potential_parity(self):
        """The orientation tracked through tangle-to-plat agrees, at every left
        cusp, with the Maslov potential (even = rightward on the lower branch)."""
        for atlas in (GRID_ATLAS, _LGA):
            for name, grids in atlas.items():
                for g in grids:
                    L = Leg(g)
                    mu = L.strand_potentials
                    assert all((mu[2 * j + 1] % 2 == 0) == right
                               for j, right in enumerate(L._grid_lower_right)), name

    def test_swapping_x_and_o_reverses(self):
        """Swapping X and O gives the same front, reversed: rot changes sign and
        the Z[lambda] differential has lambda inverted."""
        for name in ('mK3_1', 'K3_1', 'mK5_2', 'K6_2'):
            for xp, op in GRID_ATLAS[name]:
                L, M = Leg((xp, op)), Leg((op, xp))
                assert M.rot == -L.rot
                assert (M.dga('Zlambda').differential
                        == self._lambda_inverted(L.dga('Zlambda').differential))

    def test_explicit_maslov_wins(self):
        xp, op = GRID_ATLAS['K3_1'][0]
        L = Leg((xp, op))
        seed = L.strand_potentials[1]          # lower strand of left cusp 0
        assert seed in (0, 1)
        assert Leg((xp, op), maslov=[seed]).rot == L.rot
        assert Leg((xp, op), maslov=[1 - seed]).rot == -L.rot
        assert Leg((xp, op), maslov=[seed + 2]).rot == L.rot

    def test_atlas_orientation(self):
        """Grids and atlas names are oriented as in the atlas, which lists
        every representative with r >= 0; a raw braid word gets seed 0, and an
        explicit maslov wins."""
        for name, braids in ATLAS.items():
            for i in range(len(braids)):
                r = Leg(f'{name}.{i}').rot
                assert r >= 0, (name, i)
                if name in GRID_ATLAS:
                    assert Leg(GRID_ATLAS[name][i]).rot == r, (name, i)
        assert Leg('K7_1.0').rot == 1
        assert Leg(ATLAS['K7_1'][0]).rot == -1
        assert Leg('K7_1.0', maslov=[0]).rot == -1

    def test_maslov_property(self):
        xp, op = GRID_ATLAS['K3_1'][0]
        assert Leg((xp, op)).maslov == [Leg((xp, op)).strand_potentials[1]]
        assert Leg('K7_1.0').maslov == [1]
        assert Leg([2, 2, 2]).maslov == [0]
        assert Leg((xp, op), maslov=[5]).maslov == [5]
        for g in _LGA['L6a3']:
            L = Leg(g)
            M = Leg(g, maslov=L.maslov)
            assert (M.tb, M.rot, M.strand_potentials) == (L.tb, L.rot, L.strand_potentials)

    def test_constructions_keep_orientation(self):
        """The satellites are built from leg's own orientation, whatever its
        source: an atlas name, a grid, or an explicit maslov."""
        for k in (Leg('K7_1.0'), Leg('K7_1.0', maslov=[0]), Leg(GRID_ATLAS['K3_1'][0]),
                  Leg(GRID_ATLAS['K3_1'][0], maslov=[0]), Leg('mK5_2.0', maslov=[3])):
            r = k.rot
            assert two_copy(k).rot == (r, r)
            assert two_copy_shifted(k).rot == (-r, r)
            assert twisted_2cable(k).rot == 2 * r
            assert whitehead_double(k).maslov == k.maslov

    def test_repr_round_trips_orientation(self):
        xp, op = GRID_ATLAS['K3_1'][0]
        for k in (Leg('K7_1.0'), Leg('K7_1.0', maslov=[0]), Leg(ATLAS['K7_1'][0], name='K7_1.0'),
                  Leg((xp, op)), Leg((xp, op), maslov=[0]), Leg(_LGA['L6a3'][0], maslov=[0, 1]),
                  Leg([('<', 0), ('<', 0), ('X', 1), ('>', 0), ('>', 0)], maslov=[1])):
            k2 = eval(repr(k))
            assert (k2.braid, k2.maslov, k2.rot) == (k.braid, k.maslov, k.rot), repr(k)
        assert repr(Leg('K7_1.0')) == "Leg('K7_1.0')"

    def test_braid_and_tangle_default_seed_is_zero(self):
        for k in (Leg('K3_1'), Leg([('<', 0), ('<', 0), ('X', 1), ('>', 0), ('>', 0)])):
            assert k.strand_potentials[1] == 0
