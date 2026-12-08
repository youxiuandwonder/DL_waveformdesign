import json
from itertools import product
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import ndtr

from ntn_v2.e4_search import conditional_qpsk_ser, constrained_direct_search


QPSK = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) / np.sqrt(2)


class DirectSearchTests(TestCase):
    def test_feasible_multistart_matches_exhaustive_grid(self):
        def constraints(params):
            x, y = params
            return np.array([x + y - 0.75, -y])

        def objective(params):
            self.assertTrue(np.all(constraints(params) <= 0))
            return np.sum((params - [0.75, 0.5]) ** 2)

        grid = (np.array(point) for point in product(np.linspace(0, 1, 17), repeat=2))
        grid_best = min(objective(point) for point in grid if np.all(constraints(point) <= 0))
        initial = [('zero', [0, 0]), ('outside_resource', [1, 1]), ('near', [0.5, 0.125])]
        result = constrained_direct_search(initial, objective, constraints, bounds=(0, 1),
                                           initial_step=0.25, seed=103, max_iterations=140)
        self.assertLessEqual(result.objective, grid_best + 1e-12)
        self.assertAlmostEqual(result.objective, 0.125, places=6)
        initial_rows = [row for row in result.trace if row['kind'] == 'initial']
        self.assertEqual([row['source'] for row in initial_rows], [label for label, _ in initial])
        self.assertIsNone(initial_rows[1]['objective'])
        self.assertEqual(initial_rows[1]['status'], 'infeasible')
        self.assertTrue(any(row['restoration'] for row in result.trace))
        self.assertTrue(all(row['status'] == 'feasible' for row in result.trace if row['accepted']))
        self.assertTrue(all(row['objective'] is None for row in result.trace
                            if row['status'] != 'feasible'))
        selected, = [row for row in result.trace if row['selected']]
        self.assertEqual(result.source, selected['source'])
        assert_array_equal(result.params, selected['params'])
        assert_array_equal(constraints(result.params), selected['final_residuals'])
        self.assertTrue(any(row['directional_residuals'] is not None for row in result.trace))
        json.dumps(result.to_dict(), allow_nan=False)

    def test_projection_memo_and_warm_checked_for_current_feasibility(self):
        checked = []
        evaluated = []

        def constraints(params):
            checked.append(params.tolist())
            return [params[0] - 0.25]

        def evaluate(params):
            evaluated.append(params.tolist())
            return params[0] ** 2

        initial = [('first', [0.24, 0]), ('second', [0.23, 0]), ('other', [0.5, 0])]
        projection = lambda x: np.round(x * 4) / 4
        args = dict(bounds=(0, 1), project=projection, max_iterations=0)
        first = constrained_direct_search(initial, evaluate, constraints, **args)
        self.assertEqual(evaluated, [[0.25, 0]])
        self.assertEqual(checked, [[0.25, 0], [0.5, 0], [0.25, 0]])
        self.assertEqual(first.trace[0]['input_params'], [0.24, 0])
        self.assertEqual(first.trace[1]['objective_origin'], 'memo')
        checked.clear()
        evaluated.clear()
        warm = [*first.warm_evaluations, ([0.5, 0], -100)]
        second = constrained_direct_search(initial, evaluate, constraints, warm_evaluations=warm, **args)
        self.assertEqual(evaluated, [])
        self.assertEqual(checked, [[0.25, 0], [0.5, 0], [0.25, 0]])
        self.assertEqual(second.trace[0]['objective_origin'], 'warm')
        self.assertIsNone(second.trace[2]['objective'])
        self.assertEqual(second.source, 'first')

    def test_bounded_seeded_high_dimension_improves_and_respects_budget(self):
        target = np.full((2, 32), 0.125)
        initial = [('zero', np.zeros_like(target))]
        args = dict(bounds=(-1, 1), seed=321, max_iterations=40, max_evaluations=74)
        constraints = lambda x: [np.sum(x * x) - 1]
        objective = lambda x: np.sum((x - target) ** 2)
        first = constrained_direct_search(initial, objective, constraints, **args)
        second = constrained_direct_search(initial, objective, constraints, **args)
        self.assertLess(first.objective, objective(initial[0][1]))
        self.assertEqual(first.evaluations, 74)
        self.assertEqual(first.termination, 'evaluation_budget')
        for result in (first, second):
            self.assertTrue(any(row['direction'] and row['direction']['kind'] == 'random'
                                for row in result.trace))
        self.assertEqual([{k: v for k, v in row.items() if k != 'elapsed_seconds'} for row in first.trace],
                         [{k: v for k, v in row.items() if k != 'elapsed_seconds'} for row in second.trace])

    def test_stagnation_and_no_feasible_point(self):
        def reject(_):
            self.fail('objective must never run at an infeasible point')

        result = constrained_direct_search([('start', [0.0])], reject, lambda _: [1.0],
                                           bounds=(-1, 1), initial_step=0.25, min_step=0.125)
        self.assertEqual(result.termination, 'step_tolerance')
        self.assertIsNone(result.params)
        self.assertIsNone(result.source)
        self.assertIsNone(result.objective)
        self.assertEqual(result.evaluations, 0)

    def test_projection_outside_box_is_rejected(self):
        def reject(_):
            self.fail('callbacks must not run outside the declared box')

        result = constrained_direct_search([('start', [0.0])], reject, reject, bounds=(0, 1),
                                           project=lambda x: x + 2, max_iterations=1)
        self.assertIsNone(result.params)
        self.assertTrue(all(row['status'] == 'outside_bounds' for row in result.trace))
        self.assertTrue(all(row['bound_violation'] > 0 for row in result.trace))


class ConditionalQpskSerTests(TestCase):
    def test_scalar_matches_closed_form_and_phase_rule(self):
        for gain, variance in [(1.0, 0.2), (0.3, 2.0), (2.0, 0.5)]:
            q = ndtr(-gain / np.sqrt(variance))
            expected = 2 * q - q * q
            angle = 0.8
            rotated = QPSK * np.exp(0.32j) * gain
            self.assertAlmostEqual(conditional_qpsk_ser([[gain]], variance, QPSK), expected)
            self.assertAlmostEqual(conditional_qpsk_ser([[gain * np.exp(1j * angle)]], variance,
                                                        rotated / gain, decision_phase=angle), expected)
        self.assertEqual(conditional_qpsk_ser([[1]], 0.0, QPSK), 0.0)
        self.assertEqual(conditional_qpsk_ser([[1j]], 0.0, QPSK), 1.0)
        self.assertEqual(conditional_qpsk_ser([[1j]], 0.0, QPSK, decision_phase=np.pi / 2), 0.0)
        self.assertEqual(conditional_qpsk_ser([[0]], 0.0, QPSK), 0.75)

    def test_cross_coupling_colored_noise_matches_monte_carlo(self):
        transfer = np.array([[0.91 + 0.23j, 0.42 - 0.14j, 0.2j],
                             [0.13 + 0.35j, 0.78 - 0.12j, -0.31],
                             [-0.12, 0.38j, 0.75 + 0.18j]])
        noise_cholesky = np.array([[0.52, 0, 0], [0.21 - 0.24j, 0.34, 0],
                                    [-0.24j, 0.18 + 0.1j, 0.29]])
        noise_cov = noise_cholesky @ noise_cholesky.conj().T
        phases = np.array([0.22, -0.3, 0.05])
        predicted = conditional_qpsk_ser(transfer, noise_cov, QPSK, decision_phase=phases)
        assert_allclose(predicted, conditional_qpsk_ser(transfer, noise_cov.diagonal().real, QPSK,
                                                        decision_phase=phases, chunk_size=3), atol=1e-15)
        rng = np.random.default_rng(52)
        draws = 230_000
        indices = rng.integers(0, QPSK.size, (draws, transfer.shape[1]))
        white = (rng.normal(size=indices.shape) + 1j * rng.normal(size=indices.shape)) / np.sqrt(2)
        seen = (QPSK[indices] @ transfer.T + white @ noise_cholesky.T) * np.exp(-1j * phases)
        decided = np.abs(seen[..., None] - QPSK).argmin(axis=-1)
        trial_rates = (decided != indices).mean(axis=1)
        standard_error = trial_rates.std(ddof=1) / np.sqrt(draws)
        self.assertLess(abs(predicted - trial_rates.mean()), 5 * standard_error)

    def test_inconsistent_input_rejected(self):
        with self.assertRaisesRegex(ValueError, 'positive semidefinite'):
            conditional_qpsk_ser(np.eye(2), [[1, 2j], [-2j, 1]], QPSK)
        with self.assertRaisesRegex(ValueError, 'four equal-radius'):
            conditional_qpsk_ser([[1]], 0.2, [1, -1, -1, 1])
