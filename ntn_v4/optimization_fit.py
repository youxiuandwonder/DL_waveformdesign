"""Receiver-profiled constrained optimization for independent channel batches."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls
import torch

from ntn_v3.optimization_continuous import tensor
from ntn_v3.optimization_repair import PopulationGate


def support_groups(support):
    groups = {}
    for row, indices in enumerate(support):
        groups.setdefault(tuple(indices), []).append(row)
    return [(np.asarray(rows), np.asarray(indices)) for indices, rows in groups.items()]


def batched_fit(matrices, covariance, groups):
    """Solve exact row-supported LMMSE systems for multiple independent channels."""
    observed = matrices @ matrices.conj().swapaxes(-1, -2) + covariance
    equalizers = np.zeros((len(matrices), matrices.shape[2], matrices.shape[1]), dtype=complex)
    for symbols, bins in groups:
        small = observed[:, bins][:, :, bins]
        rhs = matrices[:, bins][:, :, symbols]
        choice = np.linalg.solve(small, rhs).conj().swapaxes(-1, -2)
        equalizers[:, symbols[:, None], bins] = choice
    return equalizers


def closed_mse(matrix, left, covariance, groups):
    transfer = left @ matrix
    b = batched_fit(transfer, covariance, groups)
    identity = np.eye(transfer.shape[2])
    error = b @ transfer - identity
    noise = b @ covariance @ b.conj().swapaxes(-1, -2)
    return (np.sum(abs(error)**2, axis=(1, 2)) + np.trace(noise, axis1=1, axis2=2).real) / identity.shape[0]


class BatchProfile:
    def __init__(self, chart, gate, left, covariance, supports, weights=None):
        self.chart, self.gate = chart, gate
        self.left_array, self.cov_array = left, covariance
        self.left, self.cov = tensor(left), tensor(covariance)
        self.groups = support_groups(supports)
        self.identity = torch.eye(left.shape[1], dtype=torch.complex128)
        self.weight = tensor(np.full(len(left),1/len(left)) if weights is None else weights / weights.sum())
        if not isinstance(gate, PopulationGate):
            raise TypeError("A population spectral constraint is required")

    def evaluate(self, values, details=False, gradients=True):
        v = tensor(values).requires_grad_(gradients)
        g = self.chart(v)
        link = self.left @ g
        # Detaching the exact supported minimizer applies the envelope theorem.
        b = tensor(batched_fit(link.detach().numpy(), self.cov_array, self.groups))
        err = b @ link - self.identity
        noise = (b @ self.cov @ b.mH).diagonal(dim1=-2, dim2=-1).real.sum(-1)
        mse = self.weight @ ((err.abs().square().sum((-1, -2)) + noise) / len(self.identity))
        violations = self.gate(g)
        merit = mse + 6 * torch.relu(violations).square().sum()
        row = {"objective": float(mse.detach()), "resource_slack_0p1dB": violations.detach().numpy().tolist(),
               "merit": float(merit.detach())}
        if gradients:
            row["gradient"] = torch.autograd.grad(merit,v,retain_graph=details)[0].numpy()
        if details:
            row["objective_gradient"] = torch.autograd.grad(mse,v,retain_graph=True)[0].numpy()
            row["constraint_J"] = np.stack([torch.autograd.grad(vio,v,retain_graph=True)[0].numpy()
                                           for vio in violations])
        return row

    def check(self, values):
        full = self.evaluate(values, details=True)
        rng = np.random.default_rng(24201)
        d = rng.normal(size=len(values))
        d /= np.linalg.norm(d)
        e = 1e-5
        numerical = (self.evaluate(values+e*d,gradients=False)["objective"] -
                     self.evaluate(values-e*d,gradients=False)["objective"])/(2*e)
        error = abs(float(full["objective_gradient"]@d)-numerical)
        if error > 2e-7:
            raise ValueError(f"Receiver-profile gradient check failed ({error})")
        return error

    def stationarity(self, values):
        full = self.evaluate(values, details=True)
        constraints = np.asarray(full["resource_slack_0p1dB"])
        active = list(full["constraint_J"][constraints>=-.02])
        for k in np.flatnonzero(values <= self.chart.lower + 1e-7):
            axis = np.zeros(len(values))
            axis[k] = -1
            active.append(axis)
        for k in np.flatnonzero(values >= self.chart.upper - 1e-7):
            axis = np.zeros(len(values))
            axis[k] = 1
            active.append(axis)
        grad = full["objective_gradient"]
        residual = nnls(np.array(active).T,-grad)[1] if active else np.linalg.norm(grad)
        return {"mse_gradient_l2":float(np.linalg.norm(grad)), "approximate_stationarity_l2":float(residual),
                "max_resource_slack_db":max(full["resource_slack_0p1dB"])*.1}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)


def search(profile, initial, budgets, checkpoint):
    chart = profile.chart
    cp = chart.center
    incumbent = cp.copy()
    base = profile.evaluate(incumbent, gradients=False)
    best, trace = base["objective"], []
    gradient_error = profile.check(initial)
    # A checkpoint represents a warm-restart iteration. The optimizer's
    # private L-BFGS history is reconstructed only inside a completed segment.
    restart = 0
    if checkpoint.is_file():
        prior = json.loads(checkpoint.read_text())
        incumbent = np.asarray(prior["best_coordinates"])
        best, trace, restart = prior["best_objective"], prior["trace"], prior["completed"]
        restart_vector = np.asarray(prior["last_coordinates"])
    else:
        restart_vector = initial
    bounds = list(zip(chart.lower,chart.upper))
    for segment in range(restart,len(budgets)+1):
        continuation = segment < len(budgets)
        start = restart_vector if continuation else cp
        budget = budgets[segment] if continuation else budgets[0]
        records = []
        memo = None

        def evaluate(v):
            nonlocal memo
            if memo is None or not np.array_equal(memo[0], v):
                memo = v.copy(), profile.evaluate(v)
            return memo[1]

        def record(v, track=True):
            nonlocal incumbent,best
            row = evaluate(v)
            norm = float(np.linalg.norm(row["gradient"]))
            projected = float(np.max(abs(v-np.clip(v-row["gradient"],chart.lower,chart.upper))))
            if track:
                records.append({k:a for k,a in row.items() if k!="gradient"} |
                               {"merit_gradient_l2":norm,"projected_gradient_linf":projected})
            if max(row["resource_slack_0p1dB"])<=1e-9 and row["objective"]<best:
                best,incumbent = row["objective"],v.copy()

        record(start)
        result = minimize(lambda v: (evaluate(v)["merit"], evaluate(v)["gradient"]), start, method="L-BFGS-B",
                          jac=True, bounds=bounds, callback=record,
                          options={"maxiter":budget,"maxcor":12,"maxls":35,"ftol":1e-12,"gtol":1e-8})
        for amount in (1.,.999,.995,.99,.975,.95,.9,.8,.6,.4,.2):
            record(cp+amount*(result.x-cp),False)
        restart_vector = result.x.copy()
        trace.append({"start":"warm_or_continuation" if continuation else "CP restart","budget":budget,
                      "iterations":int(result.nit),"evaluations":int(result.nfev),"termination":str(result.message),
                      "best_feasible_objective":best,"records":records})
        save_json(checkpoint, {"best_coordinates":incumbent.tolist(),"last_coordinates":restart_vector.tolist(),
                               "best_objective":best,"trace":trace,"completed":segment+1})
    return incumbent, {"cp_mse":base["objective"],"best_objective":float(best),
                       "gradient_error":gradient_error,"stationarity":profile.stationarity(incumbent),"trace":trace}


def dense_coordinates(g):
    return np.r_[g.real.ravel(),g.imag.ravel()]
