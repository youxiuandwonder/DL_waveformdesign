"""Compute the population SER of fixed transmit subspaces under i.i.d. Rayleigh fading."""

import json
from math import comb, exp, sqrt

from scipy.integrate import quad
from scipy.special import gammainc, gammaln, ndtr


def ser(gain: float, snr_db: int) -> float:
    bit_error = ndtr(-sqrt(gain * 10 ** (snr_db / 10)))
    return bit_error * (2 - bit_error)


def expected_ser(rank: int, snr_db: int, receive_count: int) -> tuple[float, float]:
    def integrand(gain: float) -> float:
        # The row's projected energy is Gamma(rank, 1), and selection takes the max.
        row_density = gain ** (rank - 1) * exp(-gain - gammaln(rank))
        selected_density = receive_count * row_density * gammainc(rank, gain) ** (receive_count - 1)
        return selected_density * ser(gain, snr_db)

    return quad(integrand, 0, float("inf"), epsabs=1e-12, epsrel=1e-10)


def sequential_ser(snr_db: int, antenna_count: int) -> float:
    # A beam's total energy is independent of its Dirichlet-distributed fractions.
    # Choosing the largest total therefore leaves the fraction distribution unchanged.
    terms = [(-1) ** (j + 1) * comb(antenna_count, j) * j for j in range(1, antenna_count)]
    lower = 1 / antenna_count
    breakpoints = [1 / j for j in range(antenna_count - 1, 1, -1)]

    def integrand(total: float) -> float:
        def weighted_ser(fraction: float) -> float:
            fraction_density = (antenna_count - 1) * sum(
                coefficient * max(0.0, 1 - j * fraction) ** (antenna_count - 2)
                for j, coefficient in enumerate(terms, 1)
            )
            return fraction_density * ser(total * fraction, snr_db)

        conditional_ser, _ = quad(weighted_ser, lower, 1, points=breakpoints, epsabs=1e-12)
        total_density = antenna_count * total ** (antenna_count - 1) * exp(-total - gammaln(antenna_count))
        return total_density * gammainc(antenna_count, total) ** (antenna_count - 1) * conditional_ser

    result, _ = quad(integrand, 0, float("inf"), epsabs=1e-12, epsrel=1e-10)
    return result


def main() -> None:
    receive_count = 4
    cases = []
    for snr in (-4, 0):
        for rank in range(1, 5):
            ser, integration_error = expected_ser(rank, snr, receive_count)
            cases.append({"snr_db": snr, "rank": rank, "ser": ser, "integration_error": integration_error})
    baseline = {snr: sequential_ser(snr, receive_count) for snr in (-4, 0)}
    for case in cases:
        snr = case["snr_db"]
        e4 = next(row["ser"] for row in cases if row["snr_db"] == snr and row["rank"] == receive_count)
        case["retained_gain"] = (baseline[snr] - case["ser"]) / (baseline[snr] - e4)
    print(json.dumps({
        "receive_count": receive_count, "baseline_ser": baseline, "cases": cases,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
