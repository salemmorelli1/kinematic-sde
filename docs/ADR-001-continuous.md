# 001 · Model time explicitly

**Decision.** Use a linear damped oscillator with a correlated stochastic drive. Compute the exact Gaussian transition at each physical time difference. Compare a variable-step Kalman reference and a deliberately fixed two-second reference with the robust particle filter.

**Reason.** Reusing a fixed transition at irregular timestamps changes both phase and accumulated noise. Here the linear dynamics let us evaluate the transition directly. We keep an independent Euler–Maruyama implementation to test the drive moments and make discretization error observable.

**Trade-off.** Exact propagation depends on the linear dynamics and constant coefficients during each interval. Both Kalman references use a narrow Gaussian measurement distribution. The particles use a two-component distribution matching the simulated outliers. Comparing the two Kalman filters isolates the clock assumption. Comparing the particle filter with either reference also changes the likelihood.

**Evidence.** [Moment, semigroup and gradient tests](../tests/test_dynamics.py) cover intervals from one millisecond to two minutes. [Holdout results](../src/kinematic_sde/configs/results.json) include the case where the Kalman reference wins.
