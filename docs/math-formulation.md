# From a noisy bench to a reported interval

## Dynamics and observations

Let $x$ be displacement in millimetres, $v$ velocity and $b$ a stochastic drive with acceleration units. For $z=(x,v,b)^\top$ and $g=(0,0,1)^\top$ the linear Itô model is

$$
dz=Az\,dt+\sigma g\,dW,\qquad
A=\begin{bmatrix}0&1&0\\-\omega^2&-2\gamma&1\\0&0&-\lambda\end{bmatrix}.
$$

For an interval $h$, variation of constants gives a mean $F_h z$ with $F_h=\exp(Ah)$. The Itô isometry gives process covariance $\sigma^2 Q_h$ with

$$
Q_h=\int_0^h e^{Au}gg^\top e^{A^\top u}\,du
=P-F_h P F_h^\top,\qquad AP+PA^\top=-gg^\top .
$$

The equality follows by differentiating $e^{Au}P e^{A^\top u}$ and integrating. Positive damping and relaxation yield stable dynamics. For intervals under half a second we use the upper-right block of a matrix exponential multiplied by $F_h^\top$ to avoid cancellation. The block matrix has top row $[A,gg^\top]$ and bottom row $[0,-A^\top]$. The drive alone has conditional variance $\sigma^2(1-e^{-2\lambda h})/(2\lambda)$. We verify this analytically and through independent Euler–Maruyama draws.

The probe reads $x$ and the accelerometer reads $-\omega^2x-2\gamma v+b$. Conditional on the state, each reading has independent error

$$
(1-\epsilon)\mathcal N(0,s^2)+\epsilon\mathcal N(0,81s^2).
$$

The configured contamination probability is 0.025. The wide component has nine times the standard deviation. Each measurement adds a log mixture density to every particle's log weight. The posterior mean and covariance use normalized weights. Effective sample size is $1/\sum_i w_i^2$. If it falls below half the particle count, systematic resampling occurs before the next prediction. The 64 dots on the phase portrait are deterministic weighted quantiles of cumulative particle mass in storage order. Overlapping draws may coincide.

Both linear reference filters assume the narrower noise scale. Their innovation loss adds $(\log(2\pi S)+e^2/S)/2$ per reading with innovation $e$ and variance $S$. The tests compare its PyTorch diffusion gradient against a centered finite difference. Hard resampling is discrete. We make no end-to-end differentiability claim for the particle filter.

## Experiments

Each 320-second run has 161 reports. Tick spacing ranges from 1.2 to 2.8 seconds around a two-second schedule. Every fifth tick lands on the nominal clock. Independent random streams generate the schedule, physical drive, measurement noise, network delay and current trace. The same seeds across experiments make comparisons paired.

- **Normal.** Gauges follow different schedules and occasionally share a timestamp.
- **Outage.** No readings from 100 seconds inclusive until 190 seconds exclusive. The current meter also pauses.
- **Late batches.** Each measurement has a 25% chance of an extra 10–40 second delay, rounded up to the next reporting tick. Readings sampled from 130 to just before 150 seconds all arrive at 150 seconds instead. Readings arriving past 320 seconds are outside the experiment.
- **Load change.** At 150 seconds the true resting position moves by 1.65 mm. We shift the state by this equilibrium before propagation and add it back afterward. The filters continue assuming zero equilibrium. The current meter mean rises from 1.00 A to 1.48 A with standard deviation 0.058 A.

## Bayesian current monitor

A separate change detector observes current only. A run is a sequence of readings since the most recent change. Given elapsed time $h$, reset probability before a new observation is $1-\exp(-h/140)$. The reset branch uses the fresh predictive distribution. Each continuing run uses its own predictive distribution. Normalizing in log space gives posterior weights.

For a normal mean with normal–inverse-gamma parameters $(\mu,\kappa,a,b)$, the predictive law is Student $t$ with $2a$ degrees of freedom, location $\mu$ and scale squared $b(1+\kappa)/(a\kappa)$. Initial parameters are $(1,0.035,3,0.007)$. After observing $y$,

$$
\kappa'=\kappa+1,\quad \mu'=\frac{\kappa\mu+y}{\kappa'},\quad
a'=a+\tfrac12,\quad b'=b+\frac{\kappa(y-\mu)^2}{2\kappa'} .
$$

Retain up to 96 most probable runs. After the first three samples, flag a recent change when total posterior mass on lengths one through three reaches 0.80. Consecutive flags can describe a single change. No measurement means no posterior update. The detector has no access to the simulated load label and never controls the oscillator.

## Calibration and evaluation

At tick $j$ and scenario $s$, compute $u=\max(0.03,\mathrm{SD}_w(x))$ in millimetres. For each of 39 independent calibration runs (seeds 2000–2038), form $|x-\hat x|/u$. For requested level $p$ take sorted score number $\lceil40p\rceil$ and multiply by the new run's $u$. This selects ranks 36 and 38 for 90% and 95% respectively.

The split argument relies on exchangeability across independent runs at the same experimental condition and tick. The guarantee is marginal over calibration and test draws. One fixed calibration set can underperform in an outage. There is no simultaneous path guarantee. The Gaussian comparison uses $1.64485u$.

The adaptive comparison starts at $\alpha=0.10$. A simulated reference label becomes available after ten seconds. When connected, process matured labels in order using

$$
\alpha\leftarrow\operatorname{clip}_{[0.025,0.30]}(\alpha+0.012(0.10-\mathbf1\{\text{miss}\})).
$$

Use the updated level $1-\alpha$ with the same independent score table. During the outage feedback waits until reconnection. The current label is recorded only after issuing the interval. This clipped, delayed variant is an empirical comparison and depends on feedback that real instruments may lack.

The evaluation seeds 5000–5049 are disjoint from calibration and the demo seed 27. Average per-run RMSE, interval coverage, width and scalar normalized squared error $(x-\hat x)^2/u^2$ across the 50 trials. Standard errors use the between-run sample standard deviation divided by $\sqrt{50}$, conditional on the fixed calibration table. The delayed comparison first differences the two RMSE values within each run. Every estimate is scored as originally issued.

## Further reading

- Adams and MacKay, [Bayesian Online Changepoint Detection](https://arxiv.org/abs/0710.3742).
- Angelopoulos and Bates, [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511).
- Gibbs and Candès, [Adaptive Conformal Inference Under Distribution Shift](https://arxiv.org/abs/2106.00170).
