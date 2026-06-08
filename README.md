# si-variational-bayes

> Variational Bayesian methods for fleet uncertainty quantification.

[![Tests](https://img.shields.io/badge/tests-32%2B%20passing-brightgreen)](./src/lib.rs)
[![Rust](https://img.shields.io/badge/rust-1.75%2B-orange)](./Cargo.toml)
[![License](https://img.shields.io/badge/license-MIT-blue)](./LICENSE)

A Rust crate implementing variational inference for the SuperInstance ecosystem.
Provides ELBO computation, mean-field approximations, Gaussian variational families,
natural gradient ascent, and fleet-level variational inference where multiple agents
share a common posterior.

---

## Table of Contents

- [What is Variational Inference?](#what-is-variational-inference)
- [Core Concepts](#core-concepts)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [API Overview](#api-overview)
  - [Gaussian Variational Family](#gaussian-variational-family)
  - [Mean-Field Approximation](#mean-field-approximation)
  - [ELBO Computation](#elbo-computation)
  - [Natural Gradient](#natural-gradient)
  - [Black-Box Variational Inference](#black-box-variational-inference)
  - [Fleet Variational Inference](#fleet-variational-inference)
- [Integration with SuperInstance](#integration-with-superinstance)
- [Examples](#examples)
- [Testing](#testing)
- [License](#license)

---

## What is Variational Inference?

In Bayesian inference, we want the posterior distribution:

```text
p(θ | D) = p(D | θ) p(θ) / p(D)
```

But the marginal likelihood `p(D) = ∫ p(D | θ) p(θ) dθ` is usually intractable.

**Variational inference** turns inference into optimization:

```text
q*(θ) = argmax_{q ∈ Q} ELBO(q)
```

where the **Evidence Lower BOund** is:

```text
ELBO(q) = E_q[log p(D, θ)] - E_q[log q(θ)]
        = E_q[log p(D | θ)] - KL(q(θ) || p(θ))
```

We maximize ELBO over a family of distributions `Q` (e.g., Gaussians).
When ELBO is tight, `q*(θ) ≈ p(θ | D)`.

---

## Core Concepts

### Gaussian Variational Family

The simplest variational approximation: `q(θ | μ, σ²) = N(μ, σ²)`.
Each parameter is represented by its mean `μ` and standard deviation `σ`.

### Mean-Field Approximation

Factorize the posterior as a product of independent 1-D Gaussians:

```text
q(θ) = ∏ᵢ qᵢ(θᵢ) = ∏ᵢ N(θᵢ | μᵢ, σᵢ²)
```

This is the core of **black-box variational inference (BBVI)** —
by factorizing, we reduce a high-dimensional integral to a product
of 1-D expectations.

### Natural Gradient

For exponential-family distributions, the Fisher information matrix
gives the "natural" geometry of parameter space. The natural gradient
update is:

```text
∇̃L = F(η)⁻¹ ∇L
```

For a univariate Gaussian in (μ, log σ) parameterization, the Fisher
matrix is diagonal, giving simple updates:

```text
μ     ← μ + α · σ² · ∇_μ L
log σ ← log σ + α · 0.5 · σ · ∇_σ L
```

### Fleet Variational Inference

In a fleet of agents, each agent observes local data `Dᵢ`.
Instead of each agent learning its own posterior, they share a
**global variational approximation** `q(θ)`:

```text
ELBO_fleet = Σᵢ E_q[log p(Dᵢ | θ)] + E_q[log p(θ)] - KL(q || p)
```

Each agent contributes gradients weighted by its observation count.
The result is a consensus posterior that reflects all agents' data.

---

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
si-variational-bayes = { git = "https://github.com/SuperInstance/si-variational-bayes" }
```

Or clone and build locally:

```bash
git clone https://github.com/SuperInstance/si-variational-bayes.git
cd si-variational-bayes
cargo build --release
```

---

## Quick Start

```rust
use si_variational_bayes::{GaussianVarFamily, compute_elbo};
use rand::SeedableRng;
use rand::rngs::StdRng;

fn main() {
    let mut rng = StdRng::seed_from_u64(42);

    // Approximate posterior q(θ) = N(μ, σ²)
    let q = GaussianVarFamily::new(0.0, 1.0).unwrap();

    // Prior: standard normal
    let log_prior = |t: f64| -0.5 * t * t - 0.5 * (2.0 * std::f64::consts::PI).ln();

    // Likelihood: data suggests θ ≈ 3.0
    let log_lik = |t: f64| {
        let diff = t - 3.0;
        -0.5 * diff * diff
    };

    // Compute ELBO
    let result = compute_elbo(&q, log_prior, log_lik, 100, &mut rng).unwrap();
    println!("ELBO = {:.4}", result.elbo);
    println!("E[log p(D|θ)] = {:.4}", result.expected_log_likelihood);
    println!("KL(q||p) = {:.4}", result.kl_divergence);
}
```

---

## API Overview

### Gaussian Variational Family

```rust
use si_variational_bayes::GaussianVarFamily;

// Create a Gaussian q(θ | μ=1.0, σ=2.0)
let q = GaussianVarFamily::new(1.0, 2.0).unwrap();

// Properties
assert_eq!(q.mu, 1.0);
assert_eq!(q.sigma, 2.0);
assert_eq!(q.variance(), 4.0);

// Entropy H[q] = ½ ln(2πeσ²)
let h = q.entropy();

// KL divergence to standard normal prior
let kl = q.kl_to_standard_normal();

// KL to arbitrary Gaussian prior
let kl2 = q.kl_to_prior(0.0, 1.0);

// Sample from q
use rand::SeedableRng;
use rand::rngs::StdRng;
let mut rng = StdRng::seed_from_u64(42);
let theta = q.sample(&mut rng);

// Reparameterization trick: θ = μ + σ · ε
let (theta, eps) = q.reparameterize(&mut rng);

// Log probability density
let lp = q.log_prob(theta);
```

### Mean-Field Approximation

```rust
use si_variational_bayes::{MeanFieldApprox, DiagGaussianVarFamily};

// Standard-normal mean field in 5 dimensions
let mf = MeanFieldApprox::standard_normal(5);

// From a diagonal Gaussian
let diag = DiagGaussianVarFamily::new(
    vec![1.0, 2.0, 3.0],
    vec![0.5, 1.0, 1.5],
).unwrap();
let mf = MeanFieldApprox::from_diag_gaussian(&diag);

// Sample: each coordinate independent
let mut rng = StdRng::seed_from_u64(42);
let theta = mf.sample(&mut rng);

// Log probability
let lp = mf.log_prob(&theta).unwrap();

// Entropy is additive
let h = mf.entropy();

// Convert back to diagonal Gaussian
let diag2 = mf.to_diag_gaussian().unwrap();
```

### ELBO Computation

```rust
use si_variational_bayes::{compute_elbo, GaussianVarFamily};

let q = GaussianVarFamily::new(0.0, 1.0).unwrap();
let mut rng = StdRng::seed_from_u64(42);

let result = compute_elbo(
    &q,
    |t| -0.5 * t * t,           // log prior
    |t| -0.5 * (t - 5.0).powi(2), // log likelihood
    100,                         // MC samples
    &mut rng,
).unwrap();

println!("ELBO = {}", result.elbo);
println!("Likelihood term = {}", result.expected_log_likelihood);
println!("KL = {}", result.kl_divergence);
```

### Natural Gradient

```rust
use si_variational_bayes::{NaturalGradient, GaussianVarFamily};

let q = GaussianVarFamily::new(0.0, 1.0).unwrap();
let optimizer = NaturalGradient::new(0.1).with_momentum(0.9);

// Gradients of ELBO w.r.t. μ and σ
let grad_mu = 1.0;
let grad_sigma = 0.0;

let new_q = optimizer.step(&q, grad_mu, grad_sigma).unwrap();
```

### Black-Box Variational Inference

```rust
use si_variational_bayes::{bbvi, GaussianVarFamily};

let mut rng = StdRng::seed_from_u64(42);
let init = GaussianVarFamily::new(0.0, 2.0).unwrap();

let (q, trace) = bbvi(
    init,
    |t| -0.5 * t * t,              // prior
    |t| -0.5 * (t - 3.0).powi(2),  // likelihood
    20,                             // samples per step
    30,                             // iterations
    0.05,                           // learning rate
    &mut rng,
).unwrap();

println!("Fitted μ = {:.3}", q.mu);
println!("Fitted σ = {:.3}", q.sigma);
println!("ELBO trace: {:?}", trace);
```

### Fleet Variational Inference

```rust
use si_variational_bayes::{fleet_vi, FleetAgent, GaussianVarFamily};

let mut rng = StdRng::seed_from_u64(42);

// Two agents with different local data
let agents = vec![
    FleetAgent {
        id: "agent-1".into(),
        n_observations: 10,
        local_log_likelihood: |t| {
            let diff = t - 1.0;
            -0.5 * diff * diff
        },
    },
    FleetAgent {
        id: "agent-2".into(),
        n_observations: 20,
        local_log_likelihood: |t| {
            let diff = t - 3.0;
            -0.5 * diff * diff
        },
    },
];

let result = fleet_vi(
    &agents,
    |t| -0.5 * t * t,                        // shared prior
    GaussianVarFamily::new(0.0, 1.0).unwrap(), // init
    20,                                        // samples
    50,                                        // iterations
    0.03,                                      // learning rate
    &mut rng,
).unwrap();

println!("Fleet posterior: μ={:.3} σ={:.3}",
    result.global_q.mu, result.global_q.sigma);
println!("Converged: {}", result.converged);
```

---

## Integration with SuperInstance

### si-core-c FFI Bridge

The C FFI in `si-core-c` provides low-level primitives that this crate builds on:

| Primitive | `si-core-c` | `si-variational-bayes` |
|-----------|-------------|------------------------|
| Constraint check | `constraint_check()` | Prior bounds enforcement |
| Spline interpolate | `spline_interpolate()` | ELBO path interpolation |
| Eisenstein norm | `eisenstein_norm()` | Discrete lattice for VI grid |
| Laman rigidity | `laman_is_rigid()` | Graph structure for agent network |

### si-runtime-python Bridge

Python agents can call Rust VI via PyO3 bindings:

```python
from si_variational_bayes import GaussianVarFamily, compute_elbo

q = GaussianVarFamily(mu=0.0, sigma=1.0)
result = compute_elbo(q, log_prior, log_likelihood, n_samples=100)
print(f"ELBO = {result.elbo:.4f}")
```

### Conservation Budget Integration

Variational inference consumes computational budget (η for execution):

```text
η_vi = n_samples × n_iterations × dim × cost_per_sample
```

The fleet cap ensures `η_vi < η_budget` per agent. If the budget is
exhausted, the optimizer early-stops and returns the current `q`.

### Supabase Fleet Registry

Fleet VI results can be logged to the Supabase `fleet_events` table:

```rust
let event = FleetEvent {
    agent_id: "fleet-vi".into(),
    event_type: "vi_completed".into(),
    payload: json!({
        "elbo": result.elbo_trace.last(),
        "mu": result.global_q.mu,
        "sigma": result.global_q.sigma,
        "converged": result.converged,
    }),
};
```

---

## Examples

### Example 1: Fitting a Bayesian Linear Model

```rust
use si_variational_bayes::{bbvi, GaussianVarFamily};
use rand::SeedableRng;
use rand::rngs::StdRng;

fn main() {
    let mut rng = StdRng::seed_from_u64(42);

    // Synthetic data: y = 2.5 * x + ε, ε ~ N(0, 0.5²)
    let data: Vec<(f64, f64)> = vec![
        (1.0, 2.3), (2.0, 5.1), (3.0, 7.8),
        (4.0, 9.9), (5.0, 12.4),
    ];

    let log_prior = |t: f64| -0.5 * t * t; // N(0, 1)
    let log_lik = |t: f64| {
        data.iter().map(|(x, y)| {
            let pred = t * x;
            let diff = y - pred;
            -0.5 * diff * diff / 0.25 // σ² = 0.5² = 0.25
        }).sum::<f64>()
    };

    let (q, trace) = bbvi(
        GaussianVarFamily::new(0.0, 2.0).unwrap(),
        log_prior, log_lik, 30, 40, 0.04, &mut rng,
    ).unwrap();

    println!("Posterior slope: {:.3} ± {:.3}", q.mu, q.sigma);
    println!("True slope: 2.5");
    println!("Final ELBO: {:.2}", trace.last().unwrap());
}
```

### Example 2: Fleet Consensus with Heterogeneous Data

```rust
use si_variational_bayes::{fleet_vi, FleetAgent, GaussianVarFamily};
use rand::SeedableRng;
use rand::rngs::StdRng;

fn main() {
    let mut rng = StdRng::seed_from_u64(42);

    // Agent 1: noisy sensor, 5 observations, reading ≈ 10.0
    // Agent 2: precise sensor, 50 observations, reading ≈ 12.0
    // Agent 3: medium sensor, 20 observations, reading ≈ 11.0
    let agents = vec![
        FleetAgent {
            id: "noisy-sensor".into(),
            n_observations: 5,
            local_log_likelihood: |t| {
                let diff = t - 10.0;
                -0.5 * diff * diff / 4.0 // σ² = 4.0
            },
        },
        FleetAgent {
            id: "precise-sensor".into(),
            n_observations: 50,
            local_log_likelihood: |t| {
                let diff = t - 12.0;
                -0.5 * diff * diff / 0.25 // σ² = 0.25
            },
        },
        FleetAgent {
            id: "medium-sensor".into(),
            n_observations: 20,
            local_log_likelihood: |t| {
                let diff = t - 11.0;
                -0.5 * diff * diff / 1.0 // σ² = 1.0
            },
        },
    ];

    let result = fleet_vi(
        &agents,
        |t| -0.5 * t * t, // prior centered at 0
        GaussianVarFamily::new(0.0, 5.0).unwrap(),
        20, 50, 0.02, &mut rng,
    ).unwrap();

    println!("Fleet consensus: μ={:.3} σ={:.3}",
        result.global_q.mu, result.global_q.sigma);
    println!("Converged: {}", result.converged);

    // The precise sensor dominates, so μ ≈ 11.5-12.0
    for (agent, contrib) in agents.iter().zip(&result.agent_contributions) {
        println!("  {} contribution: {:.3}", agent.id, contrib);
    }
}
```

### Example 3: Predictive Distribution

```rust
use si_variational_bayes::{predictive_monte_carlo, GaussianVarFamily};
use rand::SeedableRng;
use rand::rngs::StdRng;

fn main() {
    let mut rng = StdRng::seed_from_u64(42);
    let q = GaussianVarFamily::new(2.0, 0.5).unwrap();

    // Predict y ~ N(θ, 1) given posterior q(θ)
    let (mean, var) = predictive_monte_carlo(
        &q,
        |theta, rng| {
            let normal = rand_distr::Normal::new(theta, 1.0).unwrap();
            normal.sample(rng)
        },
        1000,
        &mut rng,
    );

    println!("Predictive mean: {:.3}", mean);
    println!("Predictive variance: {:.3}", var);
}
```

---

## Testing

Run the full test suite:

```bash
cargo test
```

Run with output:

```bash
cargo test -- --nocapture
```

Run a specific test:

```bash
cargo test bbvi_converges -- --nocapture
```

The test suite includes 32+ tests covering:

- **GaussianVarFamily**: construction, entropy, KL, sampling, reparameterization
- **DiagGaussianVarFamily**: dimension handling, log-prob, entropy, KL
- **MeanFieldApprox**: factorization, entropy additivity, round-trip to diagonal Gaussian
- **ELBO**: computation with various priors/likelihoods, zero-sample error handling
- **NaturalGradient**: step updates, mean-field steps, divergence detection
- **BBVI**: end-to-end convergence on synthetic data
- **FleetVI**: empty fleet handling, single agent, multiple agents, convergence
- **Predictive**: Monte Carlo predictive distribution
- **Integration**: end-to-end mean-field optimization, entropy monotonicity, KL monotonicity

---

## Architecture

```
si-variational-bayes/
├── Cargo.toml
├── README.md
└── src/
    └── lib.rs
        ├── Error types (VbError)
        ├── GaussianVarFamily       (univariate Gaussian q(θ|μ,σ))
        ├── DiagGaussianVarFamily   (multivariate diagonal Gaussian)
        ├── MeanFieldApprox         (factorized posterior)
        ├── ELBO computation        (Monte Carlo estimation)
        ├── NaturalGradient         (Fisher-aware optimization)
        ├── BBVI                    (black-box VI loop)
        ├── Fleet VI                (multi-agent shared posterior)
        ├── Predictive              (Monte Carlo predictive)
        └── Tests                   (32+ unit and integration tests)
```

---

## Mathematical Background

### ELBO Derivation

Starting from Jensen's inequality:

```text
log p(D) = log ∫ p(D, θ) dθ
         = log ∫ q(θ) [p(D, θ) / q(θ)] dθ
         ≥ ∫ q(θ) log [p(D, θ) / q(θ)] dθ   (Jensen)
         = E_q[log p(D, θ)] - E_q[log q(θ)]
         = ELBO(q)
```

Maximizing ELBO tightens the bound and gives the best approximation
`q*(θ)` within the variational family.

### Score-Function Gradient Estimator

For BBVI, we estimate gradients via:

```text
∇_λ ELBO = E_q[ (∇_λ log q(θ | λ)) · (log p(D, θ) - log q(θ | λ)) ]
```

This is the REINFORCE / score-function estimator. We reduce variance
by using the reparameterization trick where possible.

### Natural Gradient for Gaussians

For a Gaussian in natural parameterization, the Fisher matrix is:

```text
F = diag(1/σ², 0.5)
```

in the (μ, log σ) coordinates. The natural gradient update becomes:

```text
μ     ← μ + α · σ² · ∇_μ L
log σ ← log σ + α · 0.5 · σ · ∇_σ L
```

This accounts for the geometry of Gaussian distributions —
steps in μ are scaled by the variance, and steps in σ are
scaled by σ itself.

---

## License

MIT License — see [LICENSE](./LICENSE) for details.

---

> *"The posterior is a landscape. Variational inference finds the peak — but the fleet shares the map."*
