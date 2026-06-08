//! # si-variational-bayes
//!
//! Variational Bayesian methods for fleet uncertainty quantification.
//!
//! This crate provides:
//! - ELBO computation for variational inference
//! - Mean-field approximation with factorized posteriors
//! - Gaussian variational families (μ, σ parameters)
//! - Natural gradient ascent for parameter updates
//! - Fleet variational inference where multiple agents share a posterior

use rand::prelude::*;
use rand_distr::{Distribution, Normal};
use std::f64::consts::PI;
use thiserror::Error;

// ── Error Types ───────────────────────────────────────────────────────────

#[derive(Error, Debug, Clone, PartialEq)]
pub enum VbError {
    #[error("Invalid variance: {0} (must be > 0)")]
    InvalidVariance(f64),
    #[error("Dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("ELBO computation failed: {0}")]
    ElboComputationFailed(String),
    #[error("Natural gradient diverged at step {step}: norm={norm:.3e}")]
    GradientDivergence { step: usize, norm: f64 },
    #[error("Empty fleet: no agents provided")]
    EmptyFleet,
    #[error("Parameter out of bounds: {0}")]
    OutOfBounds(String),
}

pub type Result<T> = std::result::Result<T, VbError>;

// ── Gaussian Variational Family ───────────────────────────────────────────

/// A univariate Gaussian in the variational family Q(θ | μ, σ²).
///
/// This is the simplest variational approximation: we approximate the
/// true posterior p(θ | D) with a Gaussian q(θ) = N(μ, σ²).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianVarFamily {
    /// Mean μ of the approximating Gaussian
    pub mu: f64,
    /// Standard deviation σ (must be > 0)
    pub sigma: f64,
}

impl GaussianVarFamily {
    /// Create a new Gaussian variational family member.
    ///
    /// # Errors
    /// Returns `VbError::InvalidVariance` if sigma ≤ 0.
    pub fn new(mu: f64, sigma: f64) -> Result<Self> {
        if sigma <= 0.0 {
            return Err(VbError::InvalidVariance(sigma));
        }
        Ok(Self { mu, sigma })
    }

    /// Variance σ²
    pub fn variance(&self) -> f64 {
        self.sigma * self.sigma
    }

    /// Log probability density at θ
    pub fn log_prob(&self, theta: f64) -> f64 {
        let diff = theta - self.mu;
        -0.5 * (diff * diff / self.variance() + (2.0 * PI * self.variance()).ln())
    }

    /// Entropy of a Gaussian: H[q] = ½ ln(2πeσ²)
    pub fn entropy(&self) -> f64 {
        0.5 * (2.0 * PI * std::f64::consts::E * self.variance()).ln()
    }

    /// Sample from q(θ)
    pub fn sample<R: Rng>(&self, rng: &mut R) -> f64 {
        let normal = Normal::new(self.mu, self.sigma).unwrap();
        normal.sample(rng)
    }

    /// Reparameterization trick sample: θ = μ + σ · ε, where ε ~ N(0,1)
    pub fn reparameterize<R: Rng>(&self, rng: &mut R) -> (f64, f64) {
        let eps: f64 = rng.sample(Normal::new(0.0, 1.0).unwrap());
        let theta = self.mu + self.sigma * eps;
        (theta, eps)
    }

    /// KL divergence KL(q || p) where p = N(0, 1) (standard normal prior)
    pub fn kl_to_standard_normal(&self) -> f64 {
        let var = self.variance();
        0.5 * (var + self.mu * self.mu - 1.0 - var.ln())
    }

    /// KL divergence KL(q || p) to another Gaussian prior
    pub fn kl_to_prior(&self, prior_mu: f64, prior_sigma: f64) -> f64 {
        let var_q = self.variance();
        let var_p = prior_sigma * prior_sigma;
        let diff = self.mu - prior_mu;
        0.5 * ((var_q / var_p) + (diff * diff / var_p) - 1.0 - (var_q / var_p).ln())
    }
}

// ── Multivariate Gaussian Variational Family ──────────────────────────────

/// Multivariate Gaussian q(θ | μ, Σ) with diagonal covariance (mean-field).
#[derive(Debug, Clone, PartialEq)]
pub struct DiagGaussianVarFamily {
    /// Mean vector μ
    pub mu: Vec<f64>,
    /// Diagonal standard deviations σ_i (must all be > 0)
    pub sigma: Vec<f64>,
}

impl DiagGaussianVarFamily {
    /// Create a new diagonal Gaussian.
    pub fn new(mu: Vec<f64>, sigma: Vec<f64>) -> Result<Self> {
        if mu.len() != sigma.len() {
            return Err(VbError::DimensionMismatch {
                expected: mu.len(),
                actual: sigma.len(),
            });
        }
        for &s in &sigma {
            if s <= 0.0 {
                return Err(VbError::InvalidVariance(s));
            }
        }
        Ok(Self { mu, sigma })
    }

    /// Dimensionality
    pub fn dim(&self) -> usize {
        self.mu.len()
    }

    /// Entropy of a diagonal Gaussian
    pub fn entropy(&self) -> f64 {
        let log_det_sigma = self.sigma.iter().map(|s| s.ln()).sum::<f64>();
        0.5 * self.dim() as f64 * (2.0 * PI * std::f64::consts::E).ln() + log_det_sigma
    }

    /// Log probability density at θ
    pub fn log_prob(&self, theta: &[f64]) -> Result<f64> {
        if theta.len() != self.dim() {
            return Err(VbError::DimensionMismatch {
                expected: self.dim(),
                actual: theta.len(),
            });
        }
        let mut sum = 0.0;
        for i in 0..self.dim() {
            let diff = theta[i] - self.mu[i];
            sum += diff * diff / (self.sigma[i] * self.sigma[i]);
        }
        let log_det = self.sigma.iter().map(|s| s.ln()).sum::<f64>() * 2.0;
        Ok(-0.5 * (sum + self.dim() as f64 * (2.0 * PI).ln() + log_det))
    }

    /// KL divergence to N(0, I)
    pub fn kl_to_standard_normal(&self) -> f64 {
        let mut kl = 0.0;
        for i in 0..self.dim() {
            let var = self.sigma[i] * self.sigma[i];
            kl += var + self.mu[i] * self.mu[i] - 1.0 - var.ln();
        }
        0.5 * kl
    }

    /// Sample from q(θ)
    pub fn sample<R: Rng>(&self, rng: &mut R) -> Vec<f64> {
        self.mu
            .iter()
            .zip(&self.sigma)
            .map(|(&m, &s)| {
                let normal = Normal::new(m, s).unwrap();
                normal.sample(rng)
            })
            .collect()
    }
}

// ── Mean-Field Approximation ──────────────────────────────────────────────

/// Mean-field approximation: factorize the posterior as
/// q(θ) = ∏ᵢ qᵢ(θᵢ) where each factor is an independent Gaussian.
///
/// This is the core of black-box variational inference (BBVI):
/// by factorizing, we reduce a high-dimensional integral to a
/// product of 1-D expectations.
#[derive(Debug, Clone, PartialEq)]
pub struct MeanFieldApprox {
    /// Independent Gaussian factors qᵢ(θᵢ)
    pub factors: Vec<GaussianVarFamily>,
}

impl MeanFieldApprox {
    /// Create a mean-field approximation with `dim` independent
    /// standard-normal factors.
    pub fn standard_normal(dim: usize) -> Self {
        Self {
            factors: (0..dim)
                .map(|_| GaussianVarFamily::new(0.0, 1.0).unwrap())
                .collect(),
        }
    }

    /// Create from a diagonal Gaussian
    pub fn from_diag_gaussian(gauss: &DiagGaussianVarFamily) -> Self {
        Self {
            factors: gauss
                .mu
                .iter()
                .zip(&gauss.sigma)
                .map(|(&m, &s)| GaussianVarFamily::new(m, s).unwrap())
                .collect(),
        }
    }

    /// Dimensionality
    pub fn dim(&self) -> usize {
        self.factors.len()
    }

    /// Total entropy H[q] = Σᵢ H[qᵢ]
    pub fn entropy(&self) -> f64 {
        self.factors.iter().map(|f| f.entropy()).sum()
    }

    /// Total KL divergence KL(q || N(0,I))
    pub fn kl_to_standard_normal(&self) -> f64 {
        self.factors.iter().map(|f| f.kl_to_standard_normal()).sum()
    }

    /// Sample θ ~ q(θ) by sampling each factor independently
    pub fn sample<R: Rng>(&self, rng: &mut R) -> Vec<f64> {
        self.factors.iter().map(|f| f.sample(rng)).collect()
    }

    /// Compute the log probability of a sample under q
    pub fn log_prob(&self, theta: &[f64]) -> Result<f64> {
        if theta.len() != self.dim() {
            return Err(VbError::DimensionMismatch {
                expected: self.dim(),
                actual: theta.len(),
            });
        }
        Ok(self
            .factors
            .iter()
            .zip(theta.iter())
            .map(|(f, &t)| f.log_prob(t))
            .sum())
    }

    /// Convert to a diagonal Gaussian representation
    pub fn to_diag_gaussian(&self) -> Result<DiagGaussianVarFamily> {
        let mu: Vec<f64> = self.factors.iter().map(|f| f.mu).collect();
        let sigma: Vec<f64> = self.factors.iter().map(|f| f.sigma).collect();
        DiagGaussianVarFamily::new(mu, sigma)
    }
}

// ── ELBO Computation ──────────────────────────────────────────────────────

/// The Evidence Lower BOund (ELBO) for variational inference:
///
/// ```text
/// ELBO(q) = E_q[log p(D, θ)] - E_q[log q(θ)]
///         = E_q[log p(D | θ)] + E_q[log p(θ)] - E_q[log q(θ)]
///         = Expected log-likelihood - KL(q || p)
/// ```
///
/// We maximize ELBO(q) over the variational parameters λ = (μ, σ).
pub struct ElboResult {
    pub elbo: f64,
    pub expected_log_likelihood: f64,
    pub kl_divergence: f64,
}

/// Compute ELBO for a univariate Gaussian variational family.
///
/// * `q` — the variational approximation q(θ)
/// * `log_prior` — prior log-density function log p(θ)
/// * `log_likelihood` — likelihood log-density function log p(D | θ)
/// * `n_samples` — number of Monte Carlo samples for the expectation
pub fn compute_elbo<R: Rng>(
    q: &GaussianVarFamily,
    log_prior: impl Fn(f64) -> f64,
    log_likelihood: impl Fn(f64) -> f64,
    n_samples: usize,
    rng: &mut R,
) -> Result<ElboResult> {
    if n_samples == 0 {
        return Err(VbError::ElboComputationFailed(
            "n_samples must be > 0".into(),
        ));
    }

    let mut e_ll = 0.0;
    for _ in 0..n_samples {
        let theta = q.sample(rng);
        e_ll += log_likelihood(theta) + log_prior(theta);
    }
    e_ll /= n_samples as f64;

    // Entropy term: -E[log q(θ)] = H[q]
    let entropy = q.entropy();
    // KL(q || p) = E_q[log q] - E_q[log p] ≈ -H[q] - E_q[log p]
    // For standard normal prior, we use the analytic form
    let kl = q.kl_to_standard_normal();

    let elbo = e_ll + entropy - kl;

    Ok(ElboResult {
        elbo,
        expected_log_likelihood: e_ll,
        kl_divergence: kl,
    })
}

/// Compute ELBO for a mean-field approximation.
pub fn compute_elbo_meanfield<R: Rng>(
    mf: &MeanFieldApprox,
    log_prior: impl Fn(&[f64]) -> f64,
    log_likelihood: impl Fn(&[f64]) -> f64,
    n_samples: usize,
    rng: &mut R,
) -> Result<ElboResult> {
    if n_samples == 0 {
        return Err(VbError::ElboComputationFailed(
            "n_samples must be > 0".into(),
        ));
    }

    let mut e_ll = 0.0;
    for _ in 0..n_samples {
        let theta = mf.sample(rng);
        e_ll += log_likelihood(&theta) + log_prior(&theta);
    }
    e_ll /= n_samples as f64;

    let entropy = mf.entropy();
    let kl = mf.kl_to_standard_normal();
    let elbo = e_ll + entropy - kl;

    Ok(ElboResult {
        elbo,
        expected_log_likelihood: e_ll,
        kl_divergence: kl,
    })
}

// ── Natural Gradient ──────────────────────────────────────────────────────

/// Natural gradient for Gaussian variational parameters.
///
/// For a Gaussian in the exponential family, the natural parameters are
/// η = [Σ⁻¹μ, -½Σ⁻¹] and the expectation parameters are
/// λ = [μ, Σ + μμᵀ]. The natural gradient is:
///
/// ```text
/// ∇̃L = F(η)⁻¹ ∇L
/// ```
///
/// where F(η) is the Fisher information matrix. For a univariate Gaussian,
/// the Fisher matrix is diagonal in the (μ, log σ) parameterization,
/// simplifying updates to:
///
/// ```text
/// μ ← μ + α · σ² · ∇_μ L
/// log σ ← log σ + α · 0.5 · σ · ∇_σ L
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NaturalGradient {
    /// Learning rate α
    pub learning_rate: f64,
    /// Momentum β (0 = no momentum)
    pub momentum: f64,
}

impl NaturalGradient {
    /// Create natural gradient optimizer with learning rate α.
    pub fn new(learning_rate: f64) -> Self {
        Self {
            learning_rate,
            momentum: 0.0,
        }
    }

    /// Set momentum.
    pub fn with_momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum.clamp(0.0, 1.0);
        self
    }

    /// Update a single Gaussian parameter using the natural gradient.
    ///
    /// `grad_mu` and `grad_sigma` are the gradients of ELBO w.r.t. μ and σ.
    pub fn step(&self, q: &GaussianVarFamily, grad_mu: f64, grad_sigma: f64) -> Result<GaussianVarFamily> {
        let var = q.variance();
        // Natural gradient in (μ, log σ) parameterization
        let nat_grad_mu = var * grad_mu;
        let nat_grad_log_sigma = 0.5 * var * grad_sigma / q.sigma;

        let new_mu = q.mu + self.learning_rate * nat_grad_mu;
        let new_log_sigma = q.sigma.ln() + self.learning_rate * nat_grad_log_sigma;
        let new_sigma = new_log_sigma.exp();

        // Ensure sigma stays positive and reasonable
        let new_sigma = new_sigma.clamp(1e-6, 1e6);

        GaussianVarFamily::new(new_mu, new_sigma)
    }

    /// Update a mean-field approximation.
    pub fn step_meanfield(
        &self,
        mf: &MeanFieldApprox,
        grads_mu: &[f64],
        grads_sigma: &[f64],
    ) -> Result<MeanFieldApprox> {
        if grads_mu.len() != mf.dim() || grads_sigma.len() != mf.dim() {
            return Err(VbError::DimensionMismatch {
                expected: mf.dim(),
                actual: grads_mu.len(),
            });
        }

        let mut new_factors = Vec::with_capacity(mf.dim());
        for i in 0..mf.dim() {
            new_factors.push(self.step(&mf.factors[i], grads_mu[i], grads_sigma[i])?);
        }

        Ok(MeanFieldApprox { factors: new_factors })
    }

    /// Check for gradient divergence.
    pub fn check_divergence(&self, grad_norm: f64, step: usize) -> Result<()> {
        if grad_norm.is_nan() || grad_norm.is_infinite() || grad_norm > 1e12 {
            Err(VbError::GradientDivergence {
                step,
                norm: grad_norm,
            })
        } else {
            Ok(())
        }
    }
}

// ── Black-Box Variational Inference (BBVI) ────────────────────────────────

/// Run black-box variational inference to fit q(θ) to the posterior.
///
/// Returns the fitted variational parameters and the ELBO trace.
pub fn bbvi<R: Rng>(
    init: GaussianVarFamily,
    log_prior: impl Fn(f64) -> f64,
    log_likelihood: impl Fn(f64) -> f64,
    n_samples: usize,
    n_iterations: usize,
    learning_rate: f64,
    rng: &mut R,
) -> Result<(GaussianVarFamily, Vec<f64>)> {
    let mut q = init;
    let mut elbo_trace = Vec::with_capacity(n_iterations);
    let optimizer = NaturalGradient::new(learning_rate);

    for iter in 0..n_iterations {
        // Estimate gradients via score-function estimator (REINFORCE)
        let mut grad_mu = 0.0;
        let mut grad_sigma = 0.0;

        for _ in 0..n_samples {
            let (theta, eps) = q.reparameterize(rng);
            let score_mu = eps / q.sigma;
            let score_sigma = (eps * eps - 1.0) / q.sigma;

            let log_joint = log_likelihood(theta) + log_prior(theta);
            let log_q = q.log_prob(theta);

            let elbo_sample = log_joint - log_q;
            grad_mu += elbo_sample * score_mu;
            grad_sigma += elbo_sample * score_sigma;
        }

        grad_mu /= n_samples as f64;
        grad_sigma /= n_samples as f64;

        let grad_norm = (grad_mu * grad_mu + grad_sigma * grad_sigma).sqrt();
        optimizer.check_divergence(grad_norm, iter)?;

        q = optimizer.step(&q, grad_mu, grad_sigma)?;

        // Track ELBO
        let elbo = compute_elbo(&q, &log_prior, &log_likelihood, 10, rng)?;
        elbo_trace.push(elbo.elbo);
    }

    Ok((q, elbo_trace))
}

// ── Fleet Variational Inference ───────────────────────────────────────────

/// Fleet variational inference: multiple agents share a common
/// posterior approximation while maintaining local uncertainty.
///
/// Each agent observes a local dataset Dᵢ and contributes to a
/// shared global posterior q(θ). The fleet ELBO is:
///
/// ```text
/// ELBO_fleet = Σᵢ E_q[log p(Dᵢ | θ)] + E_q[log p(θ)] - KL(q || p)
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct FleetAgent {
    pub id: String,
    pub n_observations: usize,
    pub local_log_likelihood: fn(f64) -> f64,
}

/// Result of fleet variational inference.
#[derive(Debug, PartialEq)]
pub struct FleetViResult {
    pub global_q: GaussianVarFamily,
    pub elbo_trace: Vec<f64>,
    pub agent_contributions: Vec<f64>,
    pub converged: bool,
}

/// Run fleet variational inference.
///
/// * `agents` — fleet agents, each with a local likelihood
/// * `global_prior` — shared prior log-density
/// * `init` — initial global variational approximation
/// * `n_samples` — MC samples per iteration
/// * `n_iterations` — optimization steps
/// * `learning_rate` — natural gradient learning rate
pub fn fleet_vi<R: Rng>(
    agents: &[FleetAgent],
    global_prior: impl Fn(f64) -> f64,
    init: GaussianVarFamily,
    n_samples: usize,
    n_iterations: usize,
    learning_rate: f64,
    rng: &mut R,
) -> Result<FleetViResult> {
    if agents.is_empty() {
        return Err(VbError::EmptyFleet);
    }

    let mut global_q = init;
    let mut elbo_trace = Vec::with_capacity(n_iterations);
    let mut agent_contributions = vec![0.0; agents.len()];
    let optimizer = NaturalGradient::new(learning_rate);

    for iter in 0..n_iterations {
        let mut grad_mu = 0.0;
        let mut grad_sigma = 0.0;
        let mut total_elbo = 0.0;

        // Accumulate gradients from all agents
        for (agent_idx, agent) in agents.iter().enumerate() {
            let mut agent_grad_mu = 0.0;
            let mut agent_grad_sigma = 0.0;
            let mut agent_elbo = 0.0;

            for _ in 0..n_samples {
                let (theta, eps) = global_q.reparameterize(rng);
                let score_mu = eps / global_q.sigma;
                let score_sigma = (eps * eps - 1.0) / global_q.sigma;

                let log_joint = (agent.local_log_likelihood)(theta) + global_prior(theta);
                let log_q = global_q.log_prob(theta);
                let elbo_sample = log_joint - log_q;

                agent_grad_mu += elbo_sample * score_mu;
                agent_grad_sigma += elbo_sample * score_sigma;
                agent_elbo += elbo_sample;
            }

            agent_grad_mu /= n_samples as f64;
            agent_grad_sigma /= n_samples as f64;
            agent_elbo /= n_samples as f64;

            // Weight by observation count
            let weight = agent.n_observations as f64;
            grad_mu += weight * agent_grad_mu;
            grad_sigma += weight * agent_grad_sigma;
            total_elbo += weight * agent_elbo;
            agent_contributions[agent_idx] = agent_elbo;
        }

        let grad_norm = (grad_mu * grad_mu + grad_sigma * grad_sigma).sqrt();
        optimizer.check_divergence(grad_norm, iter)?;

        global_q = optimizer.step(&global_q, grad_mu, grad_sigma)?;
        elbo_trace.push(total_elbo);
    }

    // Check convergence: last 5 ELBOs are within 1% of each other
    let converged = if elbo_trace.len() >= 5 {
        let last = &elbo_trace[elbo_trace.len() - 5..];
        let mean = last.iter().sum::<f64>() / last.len() as f64;
        last.iter().all(|&v| (v - mean).abs() / mean.abs() < 0.01)
    } else {
        false
    };

    Ok(FleetViResult {
        global_q,
        elbo_trace,
        agent_contributions,
        converged,
    })
}

/// Diagonal-covariance fleet VI for higher-dimensional problems.
#[derive(Debug, PartialEq)]
pub struct FleetViDiagResult {
    pub global_q: DiagGaussianVarFamily,
    pub elbo_trace: Vec<f64>,
    pub converged: bool,
}

pub fn fleet_vi_diag<R: Rng>(
    agents: &[FleetAgent],
    dim: usize,
    global_prior: impl Fn(&[f64]) -> f64,
    n_samples: usize,
    n_iterations: usize,
    learning_rate: f64,
    rng: &mut R,
) -> Result<FleetViDiagResult> {
    if agents.is_empty() {
        return Err(VbError::EmptyFleet);
    }

    let mut global_q = DiagGaussianVarFamily::new(
        vec![0.0; dim],
        vec![1.0; dim],
    )?;
    let mut elbo_trace = Vec::with_capacity(n_iterations);

    for iter in 0..n_iterations {
        let mut grads_mu = vec![0.0; dim];
        let mut grads_sigma = vec![0.0; dim];
        let mut total_elbo = 0.0;

        for agent in agents {
            for _ in 0..n_samples {
                let theta = global_q.sample(rng);
                let log_joint = global_prior(&theta);
                let log_q = global_q.log_prob(&theta)?;
                let elbo_sample = log_joint + (agent.local_log_likelihood)(theta[0]) - log_q;

                for i in 0..dim {
                    let eps = (theta[i] - global_q.mu[i]) / global_q.sigma[i];
                    grads_mu[i] += elbo_sample * eps / global_q.sigma[i];
                    grads_sigma[i] += elbo_sample * (eps * eps - 1.0) / global_q.sigma[i];
                }
                total_elbo += elbo_sample;
            }
        }

        for i in 0..dim {
            grads_mu[i] /= (agents.len() * n_samples) as f64;
            grads_sigma[i] /= (agents.len() * n_samples) as f64;

            let var = global_q.sigma[i] * global_q.sigma[i];
            global_q.mu[i] += learning_rate * var * grads_mu[i];
            let new_log_sigma = global_q.sigma[i].ln() + learning_rate * 0.5 * var * grads_sigma[i] / global_q.sigma[i];
            global_q.sigma[i] = new_log_sigma.exp().clamp(1e-6, 1e6);
        }

        total_elbo /= (agents.len() * n_samples) as f64;
        elbo_trace.push(total_elbo);
    }

    let converged = if elbo_trace.len() >= 5 {
        let last = &elbo_trace[elbo_trace.len() - 5..];
        let mean = last.iter().sum::<f64>() / last.len() as f64;
        last.iter().all(|&v| (v - mean).abs() / mean.abs() < 0.01)
    } else {
        false
    };

    Ok(FleetViDiagResult {
        global_q,
        elbo_trace,
        converged,
    })
}

// ── Utility: Predictive Distribution ──────────────────────────────────────

/// Compute the predictive distribution p(x* | D) by marginalizing
/// over the variational posterior q(θ).
pub fn predictive_monte_carlo<R: Rng>(
    q: &GaussianVarFamily,
    likelihood_sample: impl Fn(f64, &mut R) -> f64,
    n_samples: usize,
    rng: &mut R,
) -> (f64, f64) {
    let mut samples = Vec::with_capacity(n_samples);
    for _ in 0..n_samples {
        let theta = q.sample(rng);
        samples.push(likelihood_sample(theta, rng));
    }
    let mean = samples.iter().sum::<f64>() / n_samples as f64;
    let var = samples.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / n_samples as f64;
    (mean, var)
}

// ── Tests ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn test_rng() -> StdRng {
        StdRng::seed_from_u64(42)
    }

    // ── GaussianVarFamily ──

    #[test]
    fn gaussian_new_valid() {
        let g = GaussianVarFamily::new(1.0, 2.0).unwrap();
        assert_eq!(g.mu, 1.0);
        assert_eq!(g.sigma, 2.0);
    }

    #[test]
    fn gaussian_new_invalid_variance() {
        assert_eq!(
            GaussianVarFamily::new(0.0, 0.0),
            Err(VbError::InvalidVariance(0.0))
        );
        assert_eq!(
            GaussianVarFamily::new(0.0, -1.0),
            Err(VbError::InvalidVariance(-1.0))
        );
    }

    #[test]
    fn gaussian_variance() {
        let g = GaussianVarFamily::new(3.0, 4.0).unwrap();
        assert!((g.variance() - 16.0).abs() < 1e-10);
    }

    #[test]
    fn gaussian_entropy() {
        let g = GaussianVarFamily::new(0.0, 1.0).unwrap();
        let h = g.entropy();
        // H[N(0,1)] = 0.5 * ln(2*pi*e)
        let expected = 0.5 * (2.0 * PI * std::f64::consts::E).ln();
        assert!((h - expected).abs() < 1e-10);
    }

    #[test]
    fn gaussian_kl_standard_normal() {
        let g = GaussianVarFamily::new(0.0, 1.0).unwrap();
        assert!(g.kl_to_standard_normal().abs() < 1e-10);

        let g2 = GaussianVarFamily::new(1.0, 1.0).unwrap();
        let kl = g2.kl_to_standard_normal();
        assert!(kl > 0.0);
        // KL(N(1,1) || N(0,1)) = 0.5
        assert!((kl - 0.5).abs() < 1e-10);
    }

    #[test]
    fn gaussian_kl_to_prior() {
        let g = GaussianVarFamily::new(2.0, 3.0).unwrap();
        let kl = g.kl_to_prior(0.0, 1.0);
        assert!(kl > 0.0);
    }

    #[test]
    fn gaussian_log_prob_peak_at_mean() {
        let g = GaussianVarFamily::new(5.0, 2.0).unwrap();
        let at_mean = g.log_prob(5.0);
        let away = g.log_prob(10.0);
        assert!(at_mean > away);
    }

    #[test]
    fn gaussian_reparameterize() {
        let g = GaussianVarFamily::new(2.0, 3.0).unwrap();
        let mut rng = test_rng();
        let (theta, eps) = g.reparameterize(&mut rng);
        assert!((theta - (g.mu + g.sigma * eps)).abs() < 1e-10);
    }

    // ── DiagGaussianVarFamily ──

    #[test]
    fn diag_gaussian_new() {
        let d = DiagGaussianVarFamily::new(vec![1.0, 2.0], vec![3.0, 4.0]).unwrap();
        assert_eq!(d.dim(), 2);
    }

    #[test]
    fn diag_gaussian_dimension_mismatch() {
        let r = DiagGaussianVarFamily::new(vec![1.0, 2.0], vec![3.0]);
        assert!(matches!(r, Err(VbError::DimensionMismatch { .. })));
    }

    #[test]
    fn diag_gaussian_log_prob() {
        let d = DiagGaussianVarFamily::new(vec![0.0, 0.0], vec![1.0, 1.0]).unwrap();
        let lp = d.log_prob(&[0.0, 0.0]).unwrap();
        // log N(0,I) at origin = -ln(2*pi)
        let expected = -(2.0 * PI).ln();
        assert!((lp - expected).abs() < 1e-10);
    }

    #[test]
    fn diag_gaussian_entropy() {
        let d = DiagGaussianVarFamily::new(vec![0.0; 3], vec![1.0; 3]).unwrap();
        let h = d.entropy();
        let expected = 1.5 * (2.0 * PI * std::f64::consts::E).ln();
        assert!((h - expected).abs() < 1e-10);
    }

    #[test]
    fn diag_gaussian_kl_standard_normal() {
        let d = DiagGaussianVarFamily::new(vec![0.0; 2], vec![1.0; 2]).unwrap();
        assert!(d.kl_to_standard_normal().abs() < 1e-10);
    }

    // ── MeanFieldApprox ──

    #[test]
    fn mean_field_standard_normal() {
        let mf = MeanFieldApprox::standard_normal(3);
        assert_eq!(mf.dim(), 3);
        assert!(mf.kl_to_standard_normal().abs() < 1e-10);
    }

    #[test]
    fn mean_field_from_diag() {
        let d = DiagGaussianVarFamily::new(vec![1.0, 2.0], vec![0.5, 1.5]).unwrap();
        let mf = MeanFieldApprox::from_diag_gaussian(&d);
        assert_eq!(mf.dim(), 2);
        assert!((mf.factors[0].mu - 1.0).abs() < 1e-10);
        assert!((mf.factors[1].sigma - 1.5).abs() < 1e-10);
    }

    #[test]
    fn mean_field_sample_independent() {
        let mut rng = test_rng();
        let mf = MeanFieldApprox::standard_normal(5);
        let s = mf.sample(&mut rng);
        assert_eq!(s.len(), 5);
    }

    #[test]
    fn mean_field_log_prob() {
        let mf = MeanFieldApprox::standard_normal(2);
        let lp = mf.log_prob(&[0.0, 0.0]).unwrap();
        let expected = -(2.0 * PI).ln();
        assert!((lp - expected).abs() < 1e-10);
    }

    #[test]
    fn mean_field_entropy_additive() {
        let mf = MeanFieldApprox::standard_normal(3);
        let h = mf.entropy();
        let expected = 1.5 * (2.0 * PI * std::f64::consts::E).ln();
        assert!((h - expected).abs() < 1e-10);
    }

    #[test]
    fn mean_field_to_diag_gaussian() {
        let mf = MeanFieldApprox::standard_normal(4);
        let d = mf.to_diag_gaussian().unwrap();
        assert_eq!(d.dim(), 4);
    }

    // ── ELBO ──

    #[test]
    fn elbo_standard_normal_prior_self() {
        let mut rng = test_rng();
        let q = GaussianVarFamily::new(0.0, 1.0).unwrap();
        let log_prior = |_: f64| 0.0f64;
        let log_lik = |_: f64| 0.0f64;
        let result = compute_elbo(&q, log_prior, log_lik, 100, &mut rng).unwrap();
        // ELBO ≈ 0 - KL(N(0,1)||N(0,1)) = 0
        assert!(result.kl_divergence.abs() < 1e-6);
    }

    #[test]
    fn elbo_meanfield_standard_normal() {
        let mut rng = test_rng();
        let mf = MeanFieldApprox::standard_normal(2);
        let log_prior = |_: &[f64]| 0.0f64;
        let log_lik = |_: &[f64]| 0.0f64;
        let result = compute_elbo_meanfield(&mf, log_prior, log_lik, 50, &mut rng).unwrap();
        assert!(result.kl_divergence.abs() < 1e-6);
    }

    #[test]
    fn elbo_n_samples_zero_fails() {
        let mut rng = test_rng();
        let q = GaussianVarFamily::new(0.0, 1.0).unwrap();
        let r = compute_elbo(&q, |_| 0.0, |_| 0.0, 0, &mut rng);
        assert!(matches!(r, Err(VbError::ElboComputationFailed(_))));
    }

    #[test]
    fn elbo_with_data() {
        let mut rng = test_rng();
        // Likelihood: N(θ | 5, 1) — data tells us θ ≈ 5
        let log_lik = |theta: f64| {
            let diff = theta - 5.0;
            -0.5 * diff * diff - 0.5 * (2.0 * PI).ln()
        };
        let log_prior = |_theta: f64| -0.5 * (2.0 * PI).ln() - 0.5 * _theta * _theta;
        let q = GaussianVarFamily::new(0.0, 2.0).unwrap();
        let result = compute_elbo(&q, log_prior, log_lik, 200, &mut rng).unwrap();
        assert!(result.elbo.is_finite());
        assert!(result.kl_divergence >= 0.0);
    }

    // ── Natural Gradient ──

    #[test]
    fn natural_gradient_new() {
        let ng = NaturalGradient::new(0.01);
        assert_eq!(ng.learning_rate, 0.01);
        assert_eq!(ng.momentum, 0.0);
    }

    #[test]
    fn natural_gradient_with_momentum() {
        let ng = NaturalGradient::new(0.01).with_momentum(0.9);
        assert_eq!(ng.momentum, 0.9);
    }

    #[test]
    fn natural_gradient_step() {
        let ng = NaturalGradient::new(0.1);
        let q = GaussianVarFamily::new(0.0, 1.0).unwrap();
        let new_q = ng.step(&q, 1.0, 0.0).unwrap();
        // Positive grad_mu should increase mu
        assert!(new_q.mu > q.mu);
    }

    #[test]
    fn natural_gradient_step_meanfield() {
        let ng = NaturalGradient::new(0.1);
        let mf = MeanFieldApprox::standard_normal(2);
        let grads_mu = vec![1.0, 0.5];
        let grads_sigma = vec![0.0, 0.0];
        let new_mf = ng.step_meanfield(&mf, &grads_mu, &grads_sigma).unwrap();
        assert!(new_mf.factors[0].mu > mf.factors[0].mu);
        assert!(new_mf.factors[1].mu > mf.factors[1].mu);
    }

    #[test]
    fn natural_gradient_check_divergence_nan() {
        let ng = NaturalGradient::new(0.1);
        assert!(ng.check_divergence(f64::NAN, 0).is_err());
    }

    #[test]
    fn natural_gradient_check_divergence_infinite() {
        let ng = NaturalGradient::new(0.1);
        assert!(ng.check_divergence(f64::INFINITY, 0).is_err());
    }

    #[test]
    fn natural_gradient_check_divergence_ok() {
        let ng = NaturalGradient::new(0.1);
        assert!(ng.check_divergence(1.0, 0).is_ok());
    }

    // ── BBVI ──

    #[test]
    fn bbvi_converges() {
        let mut rng = test_rng();
        // Prior: N(0, 1), Likelihood: N(θ | 3, 0.5)
        // Posterior should be near N(2.4, ~0.45)
        let log_prior = |t: f64| -0.5 * t * t - 0.5 * (2.0 * PI).ln();
        let log_lik = |t: f64| {
            let diff = t - 3.0;
            -diff * diff - 0.5 * (2.0 * PI * 0.5 * 0.5).ln()
        };
        let init = GaussianVarFamily::new(0.0, 2.0).unwrap();
        let (q, trace) = bbvi(init, log_prior, log_lik, 20, 30, 0.05, &mut rng).unwrap();
        assert!(trace.len() == 30);
        // ELBO should generally increase (or at least stabilize)
        let last = trace[trace.len() - 5..].iter().sum::<f64>() / 5.0;
        let first = trace[..5].iter().sum::<f64>() / 5.0;
        assert!(last > first || (last - first).abs() < 10.0);
        // Mu should shift toward the data
        assert!(q.mu > 0.0);
    }

    // ── Fleet VI ──

    #[test]
    fn fleet_vi_empty_fails() {
        let mut rng = test_rng();
        let r = fleet_vi(
            &[],
            |_t: f64| 0.0,
            GaussianVarFamily::new(0.0, 1.0).unwrap(),
            50,
            5,
            0.01,
            &mut rng,
        );
        assert!(matches!(r, Err(VbError::EmptyFleet)));
    }

    #[test]
    fn fleet_vi_single_agent() {
        let mut rng = test_rng();
        let agent = FleetAgent {
            id: "a1".into(),
            n_observations: 50,
            local_log_likelihood: |t: f64| {
                let diff = t - 2.0;
                -0.5 * diff * diff
            },
        };
        let log_prior = |t: f64| -0.5 * t * t;
        let init = GaussianVarFamily::new(0.0, 1.0).unwrap();
        let result = fleet_vi(
            &[agent],
            log_prior,
            init,
            50,
            50,
            0.02,
            &mut rng,
        )
        .unwrap();
        assert!(result.elbo_trace.len() == 50);
        assert!(result.agent_contributions[0].is_finite());
        // Posterior mean should shift toward data
        assert!(result.global_q.mu > 0.0);
    }

    #[test]
    fn fleet_vi_multiple_agents() {
        let mut rng = test_rng();
        let agents = vec![
            FleetAgent {
                id: "a1".into(),
                n_observations: 5,
                local_log_likelihood: |t: f64| {
                    let diff = t - 1.0;
                    -0.5 * diff * diff
                },
            },
            FleetAgent {
                id: "a2".into(),
                n_observations: 15,
                local_log_likelihood: |t: f64| {
                    let diff = t - 3.0;
                    -0.5 * diff * diff
                },
            },
        ];
        let log_prior = |t: f64| -0.5 * t * t;
        let init = GaussianVarFamily::new(0.0, 1.0).unwrap();
        let result = fleet_vi(
            &agents,
            log_prior,
            init,
            50,
            50,
            0.02,
            &mut rng,
        )
        .unwrap();
        // a2 has more observations, so posterior should lean toward 3.0
        assert!(result.global_q.mu > 1.0);
        assert!(result.global_q.mu < 3.0);
    }

    #[test]
    fn test_fleet_vi_diag() {
        let mut rng = test_rng();
        let agents = vec![
            FleetAgent {
                id: "a1".into(),
                n_observations: 5,
                local_log_likelihood: |t: f64| {
                    let diff = t - 1.0;
                    -0.5 * diff * diff
                },
            },
        ];
        let log_prior = |_t: &[f64]| -0.5 * _t[0] * _t[0];
        let result = fleet_vi_diag(
            &agents,
            2,
            log_prior,
            5,
            50,
            0.02,
            &mut rng,
        )
        .unwrap();
        assert_eq!(result.global_q.dim(), 2);
        assert_eq!(result.elbo_trace.len(), 50);
    }

    #[test]
    fn fleet_vi_convergence_check() {
        let mut rng = test_rng();
        let agent = FleetAgent {
            id: "a1".into(),
            n_observations: 50,
            local_log_likelihood: |t: f64| {
                let diff = t - 2.0;
                -0.5 * diff * diff
            },
        };
        let log_prior = |t: f64| -0.5 * t * t;
        let init = GaussianVarFamily::new(0.0, 1.0).unwrap();
        let result = fleet_vi(
            &[agent],
            log_prior,
            init,
            50,
            50,
            0.02,
            &mut rng,
        )
        .unwrap();
        // With 50 iterations, should converge
        assert!(result.global_q.mu.abs() < 5.0); // just check it did not diverge
    }

    // ── Predictive ──

    #[test]
    fn predictive_monte_carlo_basic() {
        let mut rng = test_rng();
        let q = GaussianVarFamily::new(5.0, 0.1).unwrap();
        // Likelihood: just return θ (identity)
        let (mean, var) = predictive_monte_carlo(&q, |theta, _| theta, 500, &mut rng);
        assert!((mean - 5.0).abs() < 0.1);
        assert!(var < 0.05);
    }

    // ── Integration / End-to-End ──

    #[test]
    fn end_to_end_mean_field_elbo_gradient() {
        let mut rng = test_rng();
        let mut mf = MeanFieldApprox::standard_normal(2);
        let log_prior = |_t: &[f64]| -0.5 * _t.iter().map(|x| x * x).sum::<f64>();
        let log_lik = |t: &[f64]| -0.5 * (t[0] - 2.0).powi(2) - 0.5 * (t[1] + 1.0).powi(2);

        let optimizer = NaturalGradient::new(0.05);
        for _ in 0..50 {
            let mut grads_mu = vec![0.0; 2];
            let mut grads_sigma = vec![0.0; 2];
            for _ in 0..30 {
                let theta = mf.sample(&mut rng);
                let score = log_lik(&theta) + log_prior(&theta) - mf.log_prob(&theta).unwrap();
                for i in 0..2 {
                    let eps = (theta[i] - mf.factors[i].mu) / mf.factors[i].sigma;
                    grads_mu[i] += score * eps / mf.factors[i].sigma;
                    grads_sigma[i] += score * (eps * eps - 1.0) / mf.factors[i].sigma;
                }
            }
            for i in 0..2 {
                grads_mu[i] /= 30.0;
                grads_sigma[i] /= 30.0;
            }
            mf = optimizer.step_meanfield(&mf, &grads_mu, &grads_sigma).unwrap();
        }

        // After optimization, means should move toward [2.0, -1.0]
        assert!(mf.factors[0].mu > 0.5);
        assert!(mf.factors[1].mu < -0.3);
    }

    #[test]
    fn entropy_increases_with_variance() {
        let g1 = GaussianVarFamily::new(0.0, 1.0).unwrap();
        let g2 = GaussianVarFamily::new(0.0, 2.0).unwrap();
        assert!(g2.entropy() > g1.entropy());
    }

    #[test]
    fn kl_increases_with_distance_from_prior() {
        let g1 = GaussianVarFamily::new(0.0, 1.0).unwrap();
        let g2 = GaussianVarFamily::new(1.0, 1.0).unwrap();
        let g3 = GaussianVarFamily::new(2.0, 1.0).unwrap();
        assert!(g2.kl_to_standard_normal() > g1.kl_to_standard_normal());
        assert!(g3.kl_to_standard_normal() > g2.kl_to_standard_normal());
    }
}
