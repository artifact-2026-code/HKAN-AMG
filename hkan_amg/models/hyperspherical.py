import torch
import torch.nn as nn
import torch.nn.functional as F
from ..hyperspherical_vae.distributions.von_mises_fisher import VonMisesFisher
from ..hyperspherical_vae.distributions.hyperspherical_uniform import HypersphericalUniform


class HypersphericalMapper(nn.Module):
    """
    Maps embeddings onto the unit hypersphere via vMF distribution.

    Given input z (N x D), produces:
    - mu: L2-normalized direction (N x D)
    - kappa: concentration parameter (N x 1), positive via softplus+1
    - q_z: VonMisesFisher distribution for reparameterized sampling
    """

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc_mu = nn.Linear(input_dim, output_dim)
        self.fc_kappa = nn.Linear(input_dim, 1)

    def forward(self, z):
        """
        Args:
            z: (N x input_dim) embedding

        Returns:
            mu: (N x output_dim) deterministic direction on hypersphere
            q_z: VonMisesFisher distribution (for KL computation and sampling)
            p_z: HypersphericalUniform prior
        """
        mu = self.fc_mu(z)
        mu = F.normalize(mu, p=2, dim=1, eps=1e-8)

        # Clamp kappa to avoid numerical issues with Bessel functions
        kappa = F.softplus(self.fc_kappa(z)) + 1  # ensure kappa > 1, shape (N, 1)
        kappa = kappa.clamp(max=80.0)

        q_z = VonMisesFisher(mu, kappa, validate_args=False)
        p_z = HypersphericalUniform(dim=mu.shape[-1] - 1, device=mu.device)

        # Return mu (deterministic) instead of rsample for downstream decoding.
        # When kappa is low (early training), rsample is nearly random on S^{d-1},
        # destroying all directional signal. mu preserves the learned direction.
        # KL(q||p) still regularizes the distribution shape via kappa.
        return mu, q_z, p_z


class GatedFusion(nn.Module):
    """
    Per-dimension gated fusion of structure and attribute embeddings.

    gate = sigmoid(MLP([z_s; z_a]))
    z_final = gate * z_s + (1 - gate) * z_a
    Output is L2-normalized onto unit hypersphere.
    """

    def __init__(self, embedding_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )

    def forward(self, z_s, z_a):
        """
        Args:
            z_s: structure embedding (N x D)
            z_a: attribute embedding (N x D)

        Returns:
            z_final: final embedding (N x D), L2-normalized
            gate_values: (N x D) gate weights
        """
        concat = torch.cat([z_s, z_a], dim=1)
        gate_values = self.gate(concat)

        z_final = gate_values * z_s + (1 - gate_values) * z_a
        z_final = F.normalize(z_final, p=2, dim=1)

        return z_final, gate_values


class HypersphericalFusionModule(nn.Module):
    """
    Module 3: Hyperspherical Mapping + Gated Fusion.

    Pipeline:
    1. Map z_s and z_a onto hypersphere via vMF
    2. Fuse via per-dimension gating
    3. Output final embedding + distributions for KL loss
    """

    def __init__(self, input_dim, output_dim):
        """
        Args:
            input_dim: dimension of z_s and z_a from encoder
            output_dim: dimension of hyperspherical embeddings
        """
        super().__init__()
        self.mapper_s = HypersphericalMapper(input_dim, output_dim)
        self.mapper_a = HypersphericalMapper(input_dim, output_dim)
        self.fusion = GatedFusion(output_dim)

    def forward(self, z_s, z_a):
        """
        Args:
            z_s: structure embedding (N x D_enc) from encoder
            z_a: attribute embedding (N x D_enc) from encoder

        Returns:
            z_final: final hyperspherical embedding (N x D_out)
            z_s_sphere: structure on hypersphere (N x D_out)
            z_a_sphere: attribute on hypersphere (N x D_out)
            distributions: dict with 'q_s', 'p_s', 'q_a', 'p_a' for KL computation
        """
        z_s_sphere, q_s, p_s = self.mapper_s(z_s)
        z_a_sphere, q_a, p_a = self.mapper_a(z_a)

        z_final, gate_values = self.fusion(z_s_sphere, z_a_sphere)

        distributions = {
            'q_s': q_s, 'p_s': p_s,
            'q_a': q_a, 'p_a': p_a,
        }

        return z_final, z_s_sphere, z_a_sphere, distributions
