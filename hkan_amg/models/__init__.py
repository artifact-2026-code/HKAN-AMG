from .propagation import ContextAwareAttributePropagation
from .encoder import DecoupledGNNEncoder, GCNLayer, DecoupledBranch
from .hyperspherical import HypersphericalFusionModule, HypersphericalMapper, GatedFusion
from .kan_decoder import KANLayer, StructureKANDecoder, AttributeKANDecoder
from .losses import HKANAMGLoss
from .hkan_amg import HKANAMG
