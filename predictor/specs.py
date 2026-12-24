"""Hardware and model specifications — single source of truth for the predictor.

Hardware: NVIDIA datasheet DENSE (non-sparse) tensor-core numbers. Sources in docs/RESEARCH.md §1.
Models: arch params from each repo's config.json at the pinned revision (docs/RESEARCH.md §3).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Hardware:
    name: str
    mem_bw_gbs: float  # GB/s, datasheet peak
    bf16_tflops: float  # dense
    fp8_tflops: float | None  # dense datasheet number, kept for reference/reporting only
    # Effective FP8 compute the serving stack actually achieves (PLAN_REVIEW #5):
    # Hopper runs native FP8 tensor cores (= datasheet); Ada blockwise-FP8 falls back to
    # Marlin W8A16, so effective compute is bf16-class. None = no FP8 datapath.
    fp8_effective_compute_tflops: float | None
    mem_gb: float
    tdp_w: float
    price_hr: float  # median on-demand $/hr, snapshot 2026-07-02 (RESEARCH.md §5)


HARDWARE: dict[str, Hardware] = {
    "a100": Hardware("A100-80GB SXM", 2039.0, 312.0, None, None, 80.0, 400.0, 1.99),
    "h200": Hardware("H200 SXM", 4800.0, 989.5, 1979.0, 1979.0, 141.0, 700.0, 3.69),
    "l40s": Hardware("L40S", 864.0, 362.05, 733.0, 362.05, 48.0, 350.0, 1.04),
}

# Blind test GPUs (amendment A9), never fitted. Sources in docs/RESEARCH.md §1. BF16 is NVIDIA's
# published figure without sparsity, or half its figure with sparsity. No price: 0.0 is unused.
TIER_E_HW: dict[str, Hardware] = {
    "blackwell": Hardware("RTX PRO 6000 Server", 1597.0, 500.0, None, None, 96.0, 600.0, 0.0),
    "h100": Hardware("H100-80GB SXM", 3350.0, 989.5, None, None, 80.0, 700.0, 0.0),
    "l40": Hardware("L40", 864.0, 181.05, None, None, 48.0, 300.0, 0.0),
    "a5000": Hardware("RTX A5000", 768.0, 111.1, None, None, 24.0, 230.0, 0.0),
}


@dataclass(frozen=True)
class Model:
    name: str
    hf_repo: str
    revision: str
    n_layers: int
    hidden: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    vocab: int
    intermediate: int
    tied_embeddings: bool

    @property
    def n_params(self) -> int:
        """Analytic parameter count (norms omitted — <0.1%). Exact counts from safetensors at M2."""
        embed = self.vocab * self.hidden
        head = 0 if self.tied_embeddings else self.vocab * self.hidden
        q = self.hidden * self.n_heads * self.head_dim
        kv = 2 * self.hidden * self.n_kv_heads * self.head_dim
        o = self.n_heads * self.head_dim * self.hidden
        mlp = 3 * self.hidden * self.intermediate  # SwiGLU: gate + up + down
        return embed + head + self.n_layers * (q + kv + o + mlp)

    def kv_bytes_per_token(self, kv_dtype_bytes: int = 2) -> int:
        """KV-cache bytes per token: K and V across all layers."""
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * kv_dtype_bytes


MODELS: dict[str, Model] = {
    "qwen3-0.6b": Model(
        "Qwen3-0.6B",
        "Qwen/Qwen3-0.6B",
        "c1899de289a04d12100db370d81485cdf75e47ca",
        28,
        1024,
        16,
        8,
        128,
        151936,
        3072,
        tied_embeddings=True,
    ),
    "qwen3-1.7b": Model(
        "Qwen3-1.7B",
        "Qwen/Qwen3-1.7B",
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        28,
        2048,
        16,
        8,
        128,
        151936,
        6144,
        tied_embeddings=True,
    ),
    "qwen3-4b": Model(
        "Qwen3-4B",
        "Qwen/Qwen3-4B",
        "1cfa9a7208912126459214e8b04321603b3df60c",
        36,
        2560,
        32,
        8,
        128,
        151936,
        9728,
        tied_embeddings=True,
    ),
    "qwen3-8b": Model(
        "Qwen3-8B",
        "Qwen/Qwen3-8B",
        "b968826d9c46dd6066d109eabc6255188de91218",
        36,
        4096,
        32,
        8,
        128,
        151936,
        12288,
        tied_embeddings=False,
    ),
    "qwen3-14b": Model(
        "Qwen3-14B",
        "Qwen/Qwen3-14B",
        "40c069824f4251a91eefaf281ebe4c544efd3e18",
        40,
        5120,
        40,
        8,
        128,
        151936,
        17408,
        tied_embeddings=False,
    ),
    "qwen3-32b": Model(
        "Qwen3-32B",
        "Qwen/Qwen3-32B",
        "9216db5781bf21249d130ec9da846c4624c16137",
        64,
        5120,
        64,
        8,
        128,
        151936,
        25600,
        tied_embeddings=False,
    ),
    "mistral-7b": Model(
        "Mistral-7B-v0.3",
        "mistralai/Mistral-7B-v0.3",
        "caa1feb0e54d415e2df31207e5f4e273e33509b1",
        32,
        4096,
        32,
        8,
        128,
        32768,
        14336,
        tied_embeddings=False,
    ),
    "phi-3.5-mini": Model(
        "Phi-3.5-mini",
        "microsoft/Phi-3.5-mini-instruct",
        "2fe192450127e6a83f7441aef6e3ca586c338b77",
        32,
        3072,
        32,
        32,
        96,
        32064,
        8192,
        tied_embeddings=False,
    ),
}

DTYPE_BYTES = {"bf16": 2, "fp8": 1}
