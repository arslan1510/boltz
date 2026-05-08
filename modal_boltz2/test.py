"""Smoke test for the Modal Boltz-2 endpoint using PDB 5M2J (antibody–antigen).

Usage:
    python modal_boltz2/test.py <BASE_URL> [--no-msa] [--no-affinity] [--samples N]

    BASE_URL   Deployed Modal URL, e.g. https://<ws>--boltz2-inference-api.modal.run
               Defaults to http://localhost:8000 for local dev.

Workflow:
  1. GET  /health
  2. POST /compute_msa  — MSA for antigen + heavy + light chains (cached by MD5)
  3. POST /predict      — structure prediction with epitope pocket constraint
                          Returns: mmCIF per sample, full confidence dict, PAE matrix

Confidence keys of interest for antibody–antigen:
  plddt, ptm, iptm, ipsae, ranking_score, chain_pair_iptm, chain_pair_pae

Note: Boltz-2 `properties.affinity` is trained for *small-molecule → protein* binding
only.  For Ab–Ag, use ipTM / ipSAE from the confidence output as binding-quality proxies.
"""

import json
import sys
import time
from pathlib import Path

import httpx

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
args = sys.argv[1:]
BASE_URL = next((a for a in args if a.startswith("http")), "http://localhost:8000").rstrip("/")
SKIP_MSA = "--no-msa" in args
N_SAMPLES = int(next((args[i + 1] for i, a in enumerate(args) if a == "--samples"), "1"))

# ---------------------------------------------------------------------------
# 5M2J — antigen chain A (139 aa) + anti-PD-L1 antibody heavy + light chains
# Same sequences as the Protenix smoke test.
# ---------------------------------------------------------------------------
ANTIGEN_SEQ = (
    "SDKPVAHVVANPQAEGQLQWLNRRANALLANGVELRDNQLVVPSEGLYLIYSQVLFKGQGCPSTHVLLT"
    "HTISRIAVSYQTKVNLLSAIKSPCQPWYEPIYLGGVFQLEKGDRLSAEINRPDYLDFAESGQVYFGIIAL"
)
HEAVY_SEQ = (
    "EVQLLESGGGLVQPGGSLRLSCAASGFDLAAGAMSWVRQAPGKGLEWVSAISPSGGSTYYADSVK"
    "GRFTISRDNSKNTLYLQMNSLRAEDTAVYYFGYENRGYGELDFWGQGTLV"
)
LIGHT_SEQ = (
    "DIQMTQSPSSLSASVGDRVTITSKASAPVDGKAGWYQQKPGKAPKLLIYGSTERRGGVPSRFSGS"
    "GSGTDFTLTISSLQPEDFATYYFMDSSGGSKGFGQGTKVEIKRTV"
)

# Antigen epitope residues (1-indexed) from 5M2J crystal contacts
EPITOPE_POSITIONS = [19, 20, 21, 23, 65, 67, 71, 77, 79, 81, 89, 91, 135, 137, 138]

CHAIN_ANTIGEN = "A"
CHAIN_HEAVY   = "B"
CHAIN_LIGHT   = "C"

# ---------------------------------------------------------------------------
# YAML builders
# ---------------------------------------------------------------------------

def _build_yaml(msa_cache_keys: dict) -> str:
    """
    Build Boltz-2 YAML for the 5M2J complex.
    - 3 protein chains: antigen (A), heavy (B), light (C)
    - Pocket constraint: heavy chain (B) binds antigen epitope residues
    - `msa: empty` is used as a placeholder; the server injects real MSA paths
      from the volume when msa_cache_keys is provided.
    """
    contacts = "\n".join(
        f"        - [{CHAIN_ANTIGEN}, {pos}]" for pos in EPITOPE_POSITIONS
    )
    return f"""\
version: 1
sequences:
  - protein:
      id: {CHAIN_ANTIGEN}
      sequence: {ANTIGEN_SEQ}
      msa: empty
  - protein:
      id: {CHAIN_HEAVY}
      sequence: {HEAVY_SEQ}
      msa: empty
  - protein:
      id: {CHAIN_LIGHT}
      sequence: {LIGHT_SEQ}
      msa: empty
constraints:
  - pocket:
      binder: {CHAIN_HEAVY}
      contacts:
{contacts}
      max_distance: 6.0
"""


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def test_health() -> None:
    print("\n=== GET /health ===")
    r = httpx.get(f"{BASE_URL}/health", timeout=15, follow_redirects=True)
    r.raise_for_status()
    print("Response:", r.json())


def compute_msa(chains: dict[str, str]) -> dict[str, str]:
    """
    POST /compute_msa for all protein chains at once.
    Returns {chain_id: md5_key}.  On a cache hit the server returns instantly.
    """
    print(f"\n=== POST /compute_msa  ({', '.join(f'{k}={len(v)}aa' for k, v in chains.items())}) ===")
    print("Cache miss → ColabFold call; may take ~3-5 min per chain…")
    t0 = time.time()
    r = httpx.post(
        f"{BASE_URL}/compute_msa",
        json={"sequences": chains},
        timeout=900,
        follow_redirects=True,
    )
    if r.status_code != 200:
        print(f"ERROR {r.status_code}: {r.text}")
        return {}
    data = r.json()
    keys = data["cache_keys"]
    print(f"  keys: {keys}  ({time.time()-t0:.1f}s)")
    return keys


def _fmt(v) -> str:
    return f"{v:.4f}" if isinstance(v, (int, float)) else str(v)


def test_predict(msa_cache_keys: dict) -> None:
    yaml_content = _build_yaml(msa_cache_keys)

    payload = {
        "yaml_content": yaml_content,
        "msa_cache_keys": msa_cache_keys,
        # Structure settings
        "diffusion_samples": N_SAMPLES,
        "sampling_steps": 200,
        "recycling_steps": 3,
        "seed": 101,
        "output_format": "mmcif",
        # Outputs
        "write_full_pae": True,
        "write_full_pde": False,
        "write_embeddings": False,
        # Potentials (set True to enforce pocket constraint harder)
        "use_potentials": False,
        # Affinity (not applicable for Ab–Ag; left at defaults)
        "sampling_steps_affinity": 200,
        "diffusion_samples_affinity": 5,
        "affinity_mw_correction": False,
    }

    msa_label = "msa" if msa_cache_keys else "nomsa"
    print(f"\n=== POST /predict  [5m2j_{msa_label}, n={N_SAMPLES}] ===")
    print(
        f"  antigen={len(ANTIGEN_SEQ)}aa  heavy={len(HEAVY_SEQ)}aa  "
        f"light={len(LIGHT_SEQ)}aa  epitope={len(EPITOPE_POSITIONS)} residues"
    )
    print("Waiting for GPU container + inference (~5-15 min on cold start)…")

    t0 = time.time()
    r = httpx.post(
        f"{BASE_URL}/predict",
        json=payload,
        timeout=1800,
        follow_redirects=True,
    )
    elapsed = time.time() - t0

    if r.status_code != 200:
        print(f"ERROR {r.status_code}:\n{r.text}")
        sys.exit(1)

    result = r.json()
    samples = result.get("samples", [])

    print(f"\nResult ({elapsed:.1f}s wall, {result.get('elapsed_s')}s model):")
    print(f"  n_samples : {result.get('n_samples')}")

    for i, s in enumerate(samples):
        conf = s.get("confidence", {})
        pae  = s.get("pae") or []
        pae_dim = f"{len(pae)}x{len(pae[0]) if pae else 0}"

        print(
            f"  sample {i}: "
            f"score={_fmt(conf.get('confidence_score'))}  "
            f"ptm={_fmt(conf.get('ptm'))}  "
            f"iptm={_fmt(conf.get('iptm'))}  "
            f"protein_iptm={_fmt(conf.get('protein_iptm'))}  "
            f"plddt={_fmt(conf.get('complex_plddt'))}  "
            f"iplddt={_fmt(conf.get('complex_iplddt'))}  "
            f"pde={_fmt(conf.get('complex_pde'))}  "
            f"ipde={_fmt(conf.get('complex_ipde'))}  "
            f"pae={pae_dim}"
        )

        pair_iptm = conf.get("pair_chains_iptm")
        chains_ptm = conf.get("chains_ptm")
        if chains_ptm:
            print(f"    chains_ptm      : {chains_ptm}")
        if pair_iptm:
            print(f"    pair_chains_iptm:")
            for row_id, row in pair_iptm.items():
                vals = "  ".join(f"{k}:{v:.3f}" for k, v in row.items())
                print(f"      chain {row_id}: {vals}")

    # Save outputs
    out_base = Path(__file__).parent / "test_output"
    run_idx = 1
    while (out_base / f"run{run_idx}_{msa_label}").exists():
        run_idx += 1
    out_dir = out_base / f"run{run_idx}_{msa_label}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, s in enumerate(samples):
        (out_dir / f"structure_sample{i}.cif").write_text(s.get("structure", ""))
        (out_dir / f"confidence_sample{i}.json").write_text(
            json.dumps(s.get("confidence", {}), indent=2)
        )
        if s.get("pae"):
            (out_dir / f"pae_sample{i}.json").write_text(
                json.dumps(s["pae"], indent=2)
            )

    (out_dir / "meta.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2)
    )
    print(f"\n  Saved {len(samples)} sample(s) → {out_dir}/")

    # Determinism check when a previous run exists
    prev_dir = out_base / f"run{run_idx - 1}_{msa_label}"
    if run_idx > 1 and prev_dir.exists():
        print("\n  Determinism check vs previous run:")
        all_match = True
        for i in range(len(samples)):
            cur  = json.loads((out_dir  / f"confidence_sample{i}.json").read_text())
            prev = json.loads((prev_dir / f"confidence_sample{i}.json").read_text())
            cur_r, prev_r = cur.get("confidence_score"), prev.get("confidence_score")
            if isinstance(cur_r, float) and isinstance(prev_r, float):
                same = abs(cur_r - prev_r) < 1e-9
            else:
                same = cur_r == prev_r
            flag = "✓" if same else "✗ DIFF"
            print(f"    sample {i}: ranking {prev_r} → {cur_r}  {flag}")
            if not same:
                all_match = False
        print(f"  {'All identical ✓' if all_match else 'DIFFERENCES FOUND ✗'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_health()

    all_chains = {
        CHAIN_ANTIGEN: ANTIGEN_SEQ,
        CHAIN_HEAVY:   HEAVY_SEQ,
        CHAIN_LIGHT:   LIGHT_SEQ,
    }

    msa_cache_keys: dict = {}
    if not SKIP_MSA:
        msa_cache_keys = compute_msa(all_chains)

    test_predict(msa_cache_keys=msa_cache_keys)
