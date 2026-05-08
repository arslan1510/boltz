"""
Boltz-2 Modal Inference Endpoint

POST /predict      Structure (+ optional small-molecule affinity) prediction
POST /compute_msa  MMseqs2 MSA search, cached by sequence MD5
GET  /health       Health check

Deploy:  modal deploy modal_boltz2/app.py
"""

import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import modal
from pydantic import BaseModel, Field

APP_NAME  = "boltz2-inference"
CACHE_PATH = "/vol/cache"
MSA_PATH   = "/vol/msa"

weights_vol = modal.Volume.from_name("boltz2-weights",    create_if_missing=True)
msa_vol     = modal.Volume.from_name("boltz2-msa-cache",  create_if_missing=True)

MOL_URL = "https://huggingface.co/boltz-community/boltz-2/resolve/main/mols.tar"
BOLTZ2_CONF_URLS = [
    "https://model-gateway.boltz.bio/boltz2_conf.ckpt",
    "https://huggingface.co/boltz-community/boltz-2/resolve/main/boltz2_conf.ckpt",
]
BOLTZ2_AFF_URLS = [
    "https://model-gateway.boltz.bio/boltz2_aff.ckpt",
    "https://huggingface.co/boltz-community/boltz-2/resolve/main/boltz2_aff.ckpt",
]

image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .apt_install("git", "g++", "gcc", "libc6-dev", "make")
    .pip_install(
        "torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1",
        extra_index_url="https://download.pytorch.org/whl/cu126",
    )
    .pip_install("boltz==2.2.1", "fastapi[standard]", "httpx", "pyyaml")
    .env({"BOLTZ_CACHE": CACHE_PATH, "CUEQ_DEFAULT_CONFIG": "1", "CUEQ_DISABLE_AOT_TUNING": "1"})
)


def _download_weights() -> None:
    import tarfile
    import urllib.request

    cache = Path(CACHE_PATH)
    cache.mkdir(parents=True, exist_ok=True)

    def _fetch(url: str, dest: Path) -> None:
        if dest.exists():
            print(f"  cached {dest} ({dest.stat().st_size // 1_000_000} MB)")
            return
        print(f"  downloading {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, str(dest))  # noqa: S310

    def _fetch_fallback(urls: list, dest: Path) -> None:
        if dest.exists():
            print(f"  cached {dest} ({dest.stat().st_size // 1_000_000} MB)")
            return
        for i, url in enumerate(urls):
            try:
                _fetch(url, dest)
                return
            except Exception as exc:  # noqa: BLE001
                if i == len(urls) - 1:
                    raise RuntimeError(f"all download URLs failed: {exc}") from exc

    tar = cache / "mols.tar"
    if not tar.exists():
        _fetch(MOL_URL, tar)
    if not (cache / "mols").exists():
        with tarfile.open(str(tar)) as t:
            t.extractall(cache)  # noqa: S202

    _fetch_fallback(BOLTZ2_CONF_URLS, cache / "boltz2_conf.ckpt")
    _fetch_fallback(BOLTZ2_AFF_URLS,  cache / "boltz2_aff.ckpt")
    weights_vol.commit()


image = image.run_function(_download_weights, volumes={CACHE_PATH: weights_vol}, timeout=3600)
app = modal.App(APP_NAME, image=image)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    yaml_content: str = Field(..., description=(
        "Full Boltz-2 YAML (sequences, constraints, templates, properties). "
        "Set `msa: empty` on protein chains; real paths are injected via msa_cache_keys."
    ))
    msa_cache_keys: Dict[str, str] = Field(default_factory=dict, description=(
        "chain_id → MD5 key from POST /compute_msa. "
        "Injects cached CSV paths into the YAML so no MSA server call is needed."
    ))
    diffusion_samples: int        = Field(1,     ge=1,  le=5)
    sampling_steps: int           = Field(200,   ge=10, le=500)
    recycling_steps: int          = Field(3,     ge=1,  le=10)
    max_parallel_samples: Optional[int] = Field(None, ge=1)
    step_scale: Optional[float]   = None
    seed: Optional[int]           = None
    output_format: str            = Field("mmcif", pattern="^(mmcif|pdb)$")
    write_full_pae: bool          = False
    write_full_pde: bool          = False
    write_embeddings: bool        = False
    use_potentials: bool          = False
    sampling_steps_affinity: int  = Field(200, ge=10, le=500)
    diffusion_samples_affinity: int = Field(5, ge=1, le=10)
    affinity_mw_correction: bool  = False


class MSARequest(BaseModel):
    sequences: Dict[str, str]


class SampleResult(BaseModel):
    structure: str
    confidence: dict
    pae: Optional[list] = None


class PredictResponse(BaseModel):
    samples: List[SampleResult]
    n_samples: int
    affinity: Optional[dict] = None
    elapsed_s: float



@app.cls(
    gpu=["A100-40GB", "A100-80GB"],
    volumes={CACHE_PATH: weights_vol, MSA_PATH: msa_vol},
    timeout=1800,
    image=image,
)
@modal.concurrent(max_inputs=1)
class Boltz2Runner:

    @modal.enter()
    def setup(self) -> None:
        cache = Path(CACHE_PATH)
        for fname in ("boltz2_conf.ckpt", "boltz2_aff.ckpt"):
            ckpt = cache / fname
            if not ckpt.exists():
                raise RuntimeError(f"Missing {ckpt} — run `modal deploy modal_boltz2/app.py`")
            print(f"[setup] {ckpt.name} ({ckpt.stat().st_size // 1_000_000} MB)")
        if not (cache / "mols").exists():
            raise RuntimeError(f"Missing {cache}/mols — run `modal deploy modal_boltz2/app.py`")

    def _inject_msa_paths(self, yaml_content: str, msa_cache_keys: dict) -> str:
        if not msa_cache_keys:
            return yaml_content
        import yaml
        data = yaml.safe_load(yaml_content)
        for entry in data.get("sequences", []):
            if "protein" not in entry:
                continue
            protein  = entry["protein"]
            chain_id = protein.get("id")
            key = (
                next((msa_cache_keys[c] for c in chain_id if c in msa_cache_keys), None)
                if isinstance(chain_id, list)
                else msa_cache_keys.get(chain_id)
            )
            if key:
                protein["msa"] = str(Path(MSA_PATH) / f"{key}.csv")
                print(f"[msa] chain {chain_id} → {protein['msa']}")
        return yaml.dump(data, default_flow_style=False, allow_unicode=True)

    @modal.method()
    def predict(self, payload: dict) -> dict:
        t0 = time.time()
        yaml_content = self._inject_msa_paths(
            payload["yaml_content"], payload.get("msa_cache_keys", {})
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            input_yaml = tmp / "input.yaml"
            out_dir    = tmp / "output"
            out_dir.mkdir()
            input_yaml.write_text(yaml_content)

            cmd = [
                "boltz", "predict", str(input_yaml),
                "--out_dir",            str(out_dir),
                "--model",              "boltz2",
                "--no_kernels",
                "--diffusion_samples",  str(payload.get("diffusion_samples", 1)),
                "--sampling_steps",     str(payload.get("sampling_steps", 200)),
                "--recycling_steps",    str(payload.get("recycling_steps", 3)),
                "--output_format",      payload.get("output_format", "mmcif"),
                "--num_workers",        "2",
                "--override",
                "--sampling_steps_affinity",  str(payload.get("sampling_steps_affinity", 200)),
                "--diffusion_samples_affinity", str(payload.get("diffusion_samples_affinity", 5)),
            ]
            if payload.get("max_parallel_samples") is not None:
                cmd += ["--max_parallel_samples", str(payload["max_parallel_samples"])]
            if payload.get("step_scale") is not None:
                cmd += ["--step_scale", str(payload["step_scale"])]
            if payload.get("seed") is not None:
                cmd += ["--seed", str(payload["seed"])]
            for flag in ("write_full_pae", "write_full_pde", "write_embeddings", "use_potentials", "affinity_mw_correction"):
                if payload.get(flag):
                    cmd += [f"--{flag}"]

            env = {**os.environ, "BOLTZ_CACHE": CACHE_PATH}
            print(f"[predict] {' '.join(cmd)}")
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env)

            if proc.stdout:
                print(f"[stdout]\n{proc.stdout[-6000:]}")
            if proc.stderr:
                print(f"[stderr]\n{proc.stderr[-6000:]}")
            if proc.returncode != 0:
                raise RuntimeError(
                    f"boltz predict exited {proc.returncode}\n"
                    f"STDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-4000:]}"
                )

            return self._parse_outputs(out_dir, input_yaml.stem, bool(payload.get("write_full_pae")), time.time() - t0, proc.stdout, proc.stderr)

    def _parse_outputs(self, out_dir: Path, stem: str, pae: bool, elapsed: float, stdout: str = "", stderr: str = "") -> dict:
        log = f"\nSTDOUT:\n{stdout[-3000:]}\nSTDERR:\n{stderr[-3000:]}"
        pred_dir = out_dir / f"boltz_results_{stem}" / "predictions"
        if not pred_dir.exists():
            raise RuntimeError(f"No predictions dir under {out_dir}.{log}")

        samples, affinity_result = [], None
        for target_dir in sorted(d for d in pred_dir.iterdir() if d.is_dir()):
            structs  = sorted(list(target_dir.glob("*_model_*.cif")) + list(target_dir.glob("*_model_*.pdb")))
            confs    = sorted(target_dir.glob("confidence_*_model_*.json"))
            if not structs:
                raise RuntimeError(f"No structure files in {target_dir}.{log}")
            if not confs:
                raise RuntimeError(f"No confidence JSON in {target_dir}.{log}")

            for sf, cf in zip(structs, confs):
                pae_data = None
                if pae:
                    pae_files = sorted(target_dir.glob("pae_*_model_*.npz"))
                    if pae_files:
                        import numpy as np
                        npz = np.load(str(pae_files[0]))
                        pae_data = npz[list(npz.files)[0]].tolist()
                samples.append({"structure": sf.read_text(), "confidence": json.loads(cf.read_text()), "pae": pae_data})

            aff = sorted(target_dir.glob("affinity_*.json"))
            if aff:
                affinity_result = json.loads(aff[0].read_text())

        if not samples:
            raise RuntimeError(f"No outputs parsed from {pred_dir}.{log}")
        return {"samples": samples, "n_samples": len(samples), "affinity": affinity_result, "elapsed_s": round(elapsed, 2)}

    @modal.method()
    def compute_msa(self, sequences: dict) -> dict:
        from boltz.data import const
        from boltz.data.msa.mmseqs2 import run_mmseqs2

        cache_keys, to_compute = {}, {}
        for name, seq in sequences.items():
            key = hashlib.md5(seq.encode()).hexdigest()
            cache_keys[name] = key
            dest = Path(MSA_PATH) / f"{key}.csv"
            if dest.exists():
                print(f"[msa] cache hit {name} → {key}")
            else:
                to_compute[name] = seq

        if not to_compute:
            return cache_keys

        seq_list  = list(to_compute.values())
        name_list = list(to_compute.keys())

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            paired_msas = (
                run_mmseqs2(seq_list, tmp / "paired", use_env=True, use_pairing=True,
                            host_url="https://api.colabfold.com", pairing_strategy="greedy")
                if len(seq_list) > 1 else [""] * len(seq_list)
            )
            unpaired_msas = run_mmseqs2(seq_list, tmp / "unpaired", use_env=True, use_pairing=False,
                                        host_url="https://api.colabfold.com", pairing_strategy="greedy")

            for idx, name in enumerate(name_list):
                key  = hashlib.md5(to_compute[name].encode()).hexdigest()
                dest = Path(MSA_PATH) / f"{key}.csv"

                paired_seqs = [s for s in paired_msas[idx].strip().splitlines()[1::2]
                               if s != "-" * len(s)][: const.max_paired_seqs]
                pair_keys   = list(range(len(paired_seqs)))

                unpaired_raw  = unpaired_msas[idx].strip().splitlines()[1::2]
                unpaired_seqs = unpaired_raw[: const.max_msa_seqs - len(paired_seqs)]
                if paired_seqs:
                    unpaired_seqs = unpaired_seqs[1:]

                all_seqs = paired_seqs + unpaired_seqs
                all_keys = pair_keys + [-1] * len(unpaired_seqs)
                dest.write_text("\n".join(["key,sequence"] + [f"{k},{s}" for k, s in zip(all_keys, all_seqs)]))
                print(f"[msa] cached {name} → {key} ({len(all_seqs)} seqs)")

        msa_vol.commit()
        return cache_keys



@app.function(image=image)
@modal.asgi_app()
def api():
    from fastapi import FastAPI, HTTPException

    web_app = FastAPI(title="Boltz-2 Inference API", version="1.0.0")
    runner  = Boltz2Runner()

    @web_app.get("/health")
    async def health():
        return {"status": "ok", "model": "boltz2", "app": APP_NAME}

    @web_app.post("/compute_msa")
    async def compute_msa(body: MSARequest):
        try:
            keys = await runner.compute_msa.remote.aio(body.sequences)
            return {"cache_keys": keys, "sequence_lengths": {n: len(s) for n, s in body.sequences.items()}}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @web_app.post("/predict", response_model=PredictResponse)
    async def predict(body: PredictRequest):
        try:
            return await runner.predict.remote.aio(body.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return web_app
