"""Build notebooks/memcore_scale_colab.ipynb (PR-2026-11-29-01) from the repository files.

The notebook embeds the exact bytes of every file it needs plus their SHA-256, writes them into the
Colab runtime and refuses to continue if any hash differs. Every code cell is plain Python (no
IPython magics), so the same cells can be executed locally as a script for the smoke check:

    python tools/build_scale_notebook.py                       # writes the notebook
    python tools/build_scale_notebook.py --script out.py       # also writes the cells as one script
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FILES = ["memcore/__init__.py", "memcore/data.py", "memcore/memory.py", "memcore/model.py", "memcore/fastport.py",
         "memcore/train.py", "memcore/train_gpu.py", "memcore/scale_jobs.py", "memcore/scale_verdict.py",
         "seq/__init__.py", "seq/transformer.py", "seq/stats.py",
         "tests/test_memcore.py", "tests/test_memcore_fastport.py", "tests/test_memcore_scale.py",
         "tests/test_memcore_gpu.py"]
TEXT8_SHA256 = "6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7"
OUT = REPO / "notebooks" / "memcore_scale_colab.ipynb"

INTRO = """# Prizma-MemCore ölçek testi (PR-2026-11-29-01) — Colab G4

**Soru:** MemCore'un "4 kat az tokenle daha iyi" üstünlüğü, çekirdek 13 kat büyüyünce (0,8M → 10,6M
parametre) kalıyor mu? Eşikler ve tahminler bu defter çalışmadan önce donduruldu:
`docs/preregistry/2026-11-29-memcore-scale-test.md`.

**Nasıl çalıştırılır**
1. *Runtime → Change runtime type → G4* (RTX PRO 6000) seçin.
2. *Runtime → Run all*. İlk hücre Google Drive izni ister: izin verirseniz sonuçlar Drive'a
   (`MyDrive/prizma_scale_PR-2026-11-29-01`) yazılır; bağlantı koparsa *Run all* bitmiş hücreleri atlayarak
   sürer (yarıda kalan eğitim hücreleri baştan başlar — en uzunları ~1 saate kadar). İzin vermezseniz
   sonuçlar yalnızca bu oturumda kalır.
3. Sekmeyi açık tutun. Süre tahmini 1–3 saat; ayar aşamasından sonra defter ölçülen hızla bir tahmin
   yazar ve uzun hücreler sürerken 5 dakikada bir durum satırı basar.
4. Bittiğinde son hücre `prizma_scale_results.zip` dosyasını indirir (Drive'da da durur). Bu zip'i
   depodaki `results/memcore_scale_PR-2026-11-29-01/` klasörüne koyun.

Defter kodu kendi içinden yazar ve her dosyanın SHA-256'sını kayıttaki değerle karşılaştırır; text8'i
mattmahoney.net'ten indirip SHA-256'sını denetler; eğitimden önce GPU üzerinde eşdeğerlik testlerini
koşar (başarısızsa durur). Her MemCore işi GPU'da ~8 GB tutar; paralel iş sayısı boş belleğe göre
kendiliğinden azaltılır. Başarısız bir hücre bir kez yeniden denenir; yine başarısızsa sonuç paketi
yine hazırlanır ve eksik hücre karar dosyasında görünür."""

CELL_SETUP = r'''# 1) Ortam: Drive, GPU, klasörler
import hashlib, json, os, pathlib, shutil, subprocess, sys, time
SMOKE = os.environ.get("SCALE_SMOKE") == "1"            # yalnızca yerel duman testi için
IN_COLAB = "google.colab" in sys.modules
assert not (SMOKE and IN_COLAB), "duman kipi Colab'da kullanılamaz"
ROOT = pathlib.Path("/content/prizma") if IN_COLAB else pathlib.Path(os.environ.get("SCALE_ROOT", "scale_smoke_root")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
OUT, ON_DRIVE = None, False
if IN_COLAB:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        if os.path.isdir("/content/drive/MyDrive"):
            OUT, ON_DRIVE = pathlib.Path("/content/drive/MyDrive/prizma_scale_PR-2026-11-29-01"), True
        else:
            print("UYARI: Drive bağlanmış görünmüyor; sonuçlar /content altında kalacak.")
    except Exception as e:
        print("UYARI: Drive bağlanmadı; sonuçlar /content altında kalacak, sondaki zip'i indirin:", e)
if OUT is None:
    OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
os.environ.update(MEMCORE_CACHE=os.environ.get("SCALE_CACHE", str(ROOT / "cache")), MEMCORE_TEXT8=str(ROOT / "text8"),
                  SCALE_OUT=str(OUT), PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1")
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU = None
if not SMOKE:
    assert DEVICE == "cuda", "GPU yok: Runtime > Change runtime type > G4 seçin"
    GPU = torch.cuda.get_device_name(0)
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    print("GPU:", GPU, "| capability", torch.cuda.get_device_capability(0), "| torch arch list", torch.cuda.get_arch_list())
    try:                                                   # kernels must exist for this GPU
        a_ = torch.randn(256, 256, device="cuda")
        float((a_ @ a_).sum())
    except Exception as e:
        raise SystemExit(f"Bu torch sürümü bu GPU'da çekirdek çalıştıramıyor ({e}); torch'u güncelleyip yeniden deneyin.")
    if "RTX PRO 6000" not in GPU:
        print(f"UYARI: beklenen G4 (RTX PRO 6000) değil: {GPU}. Sonuçlar geçerli ama kayıtta farklı donanım görünecek.")
WORKERS = int(os.environ.get("SCALE_WORKERS", "6" if DEVICE == "cuda" else "2"))
print("torch", torch.__version__, "| device", DEVICE, "| workers", WORKERS, "| out", OUT, "| Drive" if ON_DRIVE else "")


def sh(*args, log=None, check=True):
    """Run a command in ROOT, stream its output (and append it to OUT/<log>), stop on failure if check."""
    print("$", " ".join(map(str, args)), flush=True)
    f = open(OUT / log, "a", encoding="utf-8") if log else None
    p = subprocess.Popen([str(a) for a in args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=os.environ.copy())
    for line in p.stdout:
        print(line, end="", flush=True)
        if f:
            f.write(line)
    rc = p.wait()
    if f:
        f.write(f"# exit {rc}\n")
        f.close()
    if check:
        assert rc == 0, f"komut başarısız (çıkış {rc}): {' '.join(map(str, args))}"
    return rc
'''

CELL_FILES = r'''# 2) Kod dosyaları (kayıtlı SHA-256 ile denetlenir)
FILES = __FILES__
EXPECTED = __EXPECTED__
for rel, text in FILES.items():
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8"))
bad = [rel for rel in FILES if hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() != EXPECTED[rel]]
assert not bad, f"kayıtlı özetle uyuşmayan dosyalar: {bad}"
_m = OUT / "manifest.json.tmp"
_m.write_text(json.dumps({"sha256": EXPECTED, "smoke": SMOKE, "gpu": GPU, "torch": torch.__version__,
                          "when": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
os.replace(_m, OUT / "manifest.json")
print(len(FILES), "dosya yazıldı, özetler kayıtlı değerlerle aynı")
'''

CELL_DATA = r'''# 3) text8 (indir, SHA-256 denetle)
TEXT8_SHA256 = "__TEXT8__"
t8 = ROOT / "text8"
if not t8.exists():
    src = os.environ.get("SCALE_TEXT8_SRC")
    if src:
        shutil.copyfile(src, t8)
    else:
        import io, urllib.request, zipfile
        data = urllib.request.urlopen("http://mattmahoney.net/dc/text8.zip", timeout=300).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            t8.write_bytes(z.read("text8"))
h = hashlib.sha256(t8.read_bytes()).hexdigest()
assert h == TEXT8_SHA256, f"text8 özeti farklı: {h}"
print("text8 hazır:", t8.stat().st_size, "bayt")
'''

CELL_PREP = r'''# 4) Bellek ve bağlam satırları (CPU, bir kez; ~2-5 dk)
smoke = ["--smoke"] if SMOKE else []
sh(sys.executable, "-m", "memcore.scale_jobs", "--stage", "prep", "--out", OUT, *smoke, log="console_prep.log")
'''

CELL_TESTS = r'''# 5) Eşdeğerlik testleri (GPU'da; GPU izi CPU kayıt eğitimcisini izlemeli)
try:
    import pytest  # noqa: F401
except ImportError:
    sh(sys.executable, "-m", "pip", "install", "-q", "pytest")
tests = ["tests/test_memcore.py", "tests/test_memcore_fastport.py", "tests/test_memcore_scale.py", "tests/test_memcore_gpu.py"]
if SMOKE:
    sh(sys.executable, "-m", "pytest", "-q", *tests, "-k", "not run_", log="tests.log")
else:
    sh(sys.executable, "-m", "pytest", "-q", "-rA", *tests, log="tests.log")
'''

CELL_TUNE = r'''# 6) Ayar aşaması (yalnızca doğrulama kümesi; büyük çekirdek, iki kol, 5 öğrenme oranı)
t0 = time.time()
sh(sys.executable, "-m", "memcore.scale_jobs", "--stage", "tune", "--out", OUT, "--workers", WORKERS, "--device", DEVICE, *smoke, log="console_tune.log")
print(json.loads((OUT / "tune_choice.json").read_text()))
runs = [json.loads(p.read_text()) for p in (OUT / "runs").glob("tune_L_*.json")]
if runs:
    tps = sum(r["tok_per_s"] for r in runs) / len(runs)
    left = 1_020_000_000 + 252_000_000 + 9_000_000 + 224_000_000     # large + small + memory + sensitivity
    print(f"ölçülen hız ~{tps / 1e3:.0f}k token/s/iş; {WORKERS} paralel işle kalan süre kabaca "
          f"{left / (tps * WORKERS) / 3600:.1f} saat (paralellik tam ölçeklenmezse daha uzun)")
'''

CELL_LADDER = r'''# 7) Kayıtlı merdiven (45 hücre + 4 duyarlılık hücresi, test kümesi) — uzun sürer
rc = sh(sys.executable, "-m", "memcore.scale_jobs", "--stage", "ladder", "--out", OUT, "--workers", WORKERS, "--device", DEVICE,
        *smoke, log="console_ladder.log", check=False)
if rc != 0:
    print("\n" + "!" * 70 + f"\nUYARI: merdiven çıkış kodu {rc}. Başarısız hücreler yukarıda 'FAILED' satırlarında;"
          "\nsonuç paketi yine hazırlanacak. Run all'u yeniden çalıştırmak yalnızca eksik hücreleri koşar.\n" + "!" * 70)
'''

CELL_VERDICT = r'''# 8) Karar ve sonuç paketi
try:
    sh(sys.executable, "-m", "memcore.scale_verdict", "--out", OUT, log="console_verdict.log")
except AssertionError as e:
    print("UYARI: karar betiği hata verdi:", e)
env = {"torch": torch.__version__, "cuda": torch.version.cuda, "device": GPU or "cpu", "smoke": SMOKE, "on_drive": ON_DRIVE,
       "python": sys.version, "nvidia_smi": subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout if DEVICE == "cuda" else None,
       "pip_freeze": subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout}
_e = OUT / "env.json.tmp"
_e.write_text(json.dumps(env, indent=1))
os.replace(_e, OUT / "env.json")
z = shutil.make_archive(str(ROOT / "prizma_scale_results"), "zip", root_dir=OUT)
if ON_DRIVE:
    shutil.copy(z, OUT.parent / "prizma_scale_results.zip")
print("paket:", z)
if IN_COLAB:
    from google.colab import files
    files.download(z)
'''


def code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default=None, help="also write all code cells as one Python script")
    a = ap.parse_args(argv)
    files, expected = {}, {}
    for rel in FILES:
        b = (REPO / rel).read_bytes()
        files[rel] = b.decode("utf-8")
        expected[rel] = hashlib.sha256(b).hexdigest()
    cells_src = [CELL_SETUP,
                 CELL_FILES.replace("__FILES__", json.dumps(files, ensure_ascii=True))
                           .replace("__EXPECTED__", json.dumps(expected, indent=1)),
                 CELL_DATA.replace("__TEXT8__", TEXT8_SHA256), CELL_PREP, CELL_TESTS, CELL_TUNE, CELL_LADDER,
                 CELL_VERDICT]
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "G4"},
                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                       "language_info": {"name": "python"}},
          "cells": [{"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(keepends=True)}]
          + [code(s) for s in cells_src]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT, f"({OUT.stat().st_size / 1e3:.0f} kB, {len(files)} embedded files)")
    if a.script:
        Path(a.script).write_text("\n\n".join(cells_src), encoding="utf-8")
        print("wrote", a.script)


if __name__ == "__main__":
    main()
