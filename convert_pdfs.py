"""convert_pdfs.py — Batch PDF → Markdown converter using MinerU (hybrid-auto-engine).

Directory layout expected:
    <repo_root>/
        Class_1/
            lecture_01.pdf
            lecture_02.pdf
        Class_2/
            lecture_01.pdf
            quiz_01.pdf
        ...

Each subject directory is scanned for *.pdf files, which are converted to
Markdown under <subject>/markdown_<subject>/<stem>/hybrid_auto/<stem>.md.

After all conversions, prepare_notebooklm.py is called automatically to
rebuild the NotebookLM upload bundles.
"""

import argparse
import re
import subprocess
import shutil
import os
import signal
import sys
import time
from pathlib import Path

from prepare_notebooklm import build_notebooklm_packages

# Prevent VRAM fragmentation in PyTorch (strongly recommended for hybrid-auto-engine).
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Lower DPI reduces peak VRAM usage at the cost of slight image quality.
# Default 144 DPI cuts token count ~52% vs 200 DPI (about 1.0 GiB VRAM for VLM attention
# instead of ~3.7 GiB), which avoids CUDA OOM on GPUs with ~10 GiB VRAM.
os.environ.setdefault("MINERU_PDF_DPI", "144")

# ---------------------------------------------------------------------------
# Configuration — edit these to match your directory layout
# ---------------------------------------------------------------------------

# List every subject/class directory that lives under this repo root.
TARGET_DIRS = [
    "Class_1",
    "Class_2",
    "Class_3",
]

BASE_DIR = Path(__file__).resolve().parent

# Number of pages per chunk when page-splitting is needed for CUDA OOM recovery.
# 5 pages per chunk is recommended for large slide PDFs (e.g. 1920x1080pt) on ~10 GiB VRAM.
CHUNK_SIZE = 5
DEFAULT_DPI = 144
# DPI levels tried in sequence when CUDA OOM is detected (highest → lowest).
# 48 DPI (1280x720) is the fallback for very large slide decks that OOM at higher DPI.
DPI_RETRY_LEVELS = (144, 120, 96, 72, 48)

BACKEND = "hybrid-auto-engine"
CUDA_OOM_MARKERS = ("CUDA out of memory", "torch.OutOfMemoryError")
os.environ.setdefault("MINERU_PDF_DPI", str(DEFAULT_DPI))


# ---------------------------------------------------------------------------
# Helper: kill stale MinerU API server processes to free VRAM
# ---------------------------------------------------------------------------

def kill_stray_mineru_servers() -> None:
    """Terminate any leftover mineru API server processes from previous runs."""
    try:
        result = subprocess.run(
            ["pgrep", "-f", "mineru.cli.fast_api"],
            capture_output=True, text=True,
        )
        pids = [int(p) for p in result.stdout.strip().splitlines() if p.strip()]
        if pids:
            print(f"  Terminating stale MinerU server(s) (PID: {pids})...")
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            time.sleep(3)  # Allow VRAM to be released
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Helper: run subprocess with real-time output (tqdm-aware)
# ---------------------------------------------------------------------------

_PROGRESS_RE = re.compile(r'\d+%\|')


def _run_popen(cmd: list[str], env: dict[str, str] | None = None) -> None:
    """Run *cmd* with real-time stdout streaming.

    tqdm progress bars are overwritten in-place on a single line to avoid
    the staircase ("pyramid") effect that appears when each update is printed
    on a new line.
    """
    process = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    chunks: list[str] = []
    in_progress = False
    try:
        assert process.stdout is not None
        for line in process.stdout:
            chunks.append(line)
            stripped = line.rstrip('\n')
            if _PROGRESS_RE.search(stripped):
                # Overwrite the current line; \033[K clears any trailing characters.
                print(f'\r{stripped}\033[K', end='', flush=True)
                in_progress = True
            else:
                if in_progress:
                    print()  # Move to next line after the last progress bar update
                    in_progress = False
                print(stripped)
    except KeyboardInterrupt:
        process.send_signal(signal.SIGINT)
        process.wait()
        raise
    if in_progress:
        print()
    rc = process.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output=''.join(chunks))


# ---------------------------------------------------------------------------
# Core conversion helpers
# ---------------------------------------------------------------------------

def run_mineru(pdf_file: Path, output_path: Path,
               start: int | None = None, end: int | None = None,
               dpi: int = DEFAULT_DPI) -> None:
    """Invoke the MinerU CLI to convert a single PDF (or page range)."""
    kill_stray_mineru_servers()
    cmd = [
        sys.executable, "-m", "mineru.cli.client",
        "-p", str(pdf_file),
        "-o", str(output_path),
        "-m", "auto",
        "-b", BACKEND,
    ]
    if start is not None:
        cmd += ["-s", str(start)]
    if end is not None:
        cmd += ["-e", str(end)]

    env = os.environ.copy()
    env["MINERU_PDF_DPI"] = str(dpi)
    _run_popen(cmd, env=env)


def is_cuda_oom(error: subprocess.CalledProcessError) -> bool:
    output = error.output or ""
    return any(marker in output for marker in CUDA_OOM_MARKERS)


def get_pdf_page_count(pdf_file: Path) -> int | None:
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(pdf_file))
        n = len(doc)
        doc.close()
        return n
    except Exception:
        return None


def merge_chunks(chunk_dirs: list[Path], final_pdf_dir: Path, pdf_stem: str) -> None:
    """Merge per-chunk MinerU outputs into a single .md + images directory."""
    final_hybrid = final_pdf_dir / "hybrid_auto"
    final_hybrid.mkdir(parents=True, exist_ok=True)
    final_images = final_hybrid / "images"
    final_images.mkdir(exist_ok=True)

    md_parts: list[str] = []
    for cdir in chunk_dirs:
        hybrid = cdir / pdf_stem / "hybrid_auto"
        md_files = list(hybrid.glob("*.md"))
        if md_files:
            md_parts.append(md_files[0].read_text(encoding="utf-8").strip())
        img_src = hybrid / "images"
        if img_src.exists():
            for img in sorted(img_src.iterdir()):
                shutil.copy2(img, final_images / img.name)

    (final_hybrid / f"{pdf_stem}.md").write_text("\n\n".join(md_parts), encoding="utf-8")


def cleanup(path: Path) -> None:
    if path.exists():
        print(f"  Removing incomplete output: {path.name}")
        shutil.rmtree(path)


def try_with_dpi_retries(
    pdf_file: Path,
    output_path: Path,
    start: int | None = None,
    end: int | None = None,
    allow_chunking: bool = False,
) -> tuple[bool, subprocess.CalledProcessError | None, int | None]:
    """Attempt conversion at decreasing DPI levels to avoid CUDA OOM."""
    last_oom: subprocess.CalledProcessError | None = None

    for index, dpi in enumerate(DPI_RETRY_LEVELS):
        if index > 0:
            print(f"  Retrying at DPI {dpi}: {pdf_file.name}")
        try:
            run_mineru(pdf_file, output_path, start=start, end=end, dpi=dpi)
            return True, None, dpi
        except KeyboardInterrupt:
            raise
        except subprocess.CalledProcessError as error:
            if not is_cuda_oom(error):
                return False, error, dpi
            last_oom = error
            if allow_chunking:
                break

    return False, last_oom, None


def process_pdf(pdf_file: Path, output_path: Path) -> None:
    pdf_output_dir = output_path / pdf_file.stem

    # Skip already-converted files
    if pdf_output_dir.exists() and list(pdf_output_dir.rglob("*.md")):
        print(f"  [SKIP] Already converted: {pdf_file.name}")
        return
    if (output_path / f"{pdf_file.stem}.md").exists():
        print(f"  [SKIP] Already converted: {pdf_file.name}")
        return

    print(f"  [START] Converting: {pdf_file.name}")

    # Attempt conversion (retrying at lower DPI on CUDA OOM)
    try:
        succeeded, error, used_dpi = try_with_dpi_retries(
            pdf_file,
            output_path,
            allow_chunking=True,
        )
    except KeyboardInterrupt:
        cleanup(pdf_output_dir)
        raise

    if succeeded:
        print(f"  [OK] Converted: {pdf_file.name} (DPI={used_dpi})")
        return

    if error is None or not is_cuda_oom(error):
        print(f"  [WARN] Conversion failed: {pdf_file.name}")
        cleanup(pdf_output_dir)
        return

    # CUDA OOM path: split into page chunks and retry
    cleanup(pdf_output_dir)
    n_pages = get_pdf_page_count(pdf_file)
    if n_pages is None:
        print(f"  [ERROR] Cannot determine page count, skipping: {pdf_file.name}")
        return

    print(
        f"  [OOM] Detected CUDA OOM on {n_pages}-page file. "
        f"Splitting into {CHUNK_SIZE}-page chunks (keeping {BACKEND})."
    )

    tmp_base = output_path / f"_tmp_{pdf_file.stem}"
    tmp_base.mkdir(exist_ok=True)
    chunk_dirs: list[Path] = []
    total_chunks = -(-n_pages // CHUNK_SIZE)

    try:
        for i, start in enumerate(range(0, n_pages, CHUNK_SIZE)):
            end = min(start + CHUNK_SIZE - 1, n_pages - 1)
            chunk_dir = tmp_base / f"chunk_{i:03d}"
            chunk_dir.mkdir(exist_ok=True)
            print(f"    Chunk {i + 1}/{total_chunks}: pages {start + 1}–{end + 1}")
            try:
                succeeded, _, used_dpi = try_with_dpi_retries(
                    pdf_file,
                    chunk_dir,
                    start=start,
                    end=end,
                )
                if not succeeded:
                    print(f"    [ERROR] Chunk {i + 1} failed, skipping: {pdf_file.name}")
                    cleanup(tmp_base)
                    return
                print(f"    [OK] Chunk {i + 1} done (DPI={used_dpi})")
                chunk_dirs.append(chunk_dir)
            except KeyboardInterrupt:
                raise
    except KeyboardInterrupt:
        cleanup(tmp_base)
        raise

    print(f"  Merging {len(chunk_dirs)} chunks...")
    merge_chunks(chunk_dirs, pdf_output_dir, pdf_file.stem)
    cleanup(tmp_base)
    print(f"  [OK] Chunked conversion complete: {pdf_file.name}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=None,
                        help="Force a specific DPI for all conversions (e.g. --dpi 48). "
                             "Skips the automatic DPI retry sequence.")
    args = parser.parse_args()

    if args.dpi is not None:
        global DPI_RETRY_LEVELS
        DPI_RETRY_LEVELS = (args.dpi,)
        print(f"[DPI OVERRIDE] Using {args.dpi} DPI only.")

    print("Starting PDF -> Markdown conversion...")

    for dir_name in TARGET_DIRS:
        target_path = BASE_DIR / dir_name
        if not target_path.is_dir():
            continue

        output_path = target_path / f"markdown_{dir_name}"
        output_path.mkdir(parents=True, exist_ok=True)

        for pdf_file in target_path.glob("*.pdf"):
            try:
                process_pdf(pdf_file, output_path)
            except KeyboardInterrupt:
                print("\n[STOPPED] Interrupted by user.")
                return

    notebooklm_dir = build_notebooklm_packages(BASE_DIR)
    print(f"\nNotebookLM packages updated: {notebooklm_dir}")
    print("\nAll conversions complete.")


if __name__ == "__main__":
    main()
