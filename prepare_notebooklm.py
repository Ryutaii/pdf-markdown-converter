"""prepare_notebooklm.py — Build NotebookLM upload bundles from converted Markdown.

Run this script directly, or let convert_pdfs.py call it automatically at the
end of each batch conversion.

Output layout:
    NotebookLM/
        <subject>/
            <set_id>/
                docs/           individual packaged .notebooklm.md files
                pdf/            copies of the original PDFs
                assets/         extracted images
                manifest.json
            UPLOAD/             flat directory — upload everything here to NotebookLM
            upload_manifest.json
        index.json

Configuration:
    1. Add your subject directories to ALL_SUBJECTS (must match TARGET_DIRS in
       convert_pdfs.py).
    2. Define your document sets in SET_DEFINITIONS using SetDefinition objects.
    3. Any converted file not listed in SET_DEFINITIONS is auto-detected,
       saved to notebooklm_auto_registry.json, and added to an "auto_added" set
       so nothing is ever silently dropped.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "NotebookLM"

# ---------------------------------------------------------------------------
# Configuration — keep this list in sync with TARGET_DIRS in convert_pdfs.py
# ---------------------------------------------------------------------------

ALL_SUBJECTS = [
    "Class_1",
    "Class_2",
    "Class_3",
]

# Persistent registry: stems auto-detected outside SET_DEFINITIONS are stored
# here so they are remembered across runs.
AUTO_REGISTRY_PATH = BASE_DIR / "notebooklm_auto_registry.json"


# ---------------------------------------------------------------------------
# Set definitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SetDefinition:
    subject_dir: str   # must match a directory name under the repo root
    set_id: str        # short identifier used as a folder name in NotebookLM/
    title: str         # human-readable title shown in the combined markdown header
    description: str   # short description included in manifest.json
    stems: tuple[str, ...]  # PDF stems (filename without .pdf extension)


# Edit this tuple to match your own PDFs.
# Each stem must correspond to:
#   <subject_dir>/<stem>.pdf           (original PDF)
#   <subject_dir>/markdown_<subject_dir>/<stem>/hybrid_auto/<stem>.md  (converted Markdown)
#
# Example structure:
#   Class_1/
#       lecture_01.pdf
#       lecture_02.pdf
#       lecture_03.pdf
#   Class_2/
#       lecture_01.pdf
#       lecture_02.pdf
#       quiz_01.pdf
#       quiz_02.pdf
#       quiz_03.pdf
#       midterm.pdf
#       final.pdf
#   Class_3/
#       chapter_01.pdf
#       chapter_02.pdf

SET_DEFINITIONS = (
    SetDefinition(
        subject_dir="Class_1",
        set_id="core_lectures",
        title="Class 1 Core Lectures",
        description="Main lecture slides for Class 1.",
        stems=("lecture_01", "lecture_02", "lecture_03"),
    ),
    SetDefinition(
        subject_dir="Class_2",
        set_id="lectures",
        title="Class 2 Lectures",
        description="Lecture materials for Class 2.",
        stems=("lecture_01", "lecture_02"),
    ),
    SetDefinition(
        subject_dir="Class_2",
        set_id="quizzes",
        title="Class 2 Quizzes",
        description="Quiz sheets for Class 2.",
        stems=("quiz_01", "quiz_02", "quiz_03"),
    ),
    SetDefinition(
        subject_dir="Class_2",
        set_id="exams",
        title="Class 2 Exams",
        description="Midterm and final exams for Class 2.",
        stems=("midterm", "final"),
    ),
    SetDefinition(
        subject_dir="Class_3",
        set_id="materials",
        title="Class 3 Materials",
        description="Core reading materials for Class 3.",
        stems=("chapter_01", "chapter_02"),
    ),
)


# ---------------------------------------------------------------------------
# Markdown transformation helpers
# ---------------------------------------------------------------------------

SUMMARY_RE = re.compile(r"<summary>(.*?)</summary>")
IMAGE_RE = re.compile(r"^!\[\]\((images/[^)]+)\)\s*$")


def source_markdown_path(base_dir: Path, subject_dir: str, stem: str) -> Path:
    return base_dir / subject_dir / f"markdown_{subject_dir}" / stem / "hybrid_auto" / f"{stem}.md"


def source_pdf_path(base_dir: Path, subject_dir: str, stem: str) -> Path:
    return base_dir / subject_dir / f"{stem}.pdf"


def source_images_dir(base_dir: Path, subject_dir: str, stem: str) -> Path:
    return base_dir / subject_dir / f"markdown_{subject_dir}" / stem / "hybrid_auto" / "images"


def trim_blank_lines(lines: list[str]) -> list[str]:
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return lines[start:end]


def parse_details_block(lines: list[str], start_index: int) -> tuple[str, list[str], int] | None:
    if start_index >= len(lines) or lines[start_index].strip() != "<details>":
        return None

    summary = "details"
    content: list[str] = []
    index = start_index + 1

    while index < len(lines):
        stripped = lines[index].strip()
        summary_match = SUMMARY_RE.fullmatch(stripped)
        if summary_match:
            summary = summary_match.group(1).strip() or "details"
        elif stripped == "</details>":
            return summary, trim_blank_lines(content), index + 1
        else:
            content.append(lines[index])
        index += 1

    return summary, trim_blank_lines(content), index


def format_details(summary: str, content: list[str], visual_number: int | None = None) -> list[str]:
    lines: list[str] = []
    heading_prefix = f"Visual {visual_number} Supplement" if visual_number is not None else "Supplement"
    lines.append(f"### {heading_prefix}: {summary}")
    lines.append("")
    if content:
        lines.extend(content)
    else:
        lines.append("(No extracted content)")
    lines.append("")
    return lines


def transform_markdown(md_text: str, asset_prefix: str) -> tuple[str, int]:
    """Rewrite image paths and expand <details> blocks for NotebookLM compatibility."""
    source_lines = md_text.splitlines()
    output_lines: list[str] = []
    image_count = 0
    index = 0

    while index < len(source_lines):
        line = source_lines[index]
        image_match = IMAGE_RE.match(line.strip())
        if image_match:
            image_count += 1
            image_name = Path(image_match.group(1)).name
            asset_path = f"{asset_prefix}/{image_name}"
            output_lines.append(f"![Visual {image_count}]({asset_path})")
            output_lines.append("")
            output_lines.append(f"> Visual {image_count} local asset: {asset_path}")
            output_lines.append("> For exact figure appearance and layout, also consult the original PDF in this NotebookLM set.")
            output_lines.append("")

            next_index = index + 1
            while next_index < len(source_lines) and not source_lines[next_index].strip():
                next_index += 1
            details = parse_details_block(source_lines, next_index)
            if details is not None:
                summary, content, block_end = details
                output_lines.extend(format_details(summary, content, visual_number=image_count))
                index = block_end
                continue

            index += 1
            continue

        details = parse_details_block(source_lines, index)
        if details is not None:
            summary, content, block_end = details
            output_lines.extend(format_details(summary, content))
            index = block_end
            continue

        output_lines.append(line)
        index += 1

    transformed = "\n".join(output_lines).strip() + "\n"
    return transformed, image_count


# ---------------------------------------------------------------------------
# File copy helpers
# ---------------------------------------------------------------------------

def copy_assets(source_dir: Path, destination_dir: Path) -> int:
    if not source_dir.exists():
        return 0

    destination_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for asset in sorted(source_dir.iterdir()):
        if asset.is_file():
            shutil.copy2(asset, destination_dir / asset.name)
            count += 1
    return count


# ---------------------------------------------------------------------------
# Build individual set
# ---------------------------------------------------------------------------

def build_set(base_dir: Path, set_def: SetDefinition) -> dict:
    """Build a single set: docs/, pdf/, assets/, manifest.json, combined markdown."""
    set_root = OUTPUT_DIR / set_def.subject_dir / set_def.set_id
    docs_dir = set_root / "docs"
    pdf_dir = set_root / "pdf"
    assets_dir = set_root / "assets"

    docs_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    combined_sections = [
        f"# {set_def.title}",
        "",
        set_def.description,
        "",
        "NotebookLM upload recommendation: upload this combined markdown first, then upload the original PDFs in the pdf directory for figure-perfect reference.",
        "",
    ]
    manifest_docs: list[dict] = []

    for stem in set_def.stems:
        md_path = source_markdown_path(base_dir, set_def.subject_dir, stem)
        pdf_path = source_pdf_path(base_dir, set_def.subject_dir, stem)
        images_dir = source_images_dir(base_dir, set_def.subject_dir, stem)
        if not md_path.exists() or not pdf_path.exists():
            continue

        asset_subdir = assets_dir / stem
        copied_assets = copy_assets(images_dir, asset_subdir)
        md_text = md_path.read_text(encoding="utf-8", errors="ignore")
        transformed_doc, image_count = transform_markdown(md_text, asset_prefix=f"../assets/{stem}")
        transformed_combined, _ = transform_markdown(md_text, asset_prefix=f"assets/{stem}")

        packaged_doc_path = docs_dir / f"{stem}.notebooklm.md"
        packaged_doc_path.write_text(
            "\n".join(
                [
                    f"# Source: {stem}",
                    "",
                    f"- Original PDF: ../pdf/{pdf_path.name}",
                    f"- Original markdown: {md_path.relative_to(base_dir).as_posix()}",
                    f"- Copied image assets: {copied_assets}",
                    "",
                    transformed_doc.strip(),
                    "",
                ]
            ),
            encoding="utf-8",
        )

        shutil.copy2(pdf_path, pdf_dir / pdf_path.name)

        combined_sections.extend(
            [
                "---",
                "",
                f"## Source: {stem}",
                "",
                f"- Original PDF: pdf/{pdf_path.name}",
                f"- Original markdown: {md_path.relative_to(base_dir).as_posix()}",
                f"- Copied image assets: {copied_assets}",
                "",
                transformed_combined.strip(),
                "",
            ]
        )

        manifest_docs.append(
            {
                "stem": stem,
                "pdf": f"pdf/{pdf_path.name}",
                "packaged_markdown": f"docs/{packaged_doc_path.name}",
                "original_markdown": md_path.relative_to(base_dir).as_posix(),
                "images_copied": copied_assets,
                "image_references_in_markdown": image_count,
            }
        )

    combined_markdown_path = set_root / f"{set_def.set_id}.notebooklm.md"
    combined_markdown_path.write_text("\n".join(combined_sections).strip() + "\n", encoding="utf-8")

    manifest = {
        "subject": set_def.subject_dir,
        "set_id": set_def.set_id,
        "title": set_def.title,
        "description": set_def.description,
        "combined_markdown": combined_markdown_path.name,
        "recommended_upload_order": [
            combined_markdown_path.name,
            *[doc["pdf"] for doc in manifest_docs],
        ],
        "documents": manifest_docs,
    }
    (set_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


# ---------------------------------------------------------------------------
# Build UPLOAD bundle per subject
# ---------------------------------------------------------------------------

def build_subject_upload_bundle(subject_dir: str, manifests: list[dict]) -> None:
    """Flatten all set outputs into a single UPLOAD/ directory per subject."""
    subject_root = OUTPUT_DIR / subject_dir
    upload_dir = subject_root / "UPLOAD"
    upload_dir.mkdir(parents=True, exist_ok=True)

    upload_order: list[str] = []
    copied_pdfs: set[str] = set()

    for manifest in manifests:
        set_root = subject_root / manifest["set_id"]
        combined_name = manifest["combined_markdown"]
        combined_src = set_root / combined_name
        combined_dst = upload_dir / combined_name
        shutil.copy2(combined_src, combined_dst)
        upload_order.append(combined_name)

        for doc in manifest["documents"]:
            pdf_name = Path(doc["pdf"]).name
            if pdf_name in copied_pdfs:
                continue
            pdf_src = set_root / doc["pdf"]
            pdf_dst = upload_dir / pdf_name
            shutil.copy2(pdf_src, pdf_dst)
            copied_pdfs.add(pdf_name)
            upload_order.append(pdf_name)

    (subject_root / "upload_manifest.json").write_text(
        json.dumps(
            {
                "subject": subject_dir,
                "upload_folder": "UPLOAD",
                "recommended_upload_order": upload_order,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Auto-registry helpers
# ---------------------------------------------------------------------------

def load_auto_registry() -> dict[str, list[str]]:
    """Load the persistent auto-registry JSON; return empty dict if missing."""
    if not AUTO_REGISTRY_PATH.exists():
        return {}
    try:
        data = json.loads(AUTO_REGISTRY_PATH.read_text(encoding="utf-8"))
        return {k: list(v) for k, v in data.items() if isinstance(v, list)}
    except Exception:
        return {}


def save_auto_registry(registry: dict[str, list[str]]) -> None:
    """Persist the auto-registry to disk."""
    AUTO_REGISTRY_PATH.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def find_converted_stems(base_dir: Path, subject_dir: str) -> list[str]:
    """Return all stems that have a converted .md file under markdown_<subject_dir>."""
    md_root = base_dir / subject_dir / f"markdown_{subject_dir}"
    if not md_root.exists():
        return []
    stems: list[str] = []
    for stem_dir in sorted(md_root.iterdir()):
        if not stem_dir.is_dir():
            continue
        if (stem_dir / "hybrid_auto" / f"{stem_dir.name}.md").exists():
            stems.append(stem_dir.name)
    return stems


# ---------------------------------------------------------------------------
# Main build function
# ---------------------------------------------------------------------------

def build_notebooklm_packages(base_dir: Path = BASE_DIR) -> Path:
    """Rebuild the entire NotebookLM/ output tree.

    Steps:
      1. Collect stems that are already registered in SET_DEFINITIONS.
      2. Load the persistent auto-registry (notebooklm_auto_registry.json).
      3. Detect newly converted stems not yet in either registry.
      4. Save newly discovered stems to the auto-registry.
      5. Build all sets (curated + auto-added).
      6. Assemble per-subject UPLOAD/ bundles and write index.json.
    """
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: collect curated stems
    curated_registered: dict[str, set[str]] = {}
    for set_def in SET_DEFINITIONS:
        curated_registered.setdefault(set_def.subject_dir, set()).update(set_def.stems)

    # Step 2: load auto-registry
    auto_registry = load_auto_registry()
    auto_registered: dict[str, set[str]] = {
        subject: set(stems) for subject, stems in auto_registry.items()
    }

    # Step 3: find stems not yet in either registry
    newly_found: dict[str, list[str]] = {}
    for subject_dir in ALL_SUBJECTS:
        converted = set(find_converted_stems(base_dir, subject_dir))
        already_known = (
            curated_registered.get(subject_dir, set())
            | auto_registered.get(subject_dir, set())
        )
        new_stems = sorted(converted - already_known)
        if new_stems:
            newly_found[subject_dir] = new_stems

    # Step 4: save newly discovered stems
    if newly_found:
        print("\n" + "=" * 70)
        print("NEW: Auto-registering newly converted files (added to UPLOAD):")
        for subject_dir, stems in newly_found.items():
            existing = auto_registry.get(subject_dir, [])
            for stem in stems:
                if stem not in existing:
                    existing.append(stem)
            auto_registry[subject_dir] = existing
            print(f"  [{subject_dir}] {', '.join(stems)}")
        save_auto_registry(auto_registry)
        print("=" * 70 + "\n")

    # Step 5: combine curated + auto-added set definitions
    all_set_defs: list[SetDefinition] = list(SET_DEFINITIONS)
    for subject_dir, stems in auto_registry.items():
        if stems:
            all_set_defs.append(SetDefinition(
                subject_dir=subject_dir,
                set_id="auto_added",
                title=f"{subject_dir.replace('_', ' ')} Auto-Added Materials",
                description="Files auto-detected and registered by convert_pdfs.py.",
                stems=tuple(stems),
            ))

    # Step 6: build sets and UPLOAD bundles
    index: dict[str, list[dict]] = {}
    subject_manifests: dict[str, list[dict]] = {}
    for set_def in all_set_defs:
        manifest = build_set(base_dir, set_def)
        subject_manifests.setdefault(set_def.subject_dir, []).append(manifest)
        index.setdefault(set_def.subject_dir, []).append(
            {
                "set_id": manifest["set_id"],
                "title": manifest["title"],
                "description": manifest["description"],
                "recommended_upload_order": manifest["recommended_upload_order"],
            }
        )

    for subject_dir, manifests in subject_manifests.items():
        build_subject_upload_bundle(subject_dir, manifests)

    (OUTPUT_DIR / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return OUTPUT_DIR


if __name__ == "__main__":
    output_dir = build_notebooklm_packages()
    print(f"NotebookLM packages built at: {output_dir}")
