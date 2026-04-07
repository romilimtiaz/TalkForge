from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from utils.models import PodcastProject
from utils.script_format import render_project_markdown, render_project_text


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return slug or "podcast_script"


def _report_payload(project: PodcastProject) -> dict:
    return {
        "title": project.title,
        "topic": project.topic,
        "mode": project.mode,
        "estimated_duration": round(project.estimated_duration, 2),
        "validation": project.validation.to_dict() if project.validation else None,
        "evaluation": project.evaluation.to_dict() if project.evaluation else None,
    }


def save_outputs(project: PodcastProject, output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = slugify(project.title)
    stem = f"{timestamp}_{base_name}"

    markdown_text = render_project_markdown(project)
    plain_text = render_project_text(project)
    project.full_script = plain_text
    json_text = json.dumps(project.to_dict(), indent=2, ensure_ascii=False)

    markdown_path = output_dir / f"{stem}.md"
    text_path = output_dir / f"{stem}.txt"
    json_path = output_dir / f"{stem}.json"

    markdown_path.write_text(markdown_text, encoding="utf-8")
    text_path.write_text(plain_text, encoding="utf-8")
    json_path.write_text(json_text, encoding="utf-8")

    saved = {
        "markdown": str(markdown_path),
        "text": str(text_path),
        "json": str(json_path),
    }

    if project.evaluation or project.validation:
        report_path = output_dir / f"{stem}_report.json"
        report_path.write_text(
            json.dumps(_report_payload(project), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        saved["report"] = str(report_path)

    return saved
