from __future__ import annotations

from collections.abc import Callable

from config import AppConfig
from generators.ollama_client import OllamaClient
from generators.outline_generator import OutlineGenerator
from generators.question_generator import QuestionGenerator
from generators.script_cleaner import ScriptCleaner
from generators.script_evaluator import ScriptEvaluator
from generators.script_generator import ScriptGenerator
from generators.script_refiner import ScriptRefiner
from generators.script_validator import ScriptValidator
from generators.summary_generator import SummaryGenerator
from generators.title_generator import TitleGenerator
from utils.duration import count_spoken_words, estimate_duration_minutes
from utils.models import (
    OutlinePlan,
    PodcastProject,
    PodcastRequest,
    ScriptEvaluation,
    ScriptTurn,
    ScriptValidation,
    build_default_hosts,
)
from utils.script_format import render_project_text


ProgressCallback = Callable[[int, str], None]


class PodcastPipeline:
    def __init__(
        self,
        config: AppConfig,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.config = config
        self.progress_callback = progress_callback
        self.client = OllamaClient(config)
        self.question_generator = QuestionGenerator(self.client)
        self.outline_generator = OutlineGenerator(self.client)
        self.title_generator = TitleGenerator(self.client)
        self.summary_generator = SummaryGenerator(self.client)
        self.script_generator = ScriptGenerator(self.client, config)
        self.script_refiner = ScriptRefiner(self.client, config)
        self.script_cleaner = ScriptCleaner(config)
        self.script_validator = ScriptValidator(config)
        self.script_evaluator = ScriptEvaluator(config)

    def run(self, request: PodcastRequest) -> PodcastProject:
        self._emit_progress(5, "Preparing host personas...")
        hosts = build_default_hosts()

        self._emit_progress(15, "Generating discussion questions with Ollama...")
        questions = self.question_generator.generate(request, hosts)

        self._emit_progress(30, "Building episode outline...")
        outline = self.outline_generator.generate(request, questions)

        self._emit_progress(42, "Generating episode title...")
        title = self.title_generator.generate(request, outline)

        self._emit_progress(52, "Generating episode summary...")
        summary = self.summary_generator.generate(request, title, outline)

        if request.mode == "questions":
            self._emit_progress(82, "Assembling question output...")
            project = self._build_questions_project(request, title, summary, hosts, outline)
            self._emit_progress(96, "Question output ready.")
            return project

        if request.mode == "outline":
            self._emit_progress(82, "Assembling outline output...")
            project = self._build_outline_project(request, title, summary, hosts, outline)
            self._emit_progress(96, "Outline output ready.")
            return project

        self._emit_progress(62, "Drafting the full podcast conversation...")
        draft_payload = self.script_generator.generate(request, title, summary, outline, hosts)

        self._emit_progress(72, "Cleaning the draft for spoken style...")
        cleaned_payload = self.script_cleaner.clean(draft_payload, request, outline)

        self._emit_progress(80, "Validating and scoring the script...")
        final_payload, validation, evaluation = self._improve_until_stable(
            request,
            title,
            summary,
            outline,
            cleaned_payload,
        )

        self._emit_progress(94, "Assembling the final script...")
        project = self._build_full_project(
            request,
            title,
            summary,
            hosts,
            outline,
            final_payload,
            validation,
            evaluation,
        )
        self._emit_progress(96, "Script assembly complete.")
        return project

    def _improve_until_stable(
        self,
        request: PodcastRequest,
        title: str,
        summary: str,
        outline: OutlinePlan,
        payload: dict,
    ) -> tuple[dict, ScriptValidation, ScriptEvaluation]:
        current_payload = payload
        validation = self.script_validator.validate(current_payload, request, outline, attempts=1)
        evaluation = self.script_evaluator.evaluate(current_payload, request, outline, validation)

        attempt = 0
        while (
            attempt < self.config.max_validation_attempts
            and (
                not validation.is_valid
                or evaluation.overall_score < self.config.quality_target_score
            )
        ):
            attempt += 1
            self._emit_progress(
                min(92, 82 + attempt * 4),
                f"Refining script pass {attempt} using validation feedback...",
            )
            feedback = self._build_feedback(validation, evaluation)
            refined_payload = self.script_refiner.refine(
                request,
                title,
                summary,
                outline,
                current_payload,
                feedback_notes=feedback,
            )
            current_payload = self.script_cleaner.clean(refined_payload, request, outline)
            validation = self.script_validator.validate(
                current_payload,
                request,
                outline,
                attempts=attempt + 1,
            )
            evaluation = self.script_evaluator.evaluate(
                current_payload,
                request,
                outline,
                validation,
            )

        if (
            not validation.is_valid
            or evaluation.overall_score < self.config.quality_target_score
        ):
            validation.needs_revision = True
        else:
            validation.needs_revision = False
        return current_payload, validation, evaluation

    def _build_feedback(
        self,
        validation: ScriptValidation,
        evaluation: ScriptEvaluation,
    ) -> list[str]:
        feedback = list(validation.issues[:8])
        for category in evaluation.categories:
            if category.score < 7.0:
                feedback.append(f"{category.category}: {category.explanation}")
                if category.suggestion:
                    feedback.append(category.suggestion)
        return feedback[:12]

    def _emit_progress(self, percent: int, message: str) -> None:
        if self.progress_callback:
            self.progress_callback(percent, message)

    def _build_questions_project(
        self,
        request: PodcastRequest,
        title: str,
        summary: str,
        hosts: list,
        outline: OutlinePlan,
    ) -> PodcastProject:
        project = PodcastProject(
            title=title,
            topic=request.topic,
            angle=request.angle,
            duration_target=request.duration_minutes,
            estimated_duration=request.duration_minutes,
            estimated_word_count=0,
            mode=request.mode,
            summary=summary,
            hosts=hosts,
            segments=outline.segments,
        )
        project.full_script = render_project_text(project)
        return project

    def _build_outline_project(
        self,
        request: PodcastRequest,
        title: str,
        summary: str,
        hosts: list,
        outline: OutlinePlan,
    ) -> PodcastProject:
        project = PodcastProject(
            title=title,
            topic=request.topic,
            angle=request.angle,
            duration_target=request.duration_minutes,
            estimated_duration=request.duration_minutes,
            estimated_word_count=0,
            mode=request.mode,
            summary=summary,
            hosts=hosts,
            segments=outline.segments,
        )
        project.full_script = render_project_text(project)
        return project

    def _build_full_project(
        self,
        request: PodcastRequest,
        title: str,
        summary: str,
        hosts: list,
        outline: OutlinePlan,
        payload: dict,
        validation: ScriptValidation,
        evaluation: ScriptEvaluation,
    ) -> PodcastProject:
        intro_turns = [ScriptTurn(**turn) for turn in payload["intro"]]
        segment_turns = []
        for index, outline_segment in enumerate(outline.segments):
            source = payload["segments"][index]
            outline_segment.turns = [ScriptTurn(**turn) for turn in source["turns"]]
            outline_segment.segment_takeaway = source["segment_takeaway"]
            segment_turns.append(outline_segment)
        closing_turns = [ScriptTurn(**turn) for turn in payload["closing_summary"]]
        final_sign_off_turns = [ScriptTurn(**turn) for turn in payload["final_sign_off"]]

        word_count = count_spoken_words(payload)
        estimated_duration = estimate_duration_minutes(word_count, self.config.target_wpm)
        project = PodcastProject(
            title=title,
            topic=request.topic,
            angle=request.angle,
            duration_target=request.duration_minutes,
            estimated_duration=estimated_duration,
            estimated_word_count=word_count,
            mode=request.mode,
            summary=summary,
            hosts=hosts,
            intro_turns=intro_turns,
            segments=segment_turns,
            closing_turns=closing_turns,
            final_sign_off_turns=final_sign_off_turns,
            evaluation=evaluation,
            validation=validation,
        )
        project.full_script = render_project_text(project)
        return project
