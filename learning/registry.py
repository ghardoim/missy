import re
from dataclasses import dataclass

from django.core.exceptions import ValidationError


def normalized_result(*, correct=None, passed=False, score=0, feedback="", errors=None):
    return {
        "correct": correct,
        "passed": bool(passed),
        "score": float(score),
        "feedback": feedback,
        "skill_tags": [],
        "verse_references": [],
        "errors": errors or [],
    }


class ActivityHandler:
    response_required = False

    def validate(self, public, private):
        if not isinstance(public, dict) or not isinstance(private, dict):
            raise ValidationError("As configurações devem ser objetos JSON.")

    def public_data(self, activity):
        from django.urls import reverse
        return {
            "id": activity.pk,
            "type": activity.activity_type,
            "title": activity.title,
            "instructions": activity.instructions,
            "required": activity.is_required,
            "config": activity.public_config,
            "asset_url": reverse("asset_download", args=[activity.asset_id]) if activity.asset_id else None,
        }

    def evaluate(self, response, private):
        return normalized_result(correct=None, passed=True, score=100, feedback="Atividade registrada.")


class ChoiceHandler(ActivityHandler):
    response_required = True
    multiple = False

    def validate(self, public, private):
        super().validate(public, private)
        choices = public.get("choices")
        if not isinstance(choices, list) or len(choices) < 2:
            raise ValidationError("Informe pelo menos duas opções públicas.")
        ids = [str(item.get("id", "")) for item in choices if isinstance(item, dict)]
        if len(ids) != len(choices) or len(set(ids)) != len(ids) or not all(ids):
            raise ValidationError("Cada opção deve possuir um identificador público único.")
        correct = private.get("correct_option_ids")
        if not isinstance(correct, list) or not correct or not set(map(str, correct)).issubset(ids):
            raise ValidationError("Configure as opções corretas na avaliação privada.")
        if not self.multiple and len(correct) != 1:
            raise ValidationError("Escolha única deve possuir exatamente uma resposta correta.")

    def evaluate(self, response, private):
        submitted = response.get("option_ids", [])
        if not isinstance(submitted, list):
            return normalized_result(errors=["Resposta inválida."])
        expected = set(map(str, private["correct_option_ids"]))
        actual = set(map(str, submitted))
        correct = actual == expected
        return normalized_result(correct=correct, passed=correct, score=100 if correct else 0, feedback="Resposta correta." if correct else "Tente novamente.")


class MultipleChoiceHandler(ChoiceHandler):
    multiple = True


class TextHandler(ActivityHandler):
    response_required = True

    def validate(self, public, private):
        super().validate(public, private)
        strategy = private.get("strategy", "NON_AUTOMATIC")
        if strategy not in {"NORMALIZED_TEXT", "SET_MATCH", "NON_AUTOMATIC", "SCORE_RANGE"}:
            raise ValidationError("Estratégia de avaliação de texto inválida.")
        if strategy in {"NORMALIZED_TEXT", "SET_MATCH"} and not private.get("accepted_answers"):
            raise ValidationError("Informe respostas aceitas na configuração privada.")

    @staticmethod
    def normalize(value):
        return re.sub(r"\s+", " ", str(value).strip().casefold())

    def evaluate(self, response, private):
        text = response.get("text")
        if not isinstance(text, str) or not text.strip():
            return normalized_result(errors=["Informe uma resposta."])
        strategy = private.get("strategy", "NON_AUTOMATIC")
        if strategy == "NON_AUTOMATIC":
            return normalized_result(correct=None, passed=True, score=100, feedback="Resposta registrada.")
        if strategy == "SCORE_RANGE":
            try:
                score = float(text)
                low, high = float(private.get("min", 0)), float(private.get("max", 100))
            except (TypeError, ValueError):
                return normalized_result(errors=["Informe um valor numérico."])
            passed = low <= score <= high
            return normalized_result(correct=passed, passed=passed, score=100 if passed else 0, feedback="Resposta registrada." if passed else "Valor fora da faixa esperada.")
        accepted = {self.normalize(value) for value in private["accepted_answers"]}
        if strategy == "SET_MATCH":
            actual = {self.normalize(value) for value in re.split(r"[,;]", text) if value.strip()}
            correct = actual == accepted
        else:
            correct = self.normalize(text) in accepted
        return normalized_result(correct=correct, passed=correct, score=100 if correct else 0, feedback="Resposta correta." if correct else "Revise a atividade e tente novamente.")


class FamilyMissionHandler(ActivityHandler):
    def validate(self, public, private):
        super().validate(public, private)
        if public.get("completion_role", "ANY_ALLOWED") not in {"STUDENT", "GUARDIAN", "LEADER", "ANY_ALLOWED"}:
            raise ValidationError("Papel de conclusão da missão familiar inválido.")


@dataclass
class ActivityRegistry:
    handlers: dict

    def get(self, activity_type):
        try:
            return self.handlers[activity_type]
        except KeyError as exc:
            raise ValidationError("Tipo de atividade não registrado.") from exc


_content = ActivityHandler()
activity_registry = ActivityRegistry({
    "TEXT_CONTENT": _content, "BRIEFING": _content, "IMAGE": _content, "AUDIO": _content,
    "VIDEO": _content, "DOCUMENT": _content, "CLUE": _content, "MEMORY_VERSE": TextHandler(),
    "SINGLE_CHOICE": ChoiceHandler(), "MULTIPLE_CHOICE": MultipleChoiceHandler(),
    "TEXT_INPUT": TextHandler(), "CIPHER_CHALLENGE": TextHandler(), "FINAL_REPORT": TextHandler(),
    "FAMILY_MISSION": FamilyMissionHandler(),
})
