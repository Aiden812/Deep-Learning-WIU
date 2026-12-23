"""Cost estimates and "Ask about your result", from the team's existing code (imported, not copied):

  prototype/Brandon/backend/costs.py   fees after CHAS and Flexi-MediSave, with MOH / CHAS sources
  genai/rag                            answers from the reference passages, with safety checks

If either can't be loaded, only its page is unavailable (see FEATURES, reported by /api/meta).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

REPO = Path(__file__).resolve().parents[2]

costs = explainer = None
try:
    _spec = importlib.util.spec_from_file_location("smilecheck_costs", REPO / "prototype" / "Brandon" / "backend" / "costs.py")
    costs = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(costs)
except Exception as e:  # noqa: BLE001 - screening must still start
    costs = None
    print(f"cost estimate: unavailable ({type(e).__name__}: {e})")
try:
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from genai.rag import answer as explainer
    explainer.index()  # read the passages now, so a missing corpus shows up here
except Exception as e:  # noqa: BLE001
    explainer = None
    print(f"ask about your result: unavailable ({type(e).__name__}: {e})")

FEATURES = {"cost": costs is not None, "ask": explainer is not None}

router = APIRouter(prefix="/api")


class Profile(BaseModel):
    residency: str = "citizen"
    tier: str = "unknown"
    age: str = "under60"


class EstimateIn(Profile):
    condition: str


class AskIn(Profile):
    question: str
    condition: str | None = None


def _estimate(condition: str, p: Profile) -> dict:
    # "Worth a check" names no condition, so it has no plan of its own: show a routine visit.
    routine = condition == "check"
    return costs.estimate("normal" if routine else condition, p.residency, p.tier, p.age) | {"routine_visit": routine}


@router.post("/estimate")
def estimate(body: EstimateIn):
    if costs is None:
        raise HTTPException(503, "Cost estimates aren't available on this server.")
    try:
        return _estimate(body.condition, body)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/ask")
def ask(body: AskIn):
    # Answered and discarded: questions are never stored.
    if explainer is None:
        raise HTTPException(503, "Questions aren't available on this server.")
    out = explainer.ask(body.question, body.condition)
    if out["show_cost"] and body.condition and out["route"] == "answer" and costs is not None:
        try:  # the same estimate as the cost page, so the numbers match
            est = _estimate(body.condition, body)
            total = est["likely"]["total"]
            out["cost"] = {"pay_min": total["pay_min"], "pay_max": total["pay_max"], "has_items": bool(est["likely"]["lines"])}
        except ValueError:
            pass
    return out


@router.get("/ask/suggestions")
def suggestions(condition: str | None = None):
    if explainer is None:
        raise HTTPException(503, "Questions aren't available on this server.")
    return {"questions": explainer.suggestions(condition), "uses_ai": explainer.llm.provider() != "none"}
