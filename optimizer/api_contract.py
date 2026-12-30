"""Optional FastAPI endpoint for returning frontend-ready rotation advisories."""

try:
    from fastapi import APIRouter, HTTPException
except ImportError:  # FastAPI is an optional dependency for standalone advisory use.
    router = None
else:
    from .advisory import build_advisory_response

    router = APIRouter()

    @router.post("/api/rotation/optimize")
    def optimize_rotation(payload: dict) -> dict:
        """Format plans produced by the optimizer into the advisory API contract."""
        required = ("district", "horizon_seasons")
        missing = [key for key in required if key not in payload]
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Missing required field(s): {', '.join(missing)}",
            )
        return build_advisory_response(
            plans=payload.get("plans", []),
            district=payload["district"],
            horizon_seasons=payload["horizon_seasons"],
            rejected_summary=payload.get("rejected_summary"),
            model_mode=payload.get("model_mode", "dummy"),
            include_shap_placeholders=payload.get("include_shap_placeholders", True),
        )
