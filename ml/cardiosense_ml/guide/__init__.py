"""CardioBot, the guide: answers questions about one ECG reading, grounded in its facts, with locked numbers,
red-flag routing, refusals, follow-ups, citations and English / Hinglish. See pipeline.py for the flow, and general.py for the
conversation when no reading is open."""
from .appointment import questions
from .general import talk
from .pipeline import Answer, chat

__all__ = ["Answer", "chat", "questions", "talk"]
