"""
SQLAlchemy database models for screening history persistence.
"""

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class Screening(db.Model):
    __tablename__ = "screenings"

    id = db.Column(db.Integer, primary_key=True)
    screening_date = db.Column(db.String(20), nullable=False)
    patient_name = db.Column(db.String(200), nullable=False)
    patient_age = db.Column(db.String(10), nullable=True)
    patient_location = db.Column(db.String(200), nullable=True)
    ml_prediction = db.Column(db.String(20), nullable=False)
    ml_confidence = db.Column(db.Float, nullable=False)
    symptom_score = db.Column(db.Float, nullable=False)
    symptoms_checked = db.Column(db.Text, nullable=True)  # comma-separated
    has_triad = db.Column(db.Boolean, default=False)
    has_severe = db.Column(db.Boolean, default=False)
    final_score = db.Column(db.Float, nullable=False)
    risk_level = db.Column(db.String(10), nullable=False)
    flags = db.Column(db.Text, nullable=True)  # comma-separated keys

    def __repr__(self):
        return f"<Screening {self.id} — {self.risk_level} ({self.final_score}%)>"
