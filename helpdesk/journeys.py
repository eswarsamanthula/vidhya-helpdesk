"""Local student journeys. Each step references one verified handbook row."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Journey:
    goal: str
    steps: tuple[tuple[str, str], ...]


JOURNEYS = {
    "Admissions": Journey(
        "Apply for B.Tech admission",
        (
            ("ADM02", "Check the application window"),
            ("ADM03", "Gather the admission documents"),
            ("ADM07", "Review the application fee"),
            ("ADM05", "Apply online and save the application number"),
            ("ADM01", "Review counselling and verification steps"),
        ),
    ),
    "Academics": Journey(
        "Plan my degree",
        (
            ("ACA01", "Compare the available branches"),
            ("ACA03", "Review the credit requirements"),
            ("ACA02", "Check attendance in each subject"),
            ("ACA09", "Check graduation requirements"),
        ),
    ),
    "Placements": Journey(
        "Prepare for placements",
        (
            ("PLC02", "Check placement eligibility"),
            ("PLC03", "Check the recruitment calendar"),
            ("PLC04", "Review training and interview practice"),
            ("PLC01", "Explore recruiters"),
            ("PLC10", "Find the placement coordinator"),
        ),
    ),
    "Scholarships": Journey(
        "Apply for a scholarship",
        (
            ("SCH01", "Compare scholarship options"),
            ("SCH07", "Check the application deadline"),
            ("SCH02", "Review required certificates and apply"),
            ("SCH10", "Save the scholarship contact"),
        ),
    ),
    "Examinations": Journey(
        "Get ready for exams",
        (
            ("EXM01", "Check the exam schedule"),
            ("EXM08", "Check exam eligibility"),
            ("EXM06", "Review the exam pattern"),
            ("EXM05", "Get the hall ticket"),
            ("EXM07", "Check when results are published"),
        ),
    ),
    "Campus facilities": Journey(
        "Plan my first week on campus",
        (
            ("CAM01", "Review hostel facilities"),
            ("CAM07", "Check bus routes and passes"),
            ("CAM04", "Check how to access Wi-Fi"),
            ("CAM10", "Find library hours"),
            ("CAM05", "Locate medical support"),
        ),
    ),
}


def checklist(kb, goal, completed, focused=False):
    """Read policy text at display time. Never infer a missing policy."""
    track = FOCUSES[goal][1] if focused else JOURNEYS[goal]
    rows = kb.set_index("id")
    return [
        dict(
            id=code,
            action=action,
            answer=rows.at[code, "answer"],
            source=rows.at[code, "question"],
            done=code in completed,
        )
        for code, action in track.steps
        if code in rows.index
    ]


def next_action(steps):
    return next((step for step in steps if not step["done"]), None)


# Specific goals reuse the same source IDs and completion state as the main track.
FOCUSES = {
    "Admissions": (
        "lateral entry|diploma",
        Journey(
            "Explore lateral entry",
            (
                ("ADM08", "Check lateral entry and counselling conditions"),
                ("ADM03", "Review the general admission document list"),
            ),
        ),
    ),
    "Academics": (
        "graduat|degree completion",
        Journey(
            "Check graduation requirements",
            (
                ("ACA09", "Check credits, CGPA and outstanding backlogs"),
                ("ACA03", "Review how credits are counted"),
                ("PLC08", "Check the internship and report requirement"),
            ),
        ),
    ),
    "Placements": (
        "internship",
        Journey(
            "Plan an internship",
            (
                ("PLC08", "Check internship timing and the report requirement"),
                ("PLC09", "Review the range of possible stipends"),
            ),
        ),
    ),
    "Scholarships": (
        "income|need.based|financial aid",
        Journey(
            "Explore need-based support",
            (
                ("SCH05", "Check the income and academic conditions"),
                ("SCH04", "Review financial aid options"),
                ("SCH07", "Check the deadline"),
                ("SCH02", "Check certificates and submit the application"),
            ),
        ),
    ),
    "Examinations": (
        "revaluation|recheck",
        Journey(
            "Request revaluation",
            (
                ("EXM07", "Check when results are published"),
                ("EXM03", "Check the revaluation window and apply"),
            ),
        ),
    ),
    "Campus facilities": (
        "library",
        Journey(
            "Plan a library visit",
            (
                ("CAM10", "Check opening hours and holidays"),
                ("CAM02", "Review collections and reading rooms"),
                ("CAM04", "Check Wi-Fi access"),
            ),
        ),
    ),
}
