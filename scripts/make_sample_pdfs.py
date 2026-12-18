"""Generate the sample PDF corpus used for demos and evaluation.

Three of the four documents describe FICTIONAL entities on purpose: a cloud LLM
cannot answer questions about them from its parametric memory, so any correct
answer must come from retrieval (this makes context-memory conflict and
unsupported claims observable). The two AquaSense specifications deliberately
disagree on several facts so the "conflicting evidence" category can be tested.

Run:  python scripts/make_sample_pdfs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import SAMPLE_PDF_DIR  # noqa: E402

FICTION_NOTE = ("Synthetic test document created for the HaluGuard AI project. "
                "All organisations, products and figures in it are fictional.")

DOCUMENTS = {
    "northbridge_student_handbook_2025.pdf": {
        "title": "Northbridge Institute of Technology - Student Academic Handbook 2025",
        "fictional": True,
        "pages": [
            ("1. About the Institute and Attendance", [
                "Northbridge Institute of Technology is an engineering college located in the city of Riverton. "
                "The institute was founded in 1998 and offers B.Tech programmes in six branches of engineering.",
                "Students must maintain a minimum attendance of 75 percent in every course to be eligible to write "
                "the end-semester examination.",
                "Students whose attendance is between 65 and 75 percent may apply for condonation on medical grounds. "
                "A condonation fee of 500 rupees is charged per course.",
                "Students with attendance below 65 percent are not eligible for condonation and must repeat the course.",
                "The academic year is divided into two semesters. The odd semester runs from August to December, "
                "and the even semester runs from January to May.",
            ]),
            ("2. Examinations and Grading", [
                "Each course is evaluated through continuous internal assessment worth 40 marks and an end-semester "
                "examination worth 60 marks.",
                "A student must score at least 40 percent of the total marks in a course to pass that course.",
                "The institute follows a ten-point grading scale: O is 10 points, A+ is 9, A is 8, B+ is 7, B is 6, "
                "C is 5, and F is 0 points.",
                "Mobile phones and smart watches are not permitted inside examination halls.",
                "A student may request revaluation of an answer script within 7 days of the announcement of results. "
                "The revaluation fee is 750 rupees per script.",
                "The minimum CGPA required for the award of the B.Tech degree is 5.0.",
            ]),
            ("3. Library, Hostel, Fees and Scholarships", [
                "The central library is open from 8 a.m. to 10 p.m. on weekdays and from 9 a.m. to 5 p.m. on Saturdays. "
                "The library is closed on Sundays.",
                "Undergraduate students may borrow up to 4 books at a time for a loan period of 14 days.",
                "A late return fine of 5 rupees per book per day is charged for overdue books.",
                "The institute hostel accommodates 1200 students. The hostel curfew is 9:30 p.m.",
                "The annual tuition fee for B.Tech programmes is 145000 rupees.",
                "The Merit Scholarship covers 50 percent of the tuition fee for students with a CGPA of 9.0 or above.",
            ]),
        ],
    },
    "aquasense_x1_spec_v1_2024.pdf": {
        "title": "AquaSense Pure X1 Smart Water Purifier - Product Specification v1.0 (March 2024)",
        "fictional": True,
        "pages": [
            ("Product Specification - Version 1.0, released March 2024", [
                "The AquaSense Pure X1 is a smart water purifier manufactured by Lumora Appliances.",
                "The Pure X1 uses a 7-stage purification process that combines RO, UV and UF technologies.",
                "The storage tank capacity of the Pure X1 is 7 litres.",
                "The purification rate is 15 litres per hour.",
                "The purifier can handle input water with a TDS level of up to 2000 ppm.",
                "The filter cartridge must be replaced every 6 months.",
                "The Pure X1 comes with a 1-year comprehensive warranty.",
                "Power consumption is 36 watts.",
                "The Pure X1 does not support Wi-Fi connectivity.",
                "The launch price of the Pure X1 is 18999 rupees.",
            ]),
            ("Installation and Safety", [
                "The purifier weighs 8.5 kg and is designed for wall mounting.",
                "Installation must be performed by an authorised Lumora technician.",
                "The purifier must not be connected to a hot water supply.",
            ]),
        ],
    },
    "aquasense_x1_spec_v2_2025.pdf": {
        "title": "AquaSense Pure X1 Smart Water Purifier - Product Specification v2.0 (January 2025)",
        "fictional": True,
        "pages": [
            ("Product Specification - Version 2.0, released January 2025", [
                "The AquaSense Pure X1 is a smart water purifier manufactured by Lumora Appliances.",
                "The Pure X1 uses an 8-stage purification process that combines RO, UV and UF technologies with a "
                "mineral cartridge.",
                "The storage tank capacity of the Pure X1 is 8 litres.",
                "The purification rate is 15 litres per hour.",
                "The filter cartridge must be replaced every 9 months.",
                "The Pure X1 comes with a 2-year comprehensive warranty.",
                "Power consumption is 36 watts.",
                "The Pure X1 supports Wi-Fi connectivity through the AquaSense Home mobile app.",
                "The price of the Pure X1 is 21499 rupees.",
            ]),
        ],
    },
    "solar_system_fact_sheet.pdf": {
        "title": "Solar System Fact Sheet",
        "fictional": False,
        "pages": [
            ("The Planets", [
                "The Solar System has eight planets orbiting the Sun.",
                "Mercury is the closest planet to the Sun and the smallest planet in the Solar System.",
                "Venus is the hottest planet, with an average surface temperature of about 465 degrees Celsius, "
                "because its thick carbon dioxide atmosphere traps heat.",
                "Earth is the third planet from the Sun and the only planet known to support life.",
                "Mars has two small moons named Phobos and Deimos.",
                "Jupiter is the largest planet in the Solar System.",
                "Saturn is famous for its extensive ring system made mostly of ice particles.",
                "Neptune is the farthest planet from the Sun.",
            ]),
            ("Other Facts", [
                "In 2006 the International Astronomical Union reclassified Pluto as a dwarf planet.",
                "Sunlight takes about 8 minutes and 20 seconds to travel from the Sun to Earth.",
                "A day on Venus is longer than a year on Venus.",
                "The Moon is Earth's only natural satellite.",
            ]),
        ],
    },
}


def build_pdf(path: Path, spec: dict) -> None:
    doc = pymupdf.open()
    for heading, paragraphs in spec["pages"]:
        page = doc.new_page(width=595, height=842)  # A4
        y = 60
        page.insert_textbox(pymupdf.Rect(50, y, 545, y + 50), spec["title"], fontsize=13, fontname="hebo")
        y += 55
        page.insert_textbox(pymupdf.Rect(50, y, 545, y + 25), heading, fontsize=12, fontname="hebo")
        y += 30
        for para in paragraphs:
            rect = pymupdf.Rect(50, y, 545, y + 80)
            rc = page.insert_textbox(rect, para, fontsize=11, fontname="helv")
            used = 80 - rc if rc >= 0 else 80
            y += used + 10
        if spec["fictional"]:
            page.insert_textbox(pymupdf.Rect(50, 790, 545, 830), FICTION_NOTE, fontsize=8,
                                fontname="heit", color=(0.4, 0.4, 0.4))
    doc.set_metadata({"title": spec["title"], "author": "HaluGuard AI sample corpus"})
    doc.save(path)
    doc.close()


def main() -> None:
    for name, spec in DOCUMENTS.items():
        out = SAMPLE_PDF_DIR / name
        build_pdf(out, spec)
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
