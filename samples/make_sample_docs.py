"""Generate FICTIONAL sample documents for demoing the bot (samples/*.pdf).

Four documents of the kinds the app is built for: two course guides, a
policies handbook (with one Vietnamese page) and lecture slides. Facts are
kept consistent with eval/docs/sample_course_guide.pdf (COSC9999), so the bot
never sees two different "late penalty" rules.

Every page says it is fictional: these are not official RMIT documents.

Run:  python -m samples.make_sample_docs
Needs fpdf2 (requirements-dev.txt) and a Unicode font (macOS path below).
"""

import argparse
from pathlib import Path

from fpdf import FPDF

DEFAULT_FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"  # macOS
OUT_DIR = Path(__file__).parent
NOTICE = "Fictional sample document for demonstrating the RAG system. Not an official RMIT document."

# Each document: (filename, orientation "P" portrait / "L" landscape, pages)
# Each page: (title, body). Page number = position in the list + 1.
DOCUMENTS: list[tuple[str, str, list[tuple[str, str]]]] = [
    ("COSC9100_web_programming_guide.pdf", "P", [
        ("COSC9100 Web Programming: Course Guide (Sample)",
         "Course code: COSC9100. Credit points: 12. Offered in Semester 2, 2026 at the Saigon "
         "South campus. Prerequisite: COSC1234 Programming 1.\n\n"
         "In this course students build complete web applications: pages with HTML and CSS, "
         "interactive features with JavaScript, and a back end written in Python with the Flask "
         "framework. By the end of the course every student has deployed a working web app on "
         "the internet."),
        ("Teaching Staff",
         "Course coordinator: Dr. Minh Pham (minh.pham@example.edu). Consultation hours: "
         "Thursday 10am to 12pm in building 1, room 1.3.05.\n\n"
         "Tutors: Ms. Lan Vo (Friday labs) and Mr. David Kim (online help sessions on Wednesday "
         "evenings, 7pm to 8pm, on Microsoft Teams).\n\n"
         "Questions about assessments must be posted on the Canvas discussion board, not sent "
         "by email, so that every student gets the same answer."),
        ("Weekly Schedule",
         "Lectures: Tuesday 1pm to 3pm in room 2.4.10. Lectures are recorded and posted on "
         "Canvas the same day.\n\n"
         "Labs: Friday 9am to 11am in computer lab 1.2.12. Unlike most courses, labs start in "
         "week 1. Week 7 is the mid-semester break.\n\n"
         "Week 13 is used for team project demonstrations; there are no lectures that week."),
        ("Assessment Overview",
         "Assessment 1: Portfolio website (individual), worth 20%, due Sunday of week 4 at "
         "23:59.\n\n"
         "Assessment 2: JavaScript quiz, worth 10%, held in the week 6 lab. 30 minutes, open "
         "book.\n\n"
         "Assessment 3: Team project web application, worth 40%, due Friday of week 12 at "
         "23:59, with a live demonstration in week 13.\n\n"
         "Assessment 4: Individual reflection report, worth 30%, due Monday of week 14.\n\n"
         "This course has no final exam."),
        ("Assessment 3: Team Project",
         "Teams have exactly 3 students, formed by the tutor in week 5. Code must be kept in "
         "the team's GitHub Classroom repository; commits are used as evidence of each "
         "member's contribution.\n\n"
         "Each student completes a peer evaluation at the end of the project. Peer evaluation "
         "can move an individual's project mark up or down by up to 20%.\n\n"
         "The application must be deployed on a public hosting service (for example Render) "
         "and the URL submitted on Canvas together with the code."),
        ("Tools and Resources",
         "Software: Visual Studio Code, Node.js 20, Python 3.11 and Git. All are installed in "
         "the labs; students should also install them on their own laptop in week 1.\n\n"
         "Recommended book: Eloquent JavaScript (4th edition) by Marijn Haverbeke, free to read "
         "online. Reference: MDN Web Docs.\n\n"
         "Generative AI: AI coding assistants may be used in Assessment 3 if every use is "
         "listed in the project README. They may not be used in the Assessment 2 quiz."),
    ]),
    ("COSC9200_database_concepts_guide.pdf", "P", [
        ("COSC9200 Database Concepts: Course Guide (Sample)",
         "Course code: COSC9200. Credit points: 12. Offered in Semester 2, 2026 at the Saigon "
         "South and Hanoi campuses. There is no prerequisite.\n\n"
         "Topics: the relational model, entity-relationship (ER) modelling, SQL, normalisation, "
         "indexes and transactions. All practical work uses PostgreSQL 16."),
        ("Teaching Staff",
         "Course coordinator: A/Prof. Sarah Nguyen (sarah.nguyen@example.edu), Saigon South. "
         "Consultation hours: Monday 3pm to 5pm in building 2, room 2.2.08.\n\n"
         "Hanoi campus coordinator: Dr. Tuan Le (tuan.le@example.edu). Hanoi students should "
         "contact Dr. Le first for questions about their classes."),
        ("Weekly Schedule",
         "Lectures: Wednesday 9am to 11am (both campuses watch the same live lecture).\n\n"
         "Tutorials: Thursday 1pm to 2pm. Labs: Thursday 2pm to 4pm in lab 1.3.20, where "
         "PostgreSQL 16 and pgAdmin are installed.\n\n"
         "Week 7 is the mid-semester break. Week 12 is a revision week with a practice exam."),
        ("Assessment Overview",
         "Assessment 1: ER modelling assignment, worth 15%, due Friday of week 5 at 23:59.\n\n"
         "Assessment 2: SQL test, worth 20%, held in the week 8 lab. 60 minutes. Students may "
         "bring one double-sided A4 page of handwritten notes.\n\n"
         "Assessment 3: Database design project, worth 25%, due Friday of week 11 at 23:59.\n\n"
         "Assessment 4: Final exam, worth 40%, 2 hours, closed book, held in the official exam "
         "period.\n\n"
         "Hurdle requirement: students must score at least 40% on the final exam to pass."),
        ("Lab Rules",
         "Each student gets a personal PostgreSQL account; never share your password.\n\n"
         "Do not run DROP or DELETE on the shared 'university' schema: it is read-only for "
         "students and used by everyone in the lab.\n\n"
         "Lab databases are reset at the end of the semester. Export your work with pg_dump "
         "before week 13 if you want to keep it."),
        ("Resources",
         "Textbook: Database System Concepts (7th edition) by Silberschatz, Korth and Sudarshan. "
         "Copies are in the library.\n\n"
         "Online: the official PostgreSQL 16 documentation, and the course's practice SQL "
         "exercises on Canvas (with model answers released each Friday)."),
    ]),
    ("academic_policies_handbook.pdf", "P", [
        ("Student Academic Policies Handbook (Sample)",
         "This handbook summarises the academic policies of the School of Computing (a "
         "fictional school used for this sample). It applies to every course in the school.\n\n"
         "If a course guide sets a stricter rule than this handbook (for example a shorter "
         "late-submission window), the course guide applies for that course."),
        ("Special Consideration",
         "Special consideration is available when illness, injury, bereavement or another "
         "serious event outside your control affects an assessment.\n\n"
         "Apply through the student portal with supporting documents such as a medical "
         "certificate. Apply before the due date where possible, and no later than 5 working "
         "days after the due date or exam.\n\n"
         "Possible outcomes are an extension, a deferred exam, or an equivalent assessment. "
         "Special consideration does not add marks to work already submitted."),
        ("Late Submission and Extensions",
         "Unless a course guide says otherwise, late work without an approved extension loses "
         "10% of the total available marks per calendar day, for up to 5 days. Work submitted "
         "more than 5 days late receives a mark of zero.\n\n"
         "Course coordinators can approve extensions of up to 7 days. Longer extensions "
         "require special consideration."),
        ("Academic Integrity",
         "Academic misconduct includes plagiarism (presenting someone else's work as your "
         "own), collusion (working together on individual work), and contract cheating "
         "(paying or asking someone to complete work for you).\n\n"
         "A first minor breach is usually handled educationally by the course coordinator. "
         "Serious or repeated breaches are referred to the school's academic integrity panel, "
         "which can fail the student in the course.\n\n"
         "Whether generative AI tools may be used is decided by each course guide."),
        ("Exam Rules",
         "Arrive at least 30 minutes before the exam starts and bring your student ID card; "
         "without it you cannot sit the exam.\n\n"
         "Phones and smartwatches must be switched off and left in your bag. Calculators are "
         "allowed only if the course guide says so.\n\n"
         "You may enter up to 30 minutes after the exam starts, but you get no extra time. You "
         "may not leave during the first 30 minutes or the last 15 minutes."),
        ("Grades, Reviews and Appeals",
         "Grades: HD (High Distinction) 80-100, DI (Distinction) 70-79, CR (Credit) 60-69, "
         "PA (Pass) 50-59, NN (Fail) below 50. DNS means 'did not sit'.\n\n"
         "If you think a mark is wrong, first ask for a review within 10 working days of "
         "receiving it. If you are still not satisfied, you can lodge an appeal with the "
         "school appeals committee within 20 working days of the review outcome."),
        ("Hỗ trợ sinh viên và liên hệ",
         "Quầy Student Connect nằm ở tầng 1 tòa nhà 2, mở cửa từ 8 giờ 30 sáng đến 5 giờ chiều, "
         "từ thứ Hai đến thứ Sáu. Email: support@example.edu.\n\n"
         "Sinh viên có thể đặt lịch gặp cố vấn học tập miễn phí qua cổng thông tin sinh viên, "
         "tối đa 3 buổi mỗi học kỳ.\n\n"
         "Đường dây hỗ trợ khẩn cấp hoạt động 24/7 qua số 1800 0000 (số giả định dùng cho tài "
         "liệu mẫu)."),
    ]),
    ("COSC9200_week3_sql_joins_slides.pdf", "L", [
        ("Week 3: SQL Joins (Sample lecture)",
         "COSC9200 Database Concepts\nA/Prof. Sarah Nguyen\n\n"
         "Today: why we need joins, INNER JOIN, LEFT JOIN, common mistakes."),
        ("Why do we need joins?",
         "- Good database design splits data into several tables.\n"
         "- students(id, name) and enrolments(student_id, course_code, grade)\n"
         "- To list each student's courses we must combine (join) the two tables.\n"
         "- The join condition says which rows belong together: students.id = enrolments.student_id"),
        ("INNER JOIN",
         "- Returns only rows that have a match in BOTH tables.\n"
         "- SELECT s.name, e.course_code\n"
         "  FROM students s\n"
         "  INNER JOIN enrolments e ON e.student_id = s.id;\n"
         "- Students with no enrolments do NOT appear in the result."),
        ("LEFT JOIN",
         "- Returns ALL rows from the left table, matched rows from the right table.\n"
         "- Where there is no match, the right table's columns are NULL.\n"
         "- Use it to find students who are not enrolled in anything.\n"
         "- Count with count(e.course_code), not count(*): count(*) would count 1 for students "
         "with no enrolments."),
        ("Common mistakes",
         "- Forgetting the join condition gives a Cartesian product: every student paired "
         "with every enrolment.\n"
         "- Filtering the right table in WHERE (e.g. WHERE e.grade = 'HD') silently turns a "
         "LEFT JOIN into an INNER JOIN. Put that condition in the ON clause instead.\n"
         "- Ambiguous column names: always prefix columns with the table alias."),
        ("Summary and Lab 3",
         "- INNER JOIN: only matches. LEFT JOIN: everything from the left, NULLs if no match.\n"
         "- Lab 3: write 10 join queries on the shared 'university' schema.\n"
         "- Lab 3 is formative (no marks) but the SQL test in week 8 uses the same skills.\n"
         "- Next week: GROUP BY and aggregate functions."),
    ]),
]


def build(filename: str, orientation: str, pages: list[tuple[str, str]], font: str, out: Path) -> None:
    pdf = FPDF(orientation=orientation)
    pdf.add_font("U", fname=font)  # a Unicode font, needed for the Vietnamese page
    slides = orientation == "L"
    for title, body in pages:
        pdf.add_page()
        pdf.set_font("U", size=8)
        pdf.multi_cell(0, 5, NOTICE, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(6 if slides else 4)
        pdf.set_font("U", size=24 if slides else 15)
        pdf.multi_cell(0, 12 if slides else 9, title, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4 if slides else 2)
        pdf.set_font("U", size=16 if slides else 11)
        pdf.multi_cell(0, 9 if slides else 6, body, new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(out / filename))
    print(f"Wrote {out / filename} ({len(pages)} pages)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default=DEFAULT_FONT, help="path to a Unicode .ttf font")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    for name, orientation, pages in DOCUMENTS:
        build(name, orientation, pages, args.font, args.out)
