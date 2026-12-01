"""Generate eval/docs/sample_course_guide.pdf: a FICTIONAL 10-page course guide.

Why a generated document? The evaluation needs questions whose correct page
we know for sure. Writing the document ourselves guarantees that, and it can
be shared publicly (real course guides may be copyrighted).

Run:  python -m eval.make_sample_pdf
Needs fpdf2 (in requirements-dev.txt) and a Unicode TTF font for Vietnamese.
"""

import argparse
from pathlib import Path

from fpdf import FPDF

DEFAULT_FONT = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"  # macOS
OUTPUT = Path(__file__).parent / "docs" / "sample_course_guide.pdf"

NOTICE = "Fictional sample document for testing the RAG system. Not an official RMIT document."

# (title, body) per page. Page numbers = list position + 1.
PAGES: list[tuple[str, str]] = [
    (  # page 1
        "COSC9999 Data Structures and Algorithms: Course Guide (Sample)",
        "Course code: COSC9999. Credit points: 12. Offered in Semester 1, 2026 at the "
        "Saigon South campus. Delivery mode: on campus, with recorded lectures available "
        "on Canvas within 24 hours.\n\n"
        "Prerequisite: students must have passed COSC1234 Programming 1 before enrolling. "
        "There is no co-requisite.\n\n"
        "This course introduces fundamental data structures (arrays, linked lists, stacks, "
        "queues, hash tables, trees and graphs) and the algorithms that operate on them. "
        "Students learn to analyse running time using Big-O notation and to choose the "
        "right data structure for a problem.",
    ),
    (  # page 2
        "Teaching Staff and Contact",
        "Course coordinator: Dr. Linh Tran. Email: linh.tran@example.edu. "
        "Consultation hours: Tuesday 2pm to 4pm in building 2, room 2.4.4, or online by "
        "appointment.\n\n"
        "Tutors: Mr. Minh Nguyen (Wednesday tutorials) and Ms. Sarah Lee (Thursday labs).\n\n"
        "Please contact staff through the Canvas inbox rather than personal email. "
        "Staff aim to reply within 2 business days. Questions about the course content "
        "should first be posted on the Canvas discussion board so that all students can "
        "benefit from the answer.",
    ),
    (  # page 3
        "Weekly Schedule",
        "Lectures are on Monday from 9am to 11am in room 1.2.3. Tutorials are on "
        "Wednesday from 1pm to 2pm. Computer labs run on Thursday from 3pm to 5pm and "
        "start in week 2; there is no lab in week 1.\n\n"
        "Week 7 is the mid-semester break, with no classes. Week 12 is a revision week. "
        "Attendance at tutorials is strongly recommended but not recorded. Lab attendance "
        "is required for the weekly lab check-offs, which are formative and do not count "
        "towards the final grade.",
    ),
    (  # page 4
        "Course Learning Outcomes",
        "On successful completion of this course, students will be able to:\n"
        "CLO1: Analyse the time and space complexity of algorithms using Big-O notation.\n"
        "CLO2: Implement standard data structures such as hash tables, heaps and binary "
        "search trees.\n"
        "CLO3: Apply graph algorithms, including breadth-first search, depth-first search "
        "and Dijkstra's shortest path algorithm, to solve problems.\n"
        "CLO4: Work effectively in a team to design, implement and present a software "
        "solution.",
    ),
    (  # page 5
        "Assessment Overview",
        "Assessment 1: Online quiz, worth 10%, held in week 4 on Canvas. The quiz has 20 "
        "multiple-choice questions and a 45-minute time limit.\n\n"
        "Assessment 2: Individual programming assignment, worth 30%, due Friday of week 8 "
        "at 23:59.\n\n"
        "Assessment 3: Group project, worth 20%, due in week 11. Groups have 3 to 4 "
        "students and present their work in the week 11 tutorial.\n\n"
        "Assessment 4: Final exam, worth 40%, held during the official exam period. The "
        "exam is 2 hours long and closed book.\n\n"
        "Hurdle requirement: students must score at least 40% on the final exam to pass "
        "the course, regardless of their total mark.",
    ),
    (  # page 6
        "Assessment 2: Programming Assignment Details",
        "In Assessment 2 you will implement a route planner for a city map using graph "
        "algorithms, including Dijkstra's algorithm. You may use Java or Python. "
        "External libraries for graph algorithms are not allowed.\n\n"
        "Submit your code and a short report through Canvas. The report must not exceed "
        "1500 words and must explain the time complexity of your solution. You may submit "
        "up to 3 times before the deadline; only your last submission will be marked.\n\n"
        "Marking: correctness 50%, code quality 20%, report 30%. Code that does not "
        "compile or run receives at most 20% of the correctness marks.",
    ),
    (  # page 7
        "Late Submission and Extensions",
        "Late submissions without an approved extension lose 10% of the total available "
        "marks per calendar day, for up to 5 days. Work submitted more than 5 days late "
        "receives a mark of zero.\n\n"
        "Short extensions of up to 7 days can be approved by the course coordinator. "
        "Requests must be made through the extension form on Canvas before the due date.\n\n"
        "For extensions longer than 7 days, or for the final exam, students must apply "
        "for Special Consideration through the student portal at least 1 working day "
        "before the due date, with supporting documents such as a medical certificate.",
    ),
    (  # page 8 (Vietnamese)
        "Chính sách liêm chính học thuật",
        "Đạo văn là hành vi sử dụng ý tưởng, câu chữ hoặc mã nguồn của người khác mà không "
        "ghi nguồn. Sao chép mã nguồn từ sinh viên khác, kể cả khi đã sửa tên biến, được "
        "xem là vi phạm nghiêm trọng.\n\n"
        "Sinh viên được phép dùng công cụ AI tạo sinh để tìm ý tưởng và giải thích khái "
        "niệm, nhưng phải ghi rõ cách sử dụng trong phụ lục của báo cáo. Không được nộp mã "
        "nguồn do AI viết như bài làm của mình.\n\n"
        "Tất cả báo cáo được kiểm tra bằng Turnitin. Mức độ trùng lặp trên 30% sẽ được "
        "giảng viên xem xét. Vi phạm lần đầu có thể bị điểm 0 cho bài đánh giá đó; vi phạm "
        "lặp lại sẽ được chuyển lên hội đồng kỷ luật của trường.",
    ),
    (  # page 9 (Vietnamese)
        "Hỗ trợ sinh viên",
        "Thư viện mở cửa từ 8 giờ sáng đến 9 giờ tối, từ thứ Hai đến thứ Sáu. Sinh viên có "
        "thể mượn tối đa 10 cuốn sách cùng lúc.\n\n"
        "Dịch vụ tư vấn tâm lý miễn phí cho tất cả sinh viên; đặt lịch qua cổng thông tin "
        "sinh viên.\n\n"
        "Sinh viên khuyết tật hoặc có vấn đề sức khỏe lâu dài nên đăng ký với Equitable "
        "Learning Services (ELS) trước tuần 3 để được hỗ trợ trong học tập và thi cử.\n\n"
        "Trung tâm hỗ trợ học thuật tổ chức các buổi học kỹ năng viết báo cáo vào thứ Năm "
        "hàng tuần.",
    ),
    (  # page 10
        "Resources and Grading",
        "Required textbook: Introduction to Algorithms (4th edition) by Cormen, Leiserson, "
        "Rivest and Stein. Copies are available in the library.\n\n"
        "Grade bands: HD (High Distinction) 80-100, DI (Distinction) 70-79, CR (Credit) "
        "60-69, PA (Pass) 50-59, NN (Fail) below 50.\n\n"
        "Feedback on assignments is returned within 10 working days of the due date. "
        "Students who believe a mark is incorrect may request a review within 10 working "
        "days of receiving their result.",
    ),
]


def build_pdf(font_path: str, output: Path) -> None:
    pdf = FPDF()
    pdf.add_font("U", fname=font_path)  # a Unicode font, needed for Vietnamese
    for title, body in PAGES:
        pdf.add_page()
        pdf.set_font("U", size=8)
        pdf.multi_cell(0, 5, NOTICE, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)
        pdf.set_font("U", size=15)
        pdf.multi_cell(0, 9, title, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        pdf.set_font("U", size=11)
        pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output))
    print(f"Wrote {output} ({len(PAGES)} pages)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default=DEFAULT_FONT, help="path to a Unicode .ttf font")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build_pdf(args.font, args.output)
