# -*- coding: utf-8 -*-
"""Build the IEEE conference paper from paper_content.py, reusing the report builders.

    python build_paper.py   ->  Beyond_Detection_IEEE_Paper.pdf        (Chrome render of the IEEE two-column layout)
                                latex/main.tex + Beyond_Detection_IEEE_Paper_LaTeX.zip  (IEEEtran, Overleaf ready)
Set REPO_URL=https://github.com/... to print the code link.
"""
import inspect, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "..", "report")
sys.path[:0] = [HERE, REPORT]
import paper_content                                    # noqa: E402
sys.modules["content"] = paper_content
import build_pdf as BP                                  # noqa: E402
import build_latex as BL                                # noqa: E402

PDF_NAME = "Beyond_Detection_IEEE_Paper"


def pdf():
    src = inspect.getsource(BP.build)
    for a, b in [('"report.html"', '"paper.html"'), ('"CSD457_Project_Report.pdf"', f'"{PDF_NAME}.pdf"'),
                 ("<div>{name}<br>{roll}<br><i>{dept}</i><br><i>{org}</i></div>",
                  "<div>{name}<br><i>{roll}</i><br><i>{dept}</i><br><i>{org}</i></div>"),
                 ("<b>Abstract:</b>", "<b>Abstract</b>&mdash;"), ("<b>Keywords:</b>", "<b>Index Terms</b>&mdash;")]:
        assert a in src, a
        src = src.replace(a, b)
    ns = dict(vars(BP)); ns["HERE"] = HERE
    exec(src, ns)
    ns["build"]()


def latex():
    src = inspect.getsource(BL.main)
    for a, b in [('r"\\title{" + tex(C.TITLE) + r"\\\\[4pt]{\\normalsize\\textit{" + tex(C.COURSE_LINE) + "}}}"',
                  'r"\\title{" + tex(C.TITLE) + "}"'),
                 ('"CSD457_Project_Report_LaTeX"', f'"{PDF_NAME}_LaTeX"'),
                 ('r"\\section*{Acknowledgment}"', 'r"\\section*{Acknowledgment}"')]:
        assert a in src, a
        src = src.replace(a, b)
    ns = dict(vars(BL)); ns.update(HERE=HERE, OUT=os.path.join(HERE, "latex"), TPL=BL.TPL)
    exec(src, ns)
    ns["main"]()


if __name__ == "__main__":
    pdf()
    latex()
