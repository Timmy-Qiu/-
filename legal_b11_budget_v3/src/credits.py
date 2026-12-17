"""Private author metadata is deliberately outside the reproducibility archive."""
from common import W,read
def author():
    return read(W/'author.json')
def byline(zh=False):
    a=author()
    return f"{a['zh']}　·　学号 {a['student_id']}　·　个人项目" if zh else f"{a['en']}   /   {a['student_id']}   /   Individual project"
def role(zh=False):
    a=author()
    return f"{a['zh']}{a['role_zh']}。" if zh else f"{a['en']} {a['role_en']}."
