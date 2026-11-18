"""Check that the Vietnamese source preserves the original structural counts."""
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parent
source = (root / "rl-mac-vi.tex").read_text(encoding="utf-8")
references = (root / "references.tex").read_text(encoding="utf-8")
checks = {
    "Mục chính": (len(re.findall(r"\\section\{", source)), 7),
    "Tiểu mục": (len(re.findall(r"\\subsection\{", source)), 11),
    "Thuật toán": (len(re.findall(r"\\begin\{algorithmvn\}", source)), 3),
    "Hình": (len(re.findall(r"\\fig\{", source)), 11),
    "Tài liệu tham khảo": (len(re.findall(r"\\bibitem", references)), 37),
}
for name, (actual, expected) in checks.items():
    assert actual == expected, (name, actual, expected)
    print(f"{name}: {actual} — OK")
expected_tags = []
for number in range(1, 25):
    suffixes = ["a", "b", "c"] if number in (11, 23) else (
        ["a", "b"] if number == 17 else [""]
    )
    expected_tags.extend(f"{number}{suffix}" for suffix in suffixes)
assert re.findall(r"\\tag\{([^}]+)\}", source) == expected_tags
print("Nhãn công thức (1)–(24), gồm các ràng buộc a/b/c: OK")
manifest = json.loads((root / "figures/manifest.json").read_text())
assert len(manifest) == 11
for figure in manifest:
    assert (root / "figures" / figure["file"]).is_file()
print("11 tệp hình cắt và bảng tọa độ: OK")
