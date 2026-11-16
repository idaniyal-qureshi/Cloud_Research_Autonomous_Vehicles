"""Post-process main_filled.tex for pasting through a JS template literal (no backticks) and split it into chunks."""
import sys

s = open("main_filled.tex", encoding="utf8").read().replace("\r\n", "\n")
s = s.replace("``", "“").replace("''", "”").replace("\\`e", "è")
assert "`" not in s and "${" not in s
open("main_filled.tex", "w", encoding="utf8", newline="\n").write(s)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
k = -(-len(s) // n)
for i in range(n):
    open(f"{sys.argv[1]}/chunk{i}.txt", "w", encoding="utf8", newline="\n").write(s[i * k:(i + 1) * k])
print(len(s), k)
