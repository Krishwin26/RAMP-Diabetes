import os
import re

latex_dir = r"c:\Users\krishwin\OneDrive\Desktop\Shri\latex_project"
bib_path = os.path.join(latex_dir, "references.bib")

# 1. Parse BibTeX keys
with open(bib_path, "r", encoding="utf-8") as f:
    bib_content = f.read()

bib_keys = set(re.findall(r"@\w+\s*\{\s*([a-zA-Z0-9_\-]+)\s*,", bib_content))
print(f"Total BibTeX keys found in references.bib: {len(bib_keys)}")
for k in sorted(bib_keys):
    print(f"  - {k}")

# 2. Parse all tex files
tex_files = []
for root, _, files in os.walk(latex_dir):
    for file in files:
        if file.endswith(".tex"):
            tex_files.append(os.path.join(root, file))

print(f"\nTotal TeX files found: {len(tex_files)}")

all_citations = set()
all_labels = set()
all_refs = set()
all_inputs = []

syntax_issues = []

for tf in tex_files:
    rel_path = os.path.relpath(tf, latex_dir)
    with open(tf, "r", encoding="utf-8") as f:
        content = f.read()

    # Check balanced braces
    open_braces = content.count("{")
    close_braces = content.count("}")
    if open_braces != close_braces:
        syntax_issues.append(f"{rel_path}: Unbalanced braces! ({open_braces} open vs {close_braces} close)")

    # Find citations: \cite{...}, \citep{...}, \citet{...}
    cites = re.findall(r"\\cite[pt]?\{([^}]+)\}", content)
    for c_group in cites:
        for c in c_group.split(","):
            c_clean = c.strip()
            if c_clean:
                all_citations.add((c_clean, rel_path))

    # Find labels
    labels = re.findall(r"\\label\{([^}]+)\}", content)
    for l in labels:
        all_labels.add(l.strip())

    # Find refs & crefs
    refs = re.findall(r"\\c?ref\{([^}]+)\}", content)
    for r in refs:
        all_refs.add((r.strip(), rel_path))

    # Find inputs
    inputs = re.findall(r"\\input\{([^}]+)\}", content)
    for inp in inputs:
        all_inputs.append((inp.strip(), rel_path))

print(f"\nUnique citation keys used in document: {len(set(c[0] for c in all_citations))}")

# Check missing citations
missing_cites = []
for c, path in all_citations:
    if c not in bib_keys:
        missing_cites.append((c, path))

if missing_cites:
    print(f"\n[ERROR] Missing citations detected ({len(missing_cites)}):")
    for c, path in missing_cites:
        print(f"  - Key '{c}' used in {path} is NOT in references.bib!")
else:
    print("\n[PASS] All citation keys in LaTeX files exist in references.bib!")

# Check unreferenced bib entries
cited_keys = set(c[0] for c in all_citations)
uncited_keys = bib_keys - cited_keys
if uncited_keys:
    print(f"\n[INFO] {len(uncited_keys)} BibTeX keys are not cited in the text:")
    for k in uncited_keys:
        print(f"  - {k}")
else:
    print("\n[PASS] Every single entry in references.bib is cited in the document!")

# Check missing refs
missing_refs = []
for r, path in all_refs:
    if r not in all_labels:
        missing_refs.append((r, path))

if missing_refs:
    print(f"\n[WARNING] References pointing to missing labels ({len(missing_refs)}):")
    for r, path in missing_refs:
        print(f"  - Ref '{r}' used in {path} has no matching \\label!")
else:
    print("\n[PASS] All \\cref and \\ref references match valid \\label tags!")

# Check inputs
missing_inputs = []
for inp, path in all_inputs:
    target = os.path.join(latex_dir, inp)
    if not target.endswith(".tex"):
        target += ".tex"
    if not os.path.exists(target):
        missing_inputs.append((inp, path))

if missing_inputs:
    print(f"\n[ERROR] Missing \\input files ({len(missing_inputs)}):")
    for inp, path in missing_inputs:
        print(f"  - Input '{inp}' in {path} does not exist!")
else:
    print("\n[PASS] All \\input files exist and resolve correctly!")

if syntax_issues:
    print("\n[ERROR] Syntax issues:")
    for s in syntax_issues:
        print(f"  - {s}")
else:
    print("\n[PASS] All TeX files have balanced braces and valid formatting.")
