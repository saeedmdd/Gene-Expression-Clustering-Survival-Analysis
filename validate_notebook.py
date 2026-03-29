#!/usr/bin/env python3
"""
Validate notebook code structure and import dependencies
"""
import sys
import ast
import json
from pathlib import Path

def check_syntax(file_path):
    """Check if Python file has valid syntax"""
    try:
        with open(file_path, 'r') as f:
            code = f.read()
        ast.parse(code)
        return True, "Syntax OK"
    except SyntaxError as e:
        return False, f"Syntax Error at line {e.lineno}: {e.msg}"

def check_imports(file_path):
    """Extract all imports from a Python file"""
    with open(file_path, 'r') as f:
        code = f.read()
    tree = ast.parse(code)

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ''
            for alias in node.names:
                imports.append(f"{module}.{alias.name}")
    return imports

def main():
    print("=" * 60)
    print("Jupyter Notebook Code Validation Report")
    print("=" * 60)

    # Files to check
    project_dir = Path("/Users/saeedmdd/projects/bio")
    files_to_check = [
        "transcriptomics_analysis.py",
        "src/preprocessing.py",
        "src/clustering.py",
        "src/survival.py",
        "src/__init__.py"
    ]

    all_passed = True
    all_imports = set()

    for file_rel in files_to_check:
        file_path = project_dir / file_rel
        if not file_path.exists():
            print(f"\n[ERROR] File not found: {file_rel}")
            all_passed = False
            continue

        print(f"\n[CHECK] {file_rel}")
        passed, msg = check_syntax(file_path)
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {status} {msg}")

        if passed:
            imports = check_imports(file_path)
            all_imports.update(imports)
            print(f"  [INFO] Found {len(imports)} import statements")

    print("\n" + "=" * 60)
    print("All External Dependencies:")
    print("=" * 60)

    # Categorize imports
    stdlib_modules = {'sys', 'json', 'os', 'pathlib', 'math', 'random', 'datetime'}
    external_modules = sorted([imp for imp in all_imports if not imp.startswith(('preprocessing', 'clustering', 'survival')) and imp.split('.')[0] not in stdlib_modules])

    for module in external_modules:
        module_name = module.split('.')[0]
        print(f"  - {module_name}")

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Files checked: {len(files_to_check)}")
    print(f"Syntax validation: {'PASSED' if all_passed else 'FAILED'}")
    print(f"Total imports found: {len(all_imports)}")

    if all_passed:
        print("\n[SUCCESS] All code files have valid Python syntax!")
        print("\nNote: Runtime execution requires installing dependencies:")
        print("  source venv/bin/activate")
        print("  pip install numpy pandas scipy matplotlib seaborn scikit-learn lifelines")

    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
